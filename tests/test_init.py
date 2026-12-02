"""Tests for setting up and unloading the config entry.

These run the integration's real __init__.py against Home Assistant's own
ConfigEntry and DataUpdateCoordinator, with a fake BLE client underneath.
Forwarding to the entity platforms is stubbed out, since that needs the
entity registries.

They build a bare HomeAssistant object by hand, which leans on Home Assistant
internals. If a new Home Assistant release breaks them in make_harness, that
is the place to look, not the integration.
"""

import asyncio
import importlib.util
import logging
import sys
import types
from types import MappingProxyType
from unittest.mock import AsyncMock

import pytest
from bleak.exc import BleakError
from homeassistant import config_entries
from homeassistant.config_entries import ConfigEntryState
from homeassistant.core import CoreState, HomeAssistant
from homeassistant.helpers import frame

from conftest import BLE_DEVICE, REPOSITORY


def _load_integration():
    """Import the repository root as the ha_taco package, whatever the directory is called."""
    spec = importlib.util.spec_from_file_location(
        "ha_taco",
        REPOSITORY / "__init__.py",
        submodule_search_locations=[str(REPOSITORY)],
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules["ha_taco"] = module
    spec.loader.exec_module(module)
    return module


ha_taco = sys.modules.get("ha_taco") or _load_integration()
from ha_taco import const  # noqa: E402
from ha_taco.src import ble_data_update_coordinator as mod  # noqa: E402
from ha_taco.src import taco_init  # noqa: E402


def uuid_of(name):
    for service in const.taco_gatt.services:
        for characteristic in service.characteristics:
            if characteristic.name == name:
                return characteristic.uuid
    raise KeyError(name)


class Device:
    """The Taco as seen through the proxy: one link at a time, by address."""

    def __init__(self):
        self.clients = []
        self.writes = []
        self.fail = None            # callable(operation, uuid) -> exception or None
        self.connect_error = None
        self.values = {
            uuid_of("status"): bytes([0, 2]),  # authenticated
            uuid_of("networkZoneCount"): bytes(19) + bytes([6]),
            uuid_of("networkThermostatInputStatus"): bytes(20),
            uuid_of("networkZoneStatus"): bytes(20),
        }

    def live(self):
        return [client for client in self.clients if client.is_connected]

    def password_writes(self):
        return [write for write in self.writes if write[0] == uuid_of("password")]

    def drop_link(self):
        for client in self.live():
            client.is_connected = False
            client.on_disconnect(client)


class FakeClient:
    def __init__(self, device, on_disconnect):
        self.device, self.on_disconnect = device, on_disconnect
        self.is_connected = True
        self.notify = {}
        device.clients.append(self)

    def _maybe_fail(self, operation, uuid):
        if not self.is_connected:
            raise BleakError("Not connected")
        if self.device.fail and (err := self.device.fail(operation, uuid)):
            raise err

    async def start_notify(self, uuid, callback):
        await asyncio.sleep(0)
        self._maybe_fail("notify", uuid)
        self.notify[uuid] = callback

    async def read_gatt_char(self, uuid):
        await asyncio.sleep(0)
        self._maybe_fail("read", uuid)
        return bytearray(self.device.values.get(uuid, bytes(20)))

    async def write_gatt_char(self, uuid, data):
        await asyncio.sleep(0)
        self.device.writes.append((uuid, bytes(data)))
        self._maybe_fail("write", uuid)

    async def clear_cache(self):
        return True

    async def disconnect(self):
        await asyncio.sleep(0)
        self.device.drop_link()


@pytest.fixture
async def harness(tmp_path, monkeypatch):
    taco = Device()

    async def establish_connection(client_class, device, name, disconnected_callback, ble_device_callback):
        if taco.connect_error:
            raise taco.connect_error
        return FakeClient(taco, disconnected_callback)

    async def close_stale_connections_by_address(address):
        return None

    monkeypatch.setattr(mod, "establish_connection", establish_connection)
    monkeypatch.setattr(
        ha_taco, "close_stale_connections_by_address", close_stale_connections_by_address
    )

    hass = HomeAssistant(str(tmp_path))
    hass.set_state(CoreState.running)
    frame.async_setup(hass)
    # Home Assistant reports deprecated usage against the integration that
    # caused it, which it looks up in a loader this bare instance does not
    # have. (Newer versions do so for the boolean that async_setup_entry
    # returns, which older versions still require.)
    monkeypatch.setattr(frame, "report_usage", lambda *args, **kwargs: None)
    if hasattr(config_entries, "report_usage"):
        monkeypatch.setattr(config_entries, "report_usage", lambda *args, **kwargs: None)
    hass.config_entries = config_entries.ConfigEntries(hass, {})
    forward = AsyncMock()
    unload_platforms = AsyncMock(return_value=True)
    monkeypatch.setattr(hass.config_entries, "async_forward_entry_setups", forward)
    monkeypatch.setattr(hass.config_entries, "async_unload_platforms", unload_platforms)

    entry = config_entries.ConfigEntry(
        data={
            "ble_config_device_address": BLE_DEVICE.address,
            "ble_config_device_password": "secret",
        },
        domain="ha_taco",
        title="Taco",
        version=1,
        minor_version=1,
        source="user",
        unique_id=BLE_DEVICE.address,
        options={},
        discovery_keys=MappingProxyType({}),
        subentries_data=None,
    )
    entry.supports_unload = True
    entry.supports_remove_device = False
    hass.config_entries._entries[entry.entry_id] = entry

    integration = types.SimpleNamespace(
        domain="ha_taco",
        async_get_component=AsyncMock(return_value=ha_taco),
        async_get_platform=AsyncMock(return_value=None),
    )

    async def setup():
        async with entry.setup_lock:
            await entry.async_setup(hass, integration=integration)

    async def unload():
        async with entry.setup_lock:
            return await entry.async_unload(hass, integration=integration)

    yield types.SimpleNamespace(
        hass=hass, entry=entry, device=taco, setup=setup, unload=unload,
        forward=forward, unload_platforms=unload_platforms,
    )

    entry.async_cancel_retry_setup()
    if entry.state is ConfigEntryState.LOADED:
        await unload()
    await hass.async_block_till_done()


def problems(caplog):
    return [
        f"{record.levelname} {record.name}: {record.getMessage()}"
        for record in caplog.records
        if record.levelno >= logging.WARNING
    ]


async def test_setup_and_unload_leave_no_connection(harness, caplog):
    with caplog.at_level(logging.WARNING):
        await harness.setup()
        assert harness.entry.state is ConfigEntryState.LOADED
        assert len(harness.device.live()) == 1
        assert len(harness.device.password_writes()) == 1
        harness.forward.assert_awaited_once()
        ble_coordinator = harness.entry.runtime_data.ble_coordinator

        assert await harness.unload()
    assert harness.entry.state is ConfigEntryState.NOT_LOADED
    assert not harness.device.live()
    assert ble_coordinator.is_closed
    assert not problems(caplog)


async def test_reloads_do_not_pile_up_connections(harness):
    for _ in range(3):
        await harness.setup()
        assert len(harness.device.live()) == 1
        assert await harness.unload()
    assert not harness.device.live()


async def test_setup_that_cannot_connect_is_retried_and_cleaned_up(harness):
    harness.device.connect_error = BleakError("unreachable")
    await harness.setup()
    assert harness.entry.state is ConfigEntryState.SETUP_RETRY
    assert not harness.device.live()
    assert harness.entry.runtime_data.ble_coordinator.is_closed
    assert not harness.device.password_writes()


async def test_setup_failing_after_the_write_loop_started_cleans_up(harness, monkeypatch):
    ticks = []
    original_loop = taco_init._loop
    async def counting_loop(state, runtime_data):
        ticks.append(runtime_data)
        return await original_loop(state, runtime_data)
    monkeypatch.setattr(taco_init, "_loop", counting_loop)

    # The ping and the password go fine, then the device goes away before
    # the first refresh.
    original_setup_write_loop = ha_taco.setup_write_loop
    async def setup_write_loop(hass, runtime_data):
        unsubscribe = await original_setup_write_loop(hass, runtime_data)
        harness.device.drop_link()
        harness.device.connect_error = BleakError("unreachable")
        return unsubscribe
    monkeypatch.setattr(ha_taco, "setup_write_loop", setup_write_loop)

    await harness.setup()
    assert harness.entry.state is ConfigEntryState.SETUP_RETRY
    assert not harness.device.live()
    assert harness.entry.runtime_data.ble_coordinator.is_closed
    ticks.clear()
    await asyncio.sleep(1.2)
    assert not ticks, "the write loop of the failed setup is still running"


async def test_platform_setup_failure_cleans_up(harness):
    harness.forward.side_effect = RuntimeError("platform broke")
    await harness.setup()
    assert harness.entry.state is ConfigEntryState.SETUP_ERROR
    assert not harness.device.live()
    assert harness.entry.runtime_data.ble_coordinator.is_closed


@pytest.mark.parametrize(
    "error",
    [BleakError("Write not permitted"), BleakError("Insufficient authentication"), TimeoutError()],
)
async def test_rejected_password_is_sent_once_and_never_retried(harness, monkeypatch, error):
    """Each password attempt may count towards the device locking out."""
    monkeypatch.setattr(harness.entry, "async_start_reauth", lambda *args, **kwargs: None)
    password = uuid_of("password")
    harness.device.fail = lambda operation, uuid: (
        error if (operation, uuid) == ("write", password) else None
    )
    await harness.setup()
    assert harness.entry.state is ConfigEntryState.SETUP_ERROR   # not SETUP_RETRY
    assert len(harness.device.password_writes()) == 1
    assert not harness.device.live()


async def test_failed_platform_unload_leaves_everything_running(harness):
    await harness.setup()
    harness.unload_platforms.return_value = False
    assert not await harness.unload()
    assert len(harness.device.live()) == 1
    assert not harness.entry.runtime_data.ble_coordinator.is_closed

    # So that the fixture can clean up.
    harness.unload_platforms.return_value = True
    await harness.entry.runtime_data.ble_coordinator.shutdown()
    harness.entry.runtime_data.remove_listeners()
    await harness.entry.runtime_data.update_coordinator.async_shutdown()


async def test_link_drop_is_one_error_and_one_recovery(harness, caplog):
    await harness.setup()
    coordinator = harness.entry.runtime_data.update_coordinator
    with caplog.at_level(logging.INFO):
        harness.device.connect_error = BleakError("unreachable")
        harness.device.drop_link()
        for _ in range(3):
            await coordinator.async_refresh()
        assert not coordinator.last_update_success
        harness.device.connect_error = None
        await coordinator.async_refresh()
    assert coordinator.last_update_success
    errors = [r for r in caplog.records if r.levelno >= logging.WARNING]
    assert len(errors) == 1 and not errors[0].exc_info
    assert "Error fetching ha_taco AA:BB:CC:DD:EE:FF data" in errors[0].getMessage()
    assert sum("recovered" in r.getMessage() for r in caplog.records) == 1
