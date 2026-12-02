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
from bleak.exc import BleakCharacteristicNotFoundError, BleakError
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
from ha_taco.src import ble_config_flow  # noqa: E402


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
            # As the ESPHome proxy backend does: the services are forgotten
            # on disconnect, so reads and writes cannot find theirs.
            if operation == "notify":
                raise BleakError("Not connected")
            raise BleakCharacteristicNotFoundError(uuid)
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
        if self.is_connected:
            self.device.writes.append((uuid, bytes(data)))   # it reached the device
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
    """Warnings and errors from the integration and from Home Assistant about it.

    Not from anything else: some unrelated library logging a warning should
    not fail these tests.
    """
    return [
        f"{record.levelname} {record.name}: {record.getMessage()}"
        for record in caplog.records
        if record.levelno >= logging.WARNING
        and record.name.startswith(("ha_taco", "homeassistant.config_entries"))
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
    errors = [
        r for r in caplog.records if r.levelno >= logging.WARNING and r.name.startswith("ha_taco")
    ]
    assert len(errors) == 1 and not errors[0].exc_info
    assert "Error fetching ha_taco AA:BB:CC:DD:EE:FF data" in errors[0].getMessage()
    assert sum("recovered" in r.getMessage() for r in caplog.records) == 1


@pytest.mark.parametrize("how", ["link drops after the write", "rejected, then disconnected"])
async def test_password_cut_off_by_a_dropped_link_is_not_resent(harness, monkeypatch, how):
    """The device got the password, so setting up again must not send it again."""
    monkeypatch.setattr(harness.entry, "async_start_reauth", lambda *args, **kwargs: None)
    password = uuid_of("password")

    def fail(operation, uuid):
        if (operation, uuid) != ("write", password):
            return None
        harness.device.drop_link()
        return BleakError("Disconnected" if how.startswith("link") else "Write not permitted")

    harness.device.fail = fail
    await harness.setup()
    assert harness.entry.state is ConfigEntryState.SETUP_ERROR   # not SETUP_RETRY
    assert len(harness.device.password_writes()) == 1
    assert not harness.device.live()


async def test_bug_during_the_setup_ping_is_logged_and_retried(harness, caplog):
    zone_count = uuid_of("networkZoneCount")
    harness.device.values[zone_count] = bytes(3)      # a short read, the transform raises
    with caplog.at_level(logging.ERROR):
        await harness.setup()
    assert harness.entry.state is ConfigEntryState.SETUP_RETRY   # not a permanent error
    assert any(r.exc_info for r in caplog.records)
    assert not harness.device.live()

    harness.device.values[zone_count] = bytes(19) + bytes([6])   # a one off
    harness.entry.async_cancel_retry_setup()
    await harness.setup()
    assert harness.entry.state is ConfigEntryState.LOADED


async def test_unload_stops_the_write_loop_and_the_polling(harness, monkeypatch):
    ticks = []
    original_loop = taco_init._loop
    async def counting_loop(state, runtime_data):
        ticks.append(runtime_data)
        return await original_loop(state, runtime_data)
    monkeypatch.setattr(taco_init, "_loop", counting_loop)

    await harness.setup()
    update_coordinator = harness.entry.runtime_data.update_coordinator
    update_coordinator.async_add_listener(lambda: None)   # as entities do, starts the polling
    await asyncio.sleep(1.2)
    assert ticks

    assert await harness.unload()
    ticks.clear()
    polls = []
    monkeypatch.setattr(update_coordinator, "update_method", lambda: polls.append(1))
    await asyncio.sleep(2.2)
    assert not ticks, "the write loop is still running"
    assert not polls, "the update coordinator is still polling"


async def test_failed_setup_stops_the_polling(harness, monkeypatch):
    harness.forward.side_effect = RuntimeError("platform broke")
    await harness.setup()
    update_coordinator = harness.entry.runtime_data.update_coordinator
    polls = []
    async def poll():
        polls.append(1)
        return {}
    monkeypatch.setattr(update_coordinator, "update_method", poll)
    update_coordinator.async_add_listener(lambda: None)
    await asyncio.sleep(2.2)
    assert not polls, "the update coordinator of the failed setup is still polling"


async def test_cancelled_setup_cleans_up(harness, monkeypatch):
    reached = asyncio.Event()
    async def never_finishes(*args, **kwargs):
        reached.set()
        await asyncio.sleep(3600)
    harness.forward.side_effect = never_finishes

    setup = asyncio.ensure_future(harness.setup())
    await asyncio.wait_for(reached.wait(), 5)
    assert len(harness.device.live()) == 1
    setup.cancel()
    await asyncio.wait({setup}, timeout=5)        # Home Assistant may absorb the cancellation
    assert setup.done()
    assert not harness.device.live()
    assert harness.entry.runtime_data.ble_coordinator.is_closed


async def test_update_coordinator_is_tied_to_the_entry_and_polls_on_its_own(harness, caplog):
    await harness.setup()
    update_coordinator = harness.entry.runtime_data.update_coordinator
    assert update_coordinator.config_entry is harness.entry
    # poll sets the connection up itself, a setup_method would bypass its error handling
    assert update_coordinator.setup_method is None

    seen = []
    update_coordinator.async_add_listener(
        lambda: seen.append(update_coordinator.last_update_success)
    )
    with caplog.at_level(logging.WARNING):
        harness.device.connect_error = BleakError("unreachable")
        harness.device.drop_link()
        await asyncio.sleep(2.5)                  # the scheduled 1 second polling notices
        assert seen and seen[-1] is False
        harness.device.connect_error = None
        await asyncio.sleep(2.5)
        assert seen[-1] is True
        assert await harness.unload()             # with the polling under way
    assert len(problems(caplog)) == 1, problems(caplog)   # just the one "Error fetching"
    assert not harness.device.live()


def test_the_login_status_is_not_part_of_the_link_check():
    status = next(
        characteristic
        for service in const.taco_gatt.services
        for characteristic in service.characteristics
        if characteristic.name == "status"
    )
    assert status.link_check is False


def make_flow(monkeypatch, step, entry, discovered):
    flow = ha_taco.config_flow.TacoConfigFlow()
    flow.hass = None
    monkeypatch.setattr(flow, f"_get_{step}_entry", lambda: entry)
    monkeypatch.setattr(
        ble_config_flow, "async_discovered_service_info", lambda hass, connectable: discovered
    )
    return flow


FLOW_ENTRY = types.SimpleNamespace(
    data={"ble_config_device_address": BLE_DEVICE.address}, unique_id=BLE_DEVICE.address
)


async def test_reauth_prompts_first_and_aborts_if_the_device_is_not_in_sight(monkeypatch):
    """Rather than fail with a StopIteration, or abort before the user is told anything."""
    flow = make_flow(monkeypatch, "reauth", FLOW_ENTRY, [])
    result = await flow.async_step_reauth()
    assert result["type"] == "form" and result["step_id"] == "reauth_confirm"
    result = await flow.async_step_reauth_confirm({})
    assert result["type"] == "abort" and result["reason"] == "no_devices_found"


async def test_reconfigure_aborts_if_the_device_is_not_in_sight(monkeypatch):
    flow = make_flow(monkeypatch, "reconfigure", FLOW_ENTRY, [])
    result = await flow.async_step_reconfigure()
    assert result["type"] == "abort" and result["reason"] == "no_devices_found"


def test_flow_finds_the_device_by_the_address_of_the_entry(monkeypatch):
    info = types.SimpleNamespace(address=BLE_DEVICE.address)
    other = types.SimpleNamespace(address="11:22:33:44:55:66")
    flow = make_flow(monkeypatch, "reauth", FLOW_ENTRY, [other, info])
    assert flow._discovery_info_for(FLOW_ENTRY) is info

    # Whatever the case, and from the unique id when the data has no address.
    lower = types.SimpleNamespace(data={"ble_config_device_address": BLE_DEVICE.address.lower()}, unique_id=None)
    assert flow._discovery_info_for(lower) is info
    only_unique_id = types.SimpleNamespace(data={}, unique_id=BLE_DEVICE.address)
    assert flow._discovery_info_for(only_unique_id) is info
    assert flow._discovery_info_for(types.SimpleNamespace(data={}, unique_id=None)) is None
