"""Tests for BleDataUpdateCoordinator, run against a fake BLE client.

No Bluetooth hardware or running Home Assistant is needed, see the README.
"""

import asyncio
import logging
import sys
import types
from pathlib import Path

import pytest
from bleak.exc import BleakCharacteristicNotFoundError, BleakError
from bleak_retry_connector import BleakOutOfConnectionSlotsError

# The real homeassistant.components.bluetooth pulls in the adapter and dbus
# stack. The coordinator only uses it to look a device up, so stub it out.
import homeassistant.components as _components

_bluetooth = types.ModuleType("homeassistant.components.bluetooth")
_bluetooth.async_ble_device_from_address = lambda hass, address, connectable=True: None
sys.modules["homeassistant.components.bluetooth"] = _bluetooth
_components.bluetooth = _bluetooth

# The integration lives at the repository root, and its __init__.py needs a
# running Home Assistant. Import the src package directly instead.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from homeassistant.helpers.update_coordinator import UpdateFailed  # noqa: E402

from src import ble_data_update_coordinator as mod  # noqa: E402
from src.gatt import Gatt, Service, Characteristic, Property, ReadAction  # noqa: E402
from src.taco_gatt_read_transform import ReadResult  # noqa: E402
from src import taco_init  # noqa: E402
from homeassistant.exceptions import ConfigEntryAuthFailed, ConfigEntryNotReady  # noqa: E402

ZONE, INDEX = "zone-uuid", "index-uuid"


def make_gatt(zone_transform=None):
    return Gatt(services=[Service(characteristics=[
        Characteristic(uuid=ZONE, properties=[Property.READ, Property.NOTIFY],
                       read_action=ReadAction.SUBSCRIBE,
                       read_transform=zone_transform or (lambda b: ReadResult("zone", bytes(b)))),
        Characteristic(uuid=INDEX, properties=[Property.READ],
                       read_action=ReadAction.INDEX,
                       read_transform=lambda b: ReadResult("index", bytes(b))),
        Characteristic(uuid="write-uuid", properties=[Property.WRITE],
                       write_transform=lambda action, extra: bytearray(b"x")),
    ])])


class FakeClient:
    def __init__(self, on_disconnect):
        self.on_disconnect = on_disconnect
        self.is_connected = True
        self.values = {ZONE: b"\x00", INDEX: b"\x07"}
        self.notify = {}
        self.read_error = None
        self.notify_error = None
        self.hang_reads = False
        self.reads = 0

    async def start_notify(self, uuid, cb):
        if self.notify_error:
            raise self.notify_error
        self.notify[uuid] = cb

    async def read_gatt_char(self, uuid):
        self.reads += 1
        if self.hang_reads:
            await asyncio.sleep(3600)
        if self.read_error:
            raise self.read_error
        return bytearray(self.values[uuid])

    async def write_gatt_char(self, uuid, data):
        pass

    async def disconnect(self):
        if self.is_connected:
            self.is_connected = False
            self.on_disconnect(self)


class Hass:
    def __init__(self):
        self.tasks = []

    def async_create_task(self, coro):
        task = asyncio.ensure_future(coro)
        self.tasks.append(task)
        return task


class Device:
    address = "AA:BB"


WRITE_REQUEST = types.SimpleNamespace(action="a", extra=None)


@pytest.fixture
def env(monkeypatch):
    state = types.SimpleNamespace(
        clients=[], connect_error=None, prepare=None, connect_gate=None, connecting=0
    )

    async def establish_connection(client_class, device, name, disconnected_callback, ble_device_callback):
        if state.connect_gate:
            state.connecting += 1
            await state.connect_gate.wait()
        if state.connect_error:
            raise state.connect_error
        client = FakeClient(disconnected_callback)
        if state.prepare:
            state.prepare(client)
        state.clients.append(client)
        return client

    monkeypatch.setattr(mod, "establish_connection", establish_connection)
    state.coord = mod.BleDataUpdateCoordinator(Hass(), Device(), make_gatt())
    return state


def expire_link_check(coord):
    coord._link_checked_at -= mod.LINK_CHECK_INTERVAL.total_seconds() + 1


def expire_setup_backoff(coord):
    coord._setup_retry_at = 0.0


async def test_happy_path(env):
    data = await env.coord.poll()
    assert data["zone"] == b"\x00" and data["index"] == b"\x07"
    assert ZONE in env.clients[0].notify
    reads = env.clients[0].reads
    await env.coord.poll()          # nothing is read between link checks
    assert env.clients[0].reads == reads and len(env.clients) == 1


async def test_connect_failure_is_update_failed_without_traceback(env, caplog):
    env.connect_error = BleakOutOfConnectionSlotsError("AA:BB: Failed to connect after 9 attempt(s)")
    with caplog.at_level(logging.INFO), pytest.raises(UpdateFailed) as err:
        await env.coord.poll()
    assert "Failed to connect after 9 attempt(s)" in str(err.value) and "AA:BB" in str(err.value)
    assert not [r for r in caplog.records if r.levelno >= logging.WARNING]
    env.connect_error = None        # the proxy came back
    assert (await env.coord.poll())["zone"] == b"\x00"


async def test_half_setup_client_is_never_reused(env):
    env.prepare = lambda c: setattr(c, "notify_error", BleakError("Not connected"))
    with pytest.raises(UpdateFailed):
        await env.coord.poll()
    first = env.clients[0]
    assert not first.is_connected and env.coord._client is None
    env.prepare = None
    expire_setup_backoff(env.coord)
    data = await env.coord.poll()
    assert len(env.clients) == 2 and ZONE in env.clients[1].notify
    assert data["zone"] == b"\x00"


async def test_index_read_failure_drops_client(env):
    env.prepare = lambda c: setattr(c, "read_error", BleakError("boom"))
    with pytest.raises(UpdateFailed) as err:
        await env.coord.poll()
    assert "boom" in str(err.value)
    assert not env.clients[0].is_connected


async def test_dead_link_is_detected_and_reconnected(env, caplog):
    await env.coord.poll()
    zombie = env.clients[0]
    zombie.read_error = BleakError("Not connected")   # still reports is_connected
    await env.coord.poll()                            # not due yet, nothing noticed
    assert len(env.clients) == 1
    expire_link_check(env.coord)
    env.prepare = lambda c: c.values.__setitem__(ZONE, b"\x04")
    with caplog.at_level(logging.WARNING):
        data = await env.coord.poll()
    assert len(env.clients) == 2 and not zombie.is_connected
    assert data["zone"] == b"\x04" and data["index"] == b"\x07"
    assert any("stopped responding" in r.message for r in caplog.records)


async def test_hung_read_times_out_and_reconnects(env, monkeypatch):
    monkeypatch.setattr(mod, "LINK_CHECK_TIMEOUT", mod.timedelta(seconds=0.05))
    await env.coord.poll()
    env.clients[0].hang_reads = True
    expire_link_check(env.coord)
    data = await env.coord.poll()
    assert len(env.clients) == 2 and data["zone"] == b"\x00"


async def test_dead_link_and_reconnect_fails(env):
    await env.coord.poll()
    env.clients[0].read_error = BleakError("Not connected")
    expire_link_check(env.coord)
    env.connect_error = BleakError("unreachable")
    with pytest.raises(UpdateFailed):
        await env.coord.poll()
    env.connect_error = None
    assert (await env.coord.poll())["zone"] == b"\x00"


async def test_link_check_heals_missed_notification(env, caplog):
    await env.coord.poll()
    env.clients[0].values[ZONE] = b"\x02"     # changed, notification never arrived
    assert (await env.coord.poll())["zone"] == b"\x00"
    expire_link_check(env.coord)
    with caplog.at_level(logging.INFO):
        assert (await env.coord.poll())["zone"] == b"\x02"
    assert not caplog.records                  # routine check is debug only
    assert len(env.clients) == 1


async def test_notification_updates_data(env):
    await env.coord.poll()
    await env.clients[0].notify[ZONE](None, bytearray(b"\x08"))
    assert (await env.coord.poll())["zone"] == b"\x08"


async def test_real_disconnect_clears_and_resetups(env):
    await env.coord.poll()
    await env.clients[0].disconnect()
    await asyncio.gather(*env.coord._hass.tasks)
    assert env.coord._results == {}
    data = await env.coord.poll()
    assert len(env.clients) == 2 and data["zone"] == b"\x00" and ZONE in env.clients[1].notify


async def test_stale_disconnect_callback_does_not_wipe_data(env):
    await env.coord.poll()
    old = env.clients[0]
    await env.coord._drop_client(old)
    await env.coord.poll()
    env.coord._on_disconnect(old)              # late callback from the old client
    await asyncio.gather(*env.coord._hass.tasks)
    assert (await env.coord.poll())["zone"] == b"\x00"
    assert env.coord._setup_complete


async def test_client_made_by_write_still_gets_set_up(env):
    await env.coord.write([WRITE_REQUEST])               # connects, but no subscriptions
    assert env.clients[0].notify == {}
    data = await env.coord.poll()
    assert len(env.clients) == 1 and ZONE in env.clients[0].notify and data["zone"] == b"\x00"


async def test_bug_is_not_masked_as_update_failed(env, caplog):
    def bad(_b):
        raise ValueError("transform bug")
    env.coord._gatt = make_gatt(zone_transform=bad)
    with caplog.at_level(logging.ERROR), pytest.raises(ExceptionGroup):
        await env.coord.poll()
    assert any(r.exc_info for r in caplog.records)


async def test_write_failure_still_raises_raw_error(env):
    await env.coord.poll()
    async def fail(uuid, data):
        raise BleakError("GATT error 252")
    env.clients[0].write_gatt_char = fail
    with pytest.raises(BleakError):
        await env.coord.write([WRITE_REQUEST])
    assert env.coord._client is None


async def test_cancelled_setup_drops_the_half_set_up_client(env):
    env.prepare = lambda c: setattr(c, "hang_reads", True)
    task = asyncio.ensure_future(env.coord.poll())
    await asyncio.sleep(0.01)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert not env.clients[0].is_connected and env.coord._client is None
    env.prepare = None
    assert (await env.coord.poll())["zone"] == b"\x00"
    assert len(env.clients) == 2


async def test_no_reconnect_after_shutdown(env):
    await env.coord.poll()
    await env.coord.shutdown()
    with pytest.raises(UpdateFailed):
        await env.coord.poll()
    with pytest.raises(BleakError):
        await env.coord.write([WRITE_REQUEST])
    assert len(env.clients) == 1 and not env.clients[0].is_connected


async def test_hung_disconnect_does_not_stall(env, monkeypatch):
    monkeypatch.setattr(mod, "DISCONNECT_TIMEOUT", mod.timedelta(seconds=0.05))
    await env.coord.poll()
    zombie = env.clients[0]
    zombie.read_error = BleakError("Not connected")
    async def hang():
        await asyncio.sleep(3600)
    zombie.disconnect = hang
    expire_link_check(env.coord)
    assert (await asyncio.wait_for(env.coord.poll(), 2))["zone"] == b"\x00"
    assert len(env.clients) == 2


async def test_slow_disconnect_of_dropped_client_keeps_new_clients_data(env):
    await env.coord.poll()
    a = env.clients[0]
    gate = asyncio.Event()
    orig = a.disconnect
    async def slow_disconnect():
        await gate.wait()
        await orig()
    a.disconnect = slow_disconnect
    async def fail(uuid, data):
        raise BleakError("Not connected")
    a.write_gatt_char = fail

    async def writer():
        with pytest.raises(BleakError):
            await env.coord.write([WRITE_REQUEST])
    w = asyncio.ensure_future(writer())
    await asyncio.sleep(0.01)            # write failed, _drop_client is awaiting a.disconnect()
    data = await env.coord.poll()        # HA's next poll: new client, fully set up
    assert len(env.clients) == 2 and data["index"] == b"\x07"
    gate.set()
    await w                             # the old disconnect finally returns
    data = await env.coord.poll()
    assert len(env.clients) == 2
    assert data.get("index") == b"\x07", f"data wiped, now {data}"


async def test_failure_on_replaced_client_keeps_the_healthy_one(env):
    await env.coord.poll()
    a = env.clients[0]
    gate = asyncio.Event()
    async def slow_fail(uuid, data):
        await gate.wait()
        raise BleakError("Not connected")
    a.write_gatt_char = slow_fail
    a.read_error = BleakError("Not connected")
    w = asyncio.ensure_future(env.coord.write([WRITE_REQUEST]))   # in flight on A
    await asyncio.sleep(0.01)
    expire_link_check(env.coord)
    await env.coord.poll()                # link check notices, reconnects as B
    b = env.clients[1]
    assert env.coord._client is b and env.coord._setup_complete
    gate.set()
    with pytest.raises(BleakError):
        await w                           # A's write finally fails
    assert b.is_connected and env.coord._client is b, "healthy replacement client was dropped"


async def test_unload_during_link_check_does_not_reconnect(env):
    await env.coord.poll()
    a = env.clients[0]
    gate = asyncio.Event()
    async def read(uuid):
        await gate.wait()
        if not a.is_connected:
            raise BleakError("Not connected")
        return bytearray(a.values[uuid])
    a.read_gatt_char = read
    expire_link_check(env.coord)
    p = asyncio.ensure_future(env.coord.poll())
    await asyncio.sleep(0.01)
    await env.coord.shutdown()            # unload
    gate.set()
    try:
        await p
    except Exception:
        pass
    assert not any(c.is_connected for c in env.clients), "connection left open after shutdown"


async def test_persistent_setup_failure_backs_off(env):
    """Setup that always fails must not connect and disconnect on every poll."""
    def prepare(client):
        original = client.read_gatt_char
        async def read(uuid):
            if uuid == INDEX:
                raise BleakError("Characteristic index-uuid was not found!")
            return await original(uuid)
        client.read_gatt_char = read
    env.prepare = prepare
    for _ in range(10):
        with pytest.raises(UpdateFailed):
            await env.coord.poll()
    assert len(env.clients) == 1
    first_delay = env.coord._setup_retry_delay

    expire_setup_backoff(env.coord)
    with pytest.raises(UpdateFailed):
        await env.coord.poll()
    assert len(env.clients) == 2
    assert env.coord._setup_retry_delay == 2 * first_delay

    env.prepare = None                    # the device recovered
    expire_setup_backoff(env.coord)
    assert (await env.coord.poll())["index"] == b"\x07"
    assert env.coord._setup_retry_delay == 0


async def test_write_drop_during_link_check_is_not_a_partial_success(env):
    await env.coord.poll()
    a = env.clients[0]
    gate, in_read = asyncio.Event(), asyncio.Event()
    original_read = a.read_gatt_char
    async def slow_read(uuid):
        in_read.set()
        await gate.wait()
        return await original_read(uuid)
    a.read_gatt_char = slow_read
    async def fail(uuid, data):
        raise BleakError("GATT error")
    a.write_gatt_char = fail
    original_disconnect = a.disconnect
    async def slow_disconnect():
        gate.set()                        # the in-flight read replies land first
        await asyncio.sleep(0.05)
        await original_disconnect()
    a.disconnect = slow_disconnect

    expire_link_check(env.coord)
    poll = asyncio.ensure_future(env.coord.poll())
    await in_read.wait()
    with pytest.raises(BleakError):
        await env.coord.write([WRITE_REQUEST])
    with pytest.raises(UpdateFailed):
        await poll
    data = await env.coord.poll()         # and the next poll is whole again
    assert data["index"] == b"\x07" and data["zone"] == b"\x00"


async def test_disconnect_right_after_last_setup_read_is_not_an_empty_success(env):
    def prepare(client):
        if env.clients:
            return
        original = client.read_gatt_char
        left = {"reads": 2}
        async def read(uuid):
            value = await original(uuid)
            left["reads"] -= 1
            if left["reads"] == 0:
                client.is_connected = False
                client.on_disconnect(client)
            return value
        client.read_gatt_char = read
    env.prepare = prepare
    with pytest.raises(UpdateFailed):
        await env.coord.poll()
    await asyncio.gather(*env.coord._hass.tasks)
    assert not env.coord._setup_complete
    data = await env.coord.poll()
    assert data["zone"] == b"\x00" and ZONE in env.clients[-1].notify


async def test_stale_read_does_not_overwrite_newer_notification(env):
    await env.coord.poll()
    a = env.clients[0]
    original = a.read_gatt_char
    async def read(uuid):
        value = await original(uuid)      # the device answered with the old value
        if uuid == ZONE:                  # then a newer notification is handled first
            await a.notify[ZONE](None, bytearray(b"\x09"))
        return value
    a.read_gatt_char = read
    expire_link_check(env.coord)
    assert (await env.coord.poll())["zone"] == b"\x09"

    a.read_gatt_char = original           # a later read does win again
    a.values[ZONE] = b"\x0a"
    expire_link_check(env.coord)
    assert (await env.coord.poll())["zone"] == b"\x0a"


async def test_hung_setup_times_out(env, monkeypatch):
    monkeypatch.setattr(mod, "SETUP_TIMEOUT", mod.timedelta(seconds=0.05))
    env.prepare = lambda c: setattr(c, "hang_reads", True)
    with pytest.raises(UpdateFailed):
        await asyncio.wait_for(env.coord.poll(), 2)
    assert not env.clients[0].is_connected


async def test_notification_handler_error_is_logged_not_lost(env, caplog):
    await env.coord.poll()
    def bad(_bytes):
        raise ValueError("transform bug")
    env.coord._gatt.services[0].characteristics[0].read_transform = bad
    with caplog.at_level(logging.ERROR):
        await env.clients[0].notify[ZONE](None, bytearray(b"\x01"))   # must not raise
    assert any("Failed to handle a notification" in r.message and r.exc_info for r in caplog.records)
    assert env.coord._client is env.clients[0]


async def test_write_transform_bug_keeps_the_connection(env):
    await env.coord.poll()
    def bad(_action, _extra):
        raise ValueError("transform bug")
    env.coord._gatt.services[0].characteristics[2].write_transform = bad
    with pytest.raises(ValueError):
        await env.coord.write([WRITE_REQUEST])
    assert env.clients[0].is_connected and env.coord._client is env.clients[0]
    assert (await env.coord.poll())["index"] == b"\x07" and len(env.clients) == 1


async def test_read_of_unknown_characteristic_is_a_clear_error(env):
    with pytest.raises(ValueError, match="no characteristic nope"):
        await env.coord.read("nope")
    assert env.clients == []


async def test_read_returns_value_and_times_out(env, monkeypatch):
    await env.coord.poll()
    assert await env.coord.read(INDEX) == b"\x07"
    monkeypatch.setattr(mod, "REQUEST_TIMEOUT", mod.timedelta(seconds=0.05))
    env.clients[0].hang_reads = True
    with pytest.raises(TimeoutError):
        await env.coord.read(INDEX)
    assert not env.clients[0].is_connected


async def test_shutdown_does_not_wait_for_a_connect_in_progress(env):
    env.connect_gate = asyncio.Event()             # the connect never finishes
    poll = asyncio.ensure_future(env.coord.poll())
    while not env.connecting:
        await asyncio.sleep(0)
    await asyncio.wait_for(env.coord.shutdown(), 1)
    with pytest.raises(UpdateFailed):              # an ordinary failure, not a cancellation
        await poll
    assert env.clients == [] and env.coord._connect_task is None


async def test_cancelling_a_poll_cancels_its_connect(env):
    env.connect_gate = asyncio.Event()
    poll = asyncio.ensure_future(env.coord.poll())
    while not env.connecting:
        await asyncio.sleep(0)
    connect = env.coord._connect_task
    poll.cancel()
    with pytest.raises(asyncio.CancelledError):
        await poll
    await asyncio.sleep(0)
    assert connect.cancelled() and env.coord._connect_task is None
    env.connect_gate = None
    assert (await env.coord.poll())["zone"] == b"\x00"   # not left closed or locked


async def test_slow_disconnect_is_left_to_finish(env, monkeypatch):
    monkeypatch.setattr(mod, "DISCONNECT_TIMEOUT", mod.timedelta(seconds=0.05))
    await env.coord.poll()
    a = env.clients[0]
    gate = asyncio.Event()
    original = a.disconnect
    async def slow():
        await gate.wait()
        await original()
    a.disconnect = slow
    await asyncio.wait_for(env.coord._drop_client(a), 1)   # stops waiting...
    assert a.is_connected and len(env.coord._disconnect_tasks) == 1
    gate.set()                                             # ...but was not cancelled
    await asyncio.gather(*env.coord._disconnect_tasks)
    await asyncio.sleep(0)
    assert not a.is_connected and not env.coord._disconnect_tasks


async def test_missing_characteristic_is_a_bug_not_a_dead_link(env, caplog):
    cleared = []
    def prepare(client):
        async def read(uuid):
            raise BleakCharacteristicNotFoundError(uuid)
        async def clear_cache():
            cleared.append(client)
        client.read_gatt_char = read
        client.clear_cache = clear_cache
    env.prepare = prepare
    with caplog.at_level(logging.ERROR), pytest.raises(ExceptionGroup):
        await env.coord.poll()
    assert cleared == [env.clients[0]] and not env.clients[0].is_connected
    assert any(r.exc_info for r in caplog.records)
    with pytest.raises(UpdateFailed):                # and it still backs off
        await env.coord.poll()
    assert len(env.clients) == 1


async def test_link_check_skips_characteristics_that_opt_out(env):
    await env.coord.poll()
    env.coord._gatt.services[0].characteristics[0].link_check = False
    reads = env.clients[0].reads
    expire_link_check(env.coord)
    await env.coord.poll()
    assert env.clients[0].reads == reads


def test_the_login_status_is_not_part_of_the_link_check():
    """Guards the const.py entry, without importing const (it needs Home Assistant)."""
    source = (Path(__file__).resolve().parent.parent / "const.py").read_text()
    entry = source[source.index("38f63145"):]
    entry = entry[:entry.index("),")]
    assert "link_check=False" in entry


def make_runtime_data(coord, forced=True):
    return types.SimpleNamespace(
        address="AA:BB",
        ble_coordinator=coord,
        password=types.SimpleNamespace(value="secret"),
        force_zone_on=[forced] + [False] * 5,
        update_coordinator=types.SimpleNamespace(async_update_listeners=lambda: None),
    )


async def test_write_loop_stays_quiet_once_unloaded(env, caplog):
    runtime_data = make_runtime_data(env.coord)
    await env.coord.shutdown()
    state = {}
    with caplog.at_level(logging.WARNING):
        await taco_init._loop(state, runtime_data)
    assert not caplog.records and state == {}
    assert runtime_data.force_zone_on[0] is True and env.clients == []


async def test_write_loop_failure_during_unload_does_not_give_up(env, caplog, monkeypatch):
    runtime_data = make_runtime_data(env.coord)
    async def send(actions, coord):
        await coord.shutdown()                     # unloaded while the write was under way
        raise BleakError("was shut down")
    monkeypatch.setattr(taco_init, "_send_write_requests", send)
    state = {taco_init._FAILURES_KEY: taco_init._MAX_WRITE_ATTEMPTS - 1}
    with caplog.at_level(logging.WARNING):
        await taco_init._loop(state, runtime_data)
    assert not caplog.records and runtime_data.force_zone_on[0] is True


async def test_password_write_failing_on_the_link_is_not_an_auth_failure(env):
    password = types.SimpleNamespace(value="secret")
    env.connect_error = BleakError("unreachable")
    with pytest.raises(ConfigEntryNotReady):
        await taco_init._validate_password(password, env.coord)
    with pytest.raises(ConfigEntryAuthFailed):       # too long is still an auth problem
        await taco_init._validate_password(types.SimpleNamespace(value="x" * 21), env.coord)

