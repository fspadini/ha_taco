"""Data Update Coordinator for the Home Assistant Taco integration."""

from __future__ import annotations

import logging
import asyncio
import time
from functools import partial

from dataclasses import dataclass
from datetime import timedelta, datetime
from typing import Callable, Protocol

from bleak.backends.device import BLEDevice
from bleak import BleakClient
from bleak.exc import BleakCharacteristicNotFoundError, BleakError
from bleak_retry_connector import establish_connection, BleakClientWithServiceCache

from homeassistant.components import bluetooth
from homeassistant.core import HomeAssistant
from homeassistant.helpers.update_coordinator import UpdateFailed

from .gatt import Gatt, Characteristic, Property, ReadAction

_LOGGER = logging.getLogger(__name__)

DEFAULT_AFTER_WRITE_INTERVAL = timedelta(seconds=5)
DEFAULT_AFTER_NOTIFICATION_INTERVAL = timedelta(seconds=5)
DEFAULT_UPDATE_INTERVAL = timedelta(seconds=1)

# Nothing is polled on a steady interval (every characteristic is either read
# once or subscribed to), so an established link is otherwise never exercised
# and a dead one would go unnoticed, leaving the entities frozen on their last
# value. Re-read the subscribed characteristics this often: a failure exposes
# the dead link, and a success picks up any notification that got lost.
LINK_CHECK_INTERVAL = timedelta(seconds=60)

# A read on a dead link normally fails right away, this is only so a read that
# hangs cannot stall polling forever.
LINK_CHECK_TIMEOUT = timedelta(seconds=15)

# Likewise for disconnecting a client that already failed.
DISCONNECT_TIMEOUT = timedelta(seconds=5)

# And for subscribing and the initial reads on a fresh connection.
SETUP_TIMEOUT = timedelta(seconds=30)

# And for a single write or read made on request.
REQUEST_TIMEOUT = timedelta(seconds=30)

# When setup fails on a connection that was established fine (so reconnecting
# right away would most likely just fail the same way), wait this long before
# connecting again, doubling each time. Otherwise every 1 second poll would
# connect, fail and disconnect.
MIN_SETUP_RETRY_DELAY = timedelta(seconds=5)
MAX_SETUP_RETRY_DELAY = timedelta(seconds=60)

# What a broken Bluetooth link raises (every bleak_retry_connector error is a
# BleakError). These are expected whenever the device or the proxy goes away,
# unlike any other exception, which is a bug worth a traceback.
_CONNECTION_ERRORS = (BleakError, TimeoutError, EOFError, BrokenPipeError)

# BleakErrors that are not about the link. The device (or a stale cache of
# its services) does not have a characteristic we expect, and reconnecting
# will not change that, so it should be as loud as any other bug.
_NOT_CONNECTION_ERRORS = (BleakCharacteristicNotFoundError,)


def is_connection_error(err: BaseException) -> bool:
    """Whether the error (or every error in a TaskGroup's group) is a broken link."""
    if isinstance(err, BaseExceptionGroup):
        return all(is_connection_error(inner) for inner in err.exceptions)
    return isinstance(err, _CONNECTION_ERRORS) and not isinstance(
        err, _NOT_CONNECTION_ERRORS
    )


def _contains_connection_error(err: BaseException) -> bool:
    """Whether the error is, or a TaskGroup's group contains, a broken link."""
    if isinstance(err, BaseExceptionGroup):
        return any(_contains_connection_error(inner) for inner in err.exceptions)
    return is_connection_error(err)


def _contains_error(err: BaseException, kind: type | tuple[type, ...]) -> bool:
    """Whether the error is, or a TaskGroup's group contains, an error of that kind."""
    if isinstance(err, BaseExceptionGroup):
        return any(_contains_error(inner, kind) for inner in err.exceptions)
    return isinstance(err, kind)


class NotConnectedError(BleakError):
    """There was no connection to send the request over, so the device never got it.

    Only raised where that is certain: the connection could not be made, or
    the client was already disconnected before the request went out. A
    request that failed part way (even because the link dropped under it)
    is not this, since the device may well have received it.
    """


async def _request(client: BleakClient, request) -> any:
    """Await a request to the device, telling a dropped link from a missing characteristic.

    When the link drops, the client forgets the device's services, and the
    next request fails with "characteristic not found" before it gets as far
    as noticing it is not connected. That is the link, not the device.
    """
    try:
        return await request
    except BleakCharacteristicNotFoundError as err:
        if client.is_connected:
            raise
        raise NotConnectedError(f"Not connected ({err})") from err
    except Exception as err:
        if client.is_connected or isinstance(err, _CONNECTION_ERRORS):
            raise
        # Whatever a client that is no longer connected raises is about the
        # link, not a bug of ours. (Home Assistant's client, once it has
        # given up on its Bluetooth adapter, raises an AttributeError.) Not
        # a NotConnectedError though: this may come after the request went out.
        raise BleakError(f"Not connected ({type(err).__name__}: {err})") from err


def _first_connection_error(err: BaseException) -> BaseException:
    """The first broken link error in a TaskGroup's group, the error itself if there is none."""
    if isinstance(err, BaseExceptionGroup):
        for inner in err.exceptions:
            found = _first_connection_error(inner)
            if is_connection_error(found):
                return found
    return err


def describe_error(err: BaseException) -> str:
    """A one line description, digging the first real error out of a TaskGroup's group."""
    while isinstance(err, BaseExceptionGroup) and err.exceptions:
        err = err.exceptions[0]
    return str(err) or type(err).__name__


class _GattReadResult(Protocol):
    """The transformed result of a gatt characteristic read."""

    @property
    def key(self) -> str:
        """The key to be used in the data returned from this UpdateCoordinator."""

    @property
    def value(self) -> any:
        """The value to be used in the data returned from this UpdateCoordinator."""


@dataclass
class _LocalGattReadResult:
    """Implementation for gatt read result."""

    key: str
    value: any


class _GattWriteRequest(Protocol):
    """The untransformed request to write out to a gatt characteristic."""

    @property
    def action(self) -> str:
        """The particular characteristic action to invoke."""

    @property
    def extra(self) -> any:
        """The extra arguments and data to pass to the characteristic."""


async def _write_gatt(
    client: BleakClient,
    characteristic: Characteristic,
    bytez: bytearray | None,
) -> None:
    """Send the client a write gatt request for the characteristic."""

    # Data might contain passwords
    _LOGGER.info("Writing data (hidden) out to GATT uuid %s", characteristic.uuid)
    await _request(client, client.write_gatt_char(characteristic.uuid, bytez))
    await asyncio.sleep(0.1)  # 100 milliseconds


async def _read_gatt(
    client: BleakClient,
    characteristic: Characteristic,
    handler: Callable,
    quiet: bool = False,
) -> None:
    """Send the client a read gatt request for the characteristic.

    Quiet reads (the routine link check) log at debug rather than info.
    """

    bytez = await _request(client, client.read_gatt_char(characteristic.uuid))
    _LOGGER.log(
        logging.DEBUG if quiet else logging.INFO,
        "For GATT uuid %s, got bytes %s",
        characteristic.uuid,
        bytez,
    )
    transformed_result = characteristic.read_transform(bytez)
    await handler(transformed_result)


async def _setup_notification_subscriptions(
    client: BleakClient, characteristic: Characteristic, handler: Callable
) -> None:
    """Sets up and listens to gatt notifications for the characteristic."""

    async def handle_notification(_: any, bytez: bytearray):
        # Bleak runs this in a task of its own and never looks at the
        # outcome, so an error here has to be logged here or it is lost.
        try:
            _LOGGER.info("For GATT uuid %s, got bytes %s", characteristic.uuid, bytez)
            transformed_result = characteristic.read_transform(bytez)
            await handler(transformed_result, is_from_notification=True)
        except Exception:
            _LOGGER.exception(
                "Failed to handle a notification for GATT uuid %s", characteristic.uuid
            )

    await _request(
        client, client.start_notify(characteristic.uuid, handle_notification)
    )


class BleDataUpdateCoordinator:
    """Utility methods for a DataUpdateCoordinator."""

    # Should probably attempt to use an ActiveBluetoothDataUpdateCoordinator
    # scheme in the future instead of the raw DataUpdateCoordinator. Since
    # it contains a bluetooth device already for us and a few other niceties.

    def __init__(
        self,
        hass: HomeAssistant,
        ble_device: BLEDevice,
        gatt: Gatt,
    ):
        self._hass = hass
        self._ble_device = ble_device
        self._gatt = gatt

        self._results = {}

        self._client_lock = asyncio.Lock()
        self._client = None

        # Whether the current client has its notifications subscribed and the
        # initial reads done. A client that is merely connected is not enough.
        self._setup_complete = False
        # When the link last proved it works (time.monotonic), see _check_link.
        self._link_checked_at = 0.0
        # Set on unload, so a request still in flight cannot reconnect and
        # leave behind a connection nothing will ever close.
        self._closed = False

        # Backoff after a failed setup, see MIN_SETUP_RETRY_DELAY.
        self._setup_retry_at = 0.0
        self._setup_retry_delay = 0.0

        # Counts notifications, and remembers the count at each key's latest
        # one, so a read that started before a notification can be told apart
        # from one that started after it. See _consume_result.
        self._notification_count = 0
        self._notified_at: dict[str, int] = {}

        # The connect in progress, so unload can cancel it rather than wait
        # for every retry to run out.
        self._connect_task: asyncio.Task | None = None
        # Whether the last poll failed, see poll.
        self._last_poll_failed = False

        # Held for a sequence of requests that belongs together, such as
        # logging in and then sending a command. Polling takes it too, so its
        # housekeeping (setting up a new connection, checking the link, and
        # with that possibly dropping the connection) waits for the sequence
        # to finish. Otherwise the sequence would fail half way and be sent
        # again, password included.
        self.session_lock = asyncio.Lock()
        # Disconnects still running after we stopped waiting for them.
        self._disconnect_tasks: set[asyncio.Task] = set()

        self.update_interval = DEFAULT_UPDATE_INTERVAL

    async def _consume_result(
        self,
        result: _GattReadResult,
        is_from_notification: bool = False,
        quiet: bool = False,
        read_started_at: int | None = None,
    ) -> None:
        """Add new incoming data to our current results.

        For a read, read_started_at is the notification count from before the
        request was sent. The reply to a read can be handled after a
        notification that the device sent later, and would then put the old
        value back, so a read loses to any notification that arrived since.
        """

        if not result or not hasattr(result, "key") or not hasattr(result, "value"):
            _LOGGER.warning(
                "Rejected non GattReadResult, make sure to use a gatt transform: %s",
                result,
            )
            return

        _LOGGER.log(
            logging.DEBUG if quiet else logging.INFO,
            "Updating gatt results with (%s): %s",
            result,
            "notification" if is_from_notification else "poll",
        )

        if is_from_notification:
            self._notification_count += 1
            self._notified_at[result.key] = self._notification_count
        elif (
            read_started_at is not None
            and self._notified_at.get(result.key, 0) > read_started_at
        ):
            _LOGGER.debug(
                "Ignoring read of %s, a notification since has a newer value",
                result.key,
            )
            return

        self._results[result.key] = result.value

    def _is_connected(self) -> bool:
        return self._client is not None and self._client.is_connected

    def _latest_ble_device(self) -> BLEDevice:
        """Look the device up again, it may now be reachable through a different proxy."""
        ble_device = bluetooth.async_ble_device_from_address(
            self._hass, self._ble_device.address, connectable=True
        )
        if ble_device:
            self._ble_device = ble_device
        return self._ble_device

    def _log_failure(self, message: str, err: BaseException) -> None:
        """Log a failed request, with a traceback only when it is not just a broken link.

        A broken link is reported once by whoever called us (Home Assistant
        logs the UpdateFailed that poll raises, the write loop logs its own
        warning), so here it only goes to debug.
        """
        if is_connection_error(err):
            _LOGGER.debug(
                "%s %s: %s", message, self._ble_device.address, describe_error(err)
            )
        else:
            _LOGGER.exception("%s %s", message, self._ble_device.address)

    def _on_disconnect(self, client: BleakClient) -> None:
        """Bleak calls this synchronously, so schedule the async clear."""
        if client is not self._client:
            # A client that was already replaced or dropped. Clearing now
            # would wipe the data the current client has read, and nothing
            # would read it again.
            return
        self._setup_complete = False
        self._hass.async_create_task(self.force_data_clear())

    async def _drop_client(self, client: BleakClient | None) -> None:
        """Forget a client that failed, so the next call reconnects instead of reusing it.

        When the proxy's API connection dies, the client can keep reporting
        is_connected while every request fails with "Not connected".

        Takes the client that failed, since polling and the write loop share
        the connection: by the time one of them reports a failure, the other
        may already have replaced the client, and the replacement (and the
        data it has read) must be left alone.
        """
        if client is None:
            return

        async with self._client_lock:
            if self._client is not client:
                # Already dropped or replaced, and with that already asked to
                # disconnect (or it was disconnected to begin with). Asking
                # again is not just pointless: a disconnect goes by the
                # device's address, so it would take down the connection
                # that replaced this one.
                return
            self._client = None
            self._setup_complete = False
            # Before the disconnect below, which can be slow, so this
            # can never clear data read by the next client.
            await self.force_data_clear()

        await self._disconnect(client)

    async def _forget_stale_services(self, client: BleakClient, err: BaseException) -> bool:
        """If a characteristic was missing, clear the cached services, returns whether it did.

        The services Home Assistant cached for this device may be out of
        date (a firmware update, say). The next connection then discovers
        them afresh, so the caller should drop the client.
        """
        if not _contains_error(err, BleakCharacteristicNotFoundError):
            return False
        try:
            await client.clear_cache()
        except Exception:
            _LOGGER.debug(
                "Could not clear the service cache of device %s",
                self._ble_device.address,
                exc_info=True,
            )
        return True

    @property
    def is_closed(self) -> bool:
        """Whether shutdown was called, after which nothing connects anymore."""
        return self._closed

    async def _disconnect(self, client: BleakClient) -> None:
        """Disconnect, waiting only so long, and never raising.

        A disconnect that takes longer is left to finish on its own rather
        than cancelled, so the proxy still gets told to free the connection
        slot.
        """

        async def disconnect() -> None:
            try:
                await client.disconnect()
            except Exception:  # The link is already broken, nothing more to do.
                _LOGGER.debug(
                    "Ignoring error disconnecting from device %s",
                    self._ble_device.address,
                    exc_info=True,
                )

        task = asyncio.ensure_future(disconnect())
        self._disconnect_tasks.add(task)
        task.add_done_callback(self._disconnect_tasks.discard)
        # asyncio.wait neither cancels the task on a timeout, nor when we
        # are cancelled ourselves.
        _, pending = await asyncio.wait({task}, timeout=DISCONNECT_TIMEOUT.total_seconds())
        if pending:
            _LOGGER.debug(
                "Still disconnecting from device %s, not waiting for it any longer",
                self._ble_device.address,
            )

    async def _make_client(self) -> BleakClient:
        async with self._client_lock:
            if self._closed:
                raise NotConnectedError(
                    f"The connection to {self._ble_device.address} was shut down"
                )
            if not self._is_connected():
                self._setup_complete = False
                if self._client is not None:
                    # Replacing a client that disconnected. Its disconnect
                    # callback normally cleared the data already, but make
                    # sure nothing it read outlives it.
                    self._client = None
                    await self.force_data_clear()
                # In a task of its own so that shutdown can cancel it.
                self._connect_task = asyncio.ensure_future(
                    establish_connection(
                        client_class = BleakClientWithServiceCache,
                        device = self._latest_ble_device(),
                        name = self._ble_device.address,
                        disconnected_callback = self._on_disconnect,
                        ble_device_callback = self._latest_ble_device,
                    )
                )
                try:
                    self._client = await self._connect_task
                except asyncio.CancelledError:
                    task = self._connect_task
                    if asyncio.current_task().cancelling():
                        # We are the one being cancelled (which cancels the
                        # connect too). If the connect had just finished,
                        # keep the client so that it can still be closed.
                        if task.done() and not task.cancelled() and not task.exception():
                            self._client = task.result()
                        raise
                    # The connect was cancelled, not us: by shutdown, or by
                    # something inside it. Our caller gets an ordinary error
                    # rather than a stray cancellation.
                    reason = "was shut down" if self._closed else "was cancelled"
                    raise NotConnectedError(
                        f"Connecting to {self._ble_device.address} {reason}"
                    ) from None
                except Exception as err:
                    await self.force_data_clear()
                    self._log_failure("Failed to setup ble client for device", err)
                    if is_connection_error(err):
                        raise NotConnectedError(describe_error(err)) from err
                    raise
                finally:
                    self._connect_task = None
            # Read under the lock, so this is never a client being replaced.
            return self._client

    def _link_check_characteristics(self) -> list[Characteristic]:
        """Subscribed characteristics that are also fine to re-read routinely."""
        return [
            characteristic
            for service in self._gatt.services
            for characteristic in service.characteristics
            if Property.READ in characteristic.properties
            and characteristic.read_action == ReadAction.SUBSCRIBE
            and characteristic.link_check
        ]

    async def setup(self) -> BleakClient:
        """Initialize a client and establish subscriptions, returns the set up client."""
        if self._is_connected() and self._setup_complete:
            return self._client

        if time.monotonic() < self._setup_retry_at:
            raise BleakError(
                f"Setting up {self._ble_device.address} failed, waiting to retry"
            )

        client = await self._make_client()

        # After connecting, which clears the data of a client it replaces.
        await self.force_data_update()

        # These are characteristics that we cannot read directly,
        # instead we get notifications whenever their value changes.
        notification_gatt_characteristics = [
                characteristic
                for service in self._gatt.services
                for characteristic in service.characteristics
                if Property.NOTIFY in characteristic.properties
                and characteristic.read_action == ReadAction.SUBSCRIBE
            ]

        # These are characteristics that we are expected to read just once
        # when we first connect to the device. Subscribed characteristics are
        # read too, otherwise they stay unknown until their value next changes.
        index_gatt_characteristics = [
                characteristic
                for service in self._gatt.services
                for characteristic in service.characteristics
                if Property.READ in characteristic.properties
                and characteristic.read_action
                in (ReadAction.INDEX, ReadAction.SUBSCRIBE)
            ]

        step = "Failed to setup notifications for device"
        try:
            async with asyncio.timeout(SETUP_TIMEOUT.total_seconds()):
                async with asyncio.TaskGroup() as group:
                    for characteristic in notification_gatt_characteristics:
                        group.create_task(
                            _setup_notification_subscriptions(
                                client, characteristic, self._consume_result
                            )
                        )

                step = "Failed to index device"
                handler = partial(
                    self._consume_result, read_started_at=self._notification_count
                )
                async with asyncio.TaskGroup() as group:
                    for characteristic in index_gatt_characteristics:
                        group.create_task(_read_gatt(client, characteristic, handler))
        except (Exception, asyncio.CancelledError) as err:
            if isinstance(err, Exception):
                self._log_failure(step, err)
            if isinstance(err, Exception) and client.is_connected:
                # The connection itself worked and is still up, so the next
                # attempt would most likely fail the same way. Back off
                # rather than reconnect on every poll. (Not when the link
                # dropped part way: then reconnecting is exactly what helps.)
                self._setup_retry_delay = min(
                    max(
                        self._setup_retry_delay * 2,
                        MIN_SETUP_RETRY_DELAY.total_seconds(),
                    ),
                    MAX_SETUP_RETRY_DELAY.total_seconds(),
                )
                self._setup_retry_at = time.monotonic() + self._setup_retry_delay
                await self._forget_stale_services(client, err)
            # Never keep a half set up client (also when cancelled part way).
            # It still counts as connected, so it would be reused as is,
            # without its notifications, and the entities would silently
            # stop updating until a reload.
            await self._drop_client(client)
            raise

        if client is not self._client or not client.is_connected:
            # It disconnected, or the write loop dropped it, just as setup
            # finished. Its data is gone, start over on the next poll.
            raise BleakError(
                f"The connection to {self._ble_device.address} was lost during setup"
            )

        self._setup_complete = True
        self._setup_retry_delay = 0.0
        self._link_checked_at = time.monotonic()
        return client

    async def _check_link(self, client: BleakClient) -> BleakClient:
        """Every so often, prove the link still works by re-reading the subscribed state.

        Returns the client to carry on with, a new one if it had to reconnect.

        When the proxy's connection to Home Assistant dies, the client can
        keep reporting is_connected while no notification will ever arrive
        again. Nothing else reads from an established link, so this is what
        notices, and reconnects.
        """

        if time.monotonic() - self._link_checked_at < LINK_CHECK_INTERVAL.total_seconds():
            return client

        if not self._link_check_characteristics():
            return client  # Nothing to check the link with.

        handler = partial(
            self._consume_result,
            quiet=True,
            read_started_at=self._notification_count,
        )
        try:
            async with asyncio.timeout(LINK_CHECK_TIMEOUT.total_seconds()):
                async with asyncio.TaskGroup() as group:
                    for characteristic in self._link_check_characteristics():
                        group.create_task(
                            _read_gatt(client, characteristic, handler, quiet=True)
                        )
        except Exception as err:
            if self._closed:
                # Unloaded under us, which is why the reads failed.
                raise NotConnectedError(
                    f"The connection to {self._ble_device.address} was shut down"
                ) from err
            if await self._forget_stale_services(client, err):
                # A characteristic is missing. Reconnect to rediscover the
                # services, if it is still missing after that setup says so.
                _LOGGER.warning(
                    "Device %s no longer has a characteristic it had, reconnecting "
                    "to discover its services again: %s",
                    self._ble_device.address,
                    describe_error(err),
                )
                self._link_checked_at = time.monotonic()
                await self._drop_client(client)
                return await self.setup()
            if not is_connection_error(err):
                # A bug in handling what was read (or part of it). Log it
                # here and carry on, rather than fail the poll: that would
                # make every entity unavailable for a moment, once a minute.
                self._log_failure("Failed to check the link to device", err)
                # And don't run into the same bug again on every poll.
                self._link_checked_at = time.monotonic()
                if not _contains_connection_error(err):
                    return client
                # Some of the reads did fail on the link, so it is dead too.
            # Not a warning: if the reconnect works nobody needs to know,
            # and if it does not, Home Assistant reports that.
            _LOGGER.info(
                "The connection to device %s stopped responding, reconnecting: %s",
                self._ble_device.address,
                describe_error(_first_connection_error(err)),
            )
            await self._drop_client(client)
            return await self.setup()

        self._link_checked_at = time.monotonic()
        return client

    async def poll(self) -> dict[str, any]:
        """Poll the device.

        Raises UpdateFailed when the Bluetooth link is down, which is how a
        DataUpdateCoordinator expects to be told the device is unavailable.
        Home Assistant then logs one line, and one more on recovery, instead
        of an "Unexpected error" with a traceback on every failed attempt.
        """
        try:
            data = await self._poll()
        except Exception as err:
            if is_connection_error(err) and self._closed and not self._last_poll_failed:
                # Unloaded while this poll was under way. Nobody is listening
                # anymore, and it is not a failure worth an error in the log.
                # (If polls were already failing, carry on failing: Home
                # Assistant only logs the change, and "recovered" would be
                # just as wrong.)
                return {}
            self._last_poll_failed = True
            if is_connection_error(err):
                raise UpdateFailed(
                    f"Bluetooth connection to {self._ble_device.address} failed: "
                    f"{describe_error(err)}"
                ) from err
            raise
        self._last_poll_failed = False
        return data

    async def _poll(self) -> dict[str, any]:
        async with self.session_lock:
            return await self._poll_in_session()

    async def _poll_in_session(self) -> dict[str, any]:
        _LOGGER.debug("Polling for new data for device %s", self._ble_device.address)

        # Does nothing unless we lost connection at some point (or a write
        # reconnected without setting up), then it re-does our notifications.
        client = await self.setup()

        # These are characteristics we should constantly request new updates for.
        poll_gatt_characteristics = [
                characteristic
                for service in self._gatt.services
                for characteristic in service.characteristics
                if Property.READ in characteristic.properties
                and characteristic.read_action == ReadAction.POLL
            ]

        try:
            async with asyncio.TaskGroup() as group:
                for characteristic in poll_gatt_characteristics:
                    group.create_task(
                        _read_gatt(client, characteristic, self._consume_result)
                    )
        except Exception as err:
            self._log_failure("Failed to poll device", err)
            await self._drop_client(client)
            raise

        client = await self._check_link(client)

        if client is not self._client or not self._setup_complete:
            # The write loop dropped the client (and with it the data) while
            # we were reading from it. What is left is incomplete, so report
            # a failure rather than hand it out, the next poll sets up again.
            raise BleakError(
                f"The connection to {self._ble_device.address} was lost during the poll"
            )

        return self._results.copy()

    async def write(self, actions: list[_GattWriteRequest]) -> None:
        """Write to the device."""

        _LOGGER.debug("Writing data to device %s", self._ble_device.address)

        write_gatt_characteristics = [
            characteristic
            for service in self._gatt.services
            for characteristic in service.characteristics
            if Property.WRITE in characteristic.properties
        ]

        client = await self._make_client()
        try:
            for action in actions:
                for characteristic in write_gatt_characteristics:
                    bytez = characteristic.write_transform(action.action, action.extra)
                    if not bytez:
                        continue

                    # The actions are deliberately a list and thus
                    # must be processed in order and synchronously.

                    async with asyncio.timeout(REQUEST_TIMEOUT.total_seconds()):
                        await _write_gatt(client, characteristic, bytez)
        except Exception as err:
            await self._after_request_failure("Failed to write data to device", client, err)
            raise

    async def _after_request_failure(
        self, message: str, client: BleakClient, err: Exception
    ) -> None:
        """Log a failed write or read, and drop the client if the failure is about the link.

        Only a failed request says anything about the link. A bug in a
        transform, say, is no reason to disconnect.
        """
        self._log_failure(message, err)
        stale = await self._forget_stale_services(client, err)
        if stale or is_connection_error(err):
            await self._drop_client(client)

    async def read(self, uuid: str) -> any:
        """Read one characteristic now and return its transformed value."""

        characteristic = next(
            (
                characteristic
                for service in self._gatt.services
                for characteristic in service.characteristics
                if characteristic.uuid == uuid
            ),
            None,
        )
        if characteristic is None:
            raise ValueError(f"There is no characteristic {uuid} in the GATT table")

        # A read replied to after a newer notification must not win, see _consume_result.
        read_started_at = self._notification_count

        client = await self._make_client()
        try:
            async with asyncio.timeout(REQUEST_TIMEOUT.total_seconds()):
                bytez = await _request(client, client.read_gatt_char(uuid))
        except Exception as err:
            await self._after_request_failure("Failed to read data from device", client, err)
            raise

        _LOGGER.info("For GATT uuid %s, got bytes %s", uuid, bytez)
        result = characteristic.read_transform(bytez)
        await self._consume_result(result, read_started_at=read_started_at)
        return result.value

    async def force_data_update(self) -> None:
        """Set a timestamp so that home assistant thinks there is new data."""
        await self._consume_result(
            _LocalGattReadResult("setup_timestamp", datetime.now())
        )

    async def force_data_clear(self) -> None:
        """Remove all result data."""
        self._results = {}

    async def shutdown(self) -> None:
        """Stop all clients and shutdown bluetooth connections."""
        self._closed = True
        if self._connect_task:
            # Whoever is connecting holds the client lock until every retry
            # has run out, don't wait for that.
            self._connect_task.cancel()
        async with self._client_lock:
            client, self._client = self._client, None
            self._setup_complete = False
        if client and client.is_connected:
            await self._disconnect(client)
        await self.force_data_clear()
