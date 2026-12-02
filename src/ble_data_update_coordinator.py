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
from bleak.exc import BleakError
from bleak_retry_connector import establish_connection, BleakClientWithServiceCache

from homeassistant.components import bluetooth
from homeassistant.core import HomeAssistant, callback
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
DISCONNECT_TIMEOUT = timedelta(seconds=10)

# And for subscribing and the initial reads on a fresh connection.
SETUP_TIMEOUT = timedelta(seconds=30)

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


def _is_connection_error(err: BaseException) -> bool:
    """Whether the error (or every error in a TaskGroup's group) is a broken link."""
    if isinstance(err, BaseExceptionGroup):
        return all(_is_connection_error(inner) for inner in err.exceptions)
    return isinstance(err, _CONNECTION_ERRORS)


def _describe_error(err: BaseException) -> str:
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
    await client.write_gatt_char(characteristic.uuid, bytez)
    await asyncio.sleep(0.1)  # 100 milliseconds


async def _read_gatt(
    client: BleakClient,
    characteristic: Characteristic,
    handler: Callable,
    quiet: bool = False,
) -> _GattReadResult:
    """Send the client a read gatt request for the characteristic.

    Quiet reads (the routine link check) log at debug rather than info.
    """

    bytez = await client.read_gatt_char(characteristic.uuid)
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
        _LOGGER.info("For GATT uuid %s, got bytes %s", characteristic.uuid, bytez)
        transformed_result = characteristic.read_transform(bytez)
        await handler(transformed_result, is_from_notification=True)

    await client.start_notify(characteristic.uuid, handle_notification)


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

        self._results_lock = asyncio.Lock()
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

        async with self._results_lock:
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
        if _is_connection_error(err):
            _LOGGER.debug(
                "%s %s: %s", message, self._ble_device.address, _describe_error(err)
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
            if self._client is client:
                self._client = None
                self._setup_complete = False
                # Before the disconnect below, which can be slow, so this
                # can never clear data read by the next client.
                await self.force_data_clear()

        try:
            async with asyncio.timeout(DISCONNECT_TIMEOUT.total_seconds()):
                await client.disconnect()
        except Exception:  # The link is already broken, nothing more to do.
            _LOGGER.debug(
                "Ignoring error disconnecting from device %s",
                self._ble_device.address,
                exc_info=True,
            )

    async def _make_client(self) -> BleakClient:
        async with self._client_lock:
            if self._closed:
                raise BleakError(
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
                try:
                    self._client = await establish_connection(
                        client_class = BleakClientWithServiceCache,
                        device = self._latest_ble_device(),
                        name = self._ble_device.address,
                        disconnected_callback = self._on_disconnect,
                        ble_device_callback = self._latest_ble_device,
                    )
                except Exception as err:
                    await self.force_data_clear()
                    self._log_failure("Failed to setup ble client for device", err)
                    raise
            # Read under the lock, so this is never a client being replaced.
            return self._client

    def _subscribed_characteristics(self) -> list[Characteristic]:
        """Characteristics we get notifications for, and can also read directly."""
        return [
            characteristic
            for service in self._gatt.services
            for characteristic in service.characteristics
            if Property.READ in characteristic.properties
            and characteristic.read_action == ReadAction.SUBSCRIBE
        ]

    @callback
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
                # The connection itself worked, so back off before the next
                # attempt rather than reconnecting on every poll.
                self._setup_retry_delay = min(
                    max(
                        self._setup_retry_delay * 2,
                        MIN_SETUP_RETRY_DELAY.total_seconds(),
                    ),
                    MAX_SETUP_RETRY_DELAY.total_seconds(),
                )
                self._setup_retry_at = time.monotonic() + self._setup_retry_delay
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

        handler = partial(
            self._consume_result,
            quiet=True,
            read_started_at=self._notification_count,
        )
        try:
            async with asyncio.timeout(LINK_CHECK_TIMEOUT.total_seconds()):
                async with asyncio.TaskGroup() as group:
                    for characteristic in self._subscribed_characteristics():
                        group.create_task(
                            _read_gatt(client, characteristic, handler, quiet=True)
                        )
        except Exception as err:
            if not _is_connection_error(err):
                self._log_failure("Failed to check the link to device", err)
                await self._drop_client(client)
                raise
            _LOGGER.warning(
                "The connection to device %s stopped responding, reconnecting: %s",
                self._ble_device.address,
                _describe_error(err),
            )
            await self._drop_client(client)
            return await self.setup()

        self._link_checked_at = time.monotonic()
        return client

    @callback
    async def poll(self) -> dict[str, any]:
        """Poll the device.

        Raises UpdateFailed when the Bluetooth link is down, which is how a
        DataUpdateCoordinator expects to be told the device is unavailable.
        Home Assistant then logs one line, and one more on recovery, instead
        of an "Unexpected error" with a traceback on every failed attempt.
        """
        try:
            return await self._poll()
        except Exception as err:
            if _is_connection_error(err):
                raise UpdateFailed(
                    f"Bluetooth connection to {self._ble_device.address} failed: "
                    f"{_describe_error(err)}"
                ) from err
            raise

    async def _poll(self) -> dict[str, any]:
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

        async with self._results_lock:
            return self._results.copy()

    @callback
    async def write(self, actions: list[_GattWriteRequest]) -> None:
        """Write to the device."""

        _LOGGER.debug("Writing data to device %s", self._ble_device.address)

        client = await self._make_client()
        try:
            write_gatt_characteristics = [
                characteristic
                for service in self._gatt.services
                for characteristic in service.characteristics
                if Property.WRITE in characteristic.properties
            ]

            for action in actions:
                for characteristic in write_gatt_characteristics:
                    bytez = characteristic.write_transform(action.action, action.extra)
                    if not bytez:
                        continue

                    # The actions are deliberately a list and thus
                    # must be processed in order and synchronously.

                    await _write_gatt(client, characteristic, bytez)
        except Exception as err:
            self._log_failure("Failed to write data to device", err)
            await self._drop_client(client)
            raise

    async def read(self, uuid: str) -> any:
        """Read one characteristic now and return its transformed value."""

        characteristic = next(
            characteristic
            for service in self._gatt.services
            for characteristic in service.characteristics
            if characteristic.uuid == uuid
        )
        client = await self._make_client()
        try:
            bytez = await client.read_gatt_char(uuid)
        except Exception as err:
            self._log_failure("Failed to read data from device", err)
            await self._drop_client(client)
            raise

        _LOGGER.info("For GATT uuid %s, got bytes %s", uuid, bytez)
        result = characteristic.read_transform(bytez)
        await self._consume_result(result)
        return result.value

    async def force_data_update(self) -> None:
        """Set a timestamp so that home assistant thinks there is new data."""
        await self._consume_result(
            _LocalGattReadResult("setup_timestamp", datetime.now())
        )

    async def force_data_clear(self) -> None:
        """Remove all result data."""
        async with self._results_lock:
            self._results = {}

    async def shutdown(self) -> None:
        """Stop all clients and shutdown bluetooth connections."""
        self._closed = True
        async with self._client_lock:
            client, self._client = self._client, None
            self._setup_complete = False
        if client and client.is_connected:
            try:
                async with asyncio.timeout(DISCONNECT_TIMEOUT.total_seconds()):
                    await client.disconnect()
            except Exception:  # Must not stop the unload.
                _LOGGER.debug(
                    "Ignoring error disconnecting from device %s",
                    self._ble_device.address,
                    exc_info=True,
                )
        await self.force_data_clear()
