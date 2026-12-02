"""Package for Home Assistant Taco Integration."""

from __future__ import annotations

import asyncio
import logging

from homeassistant.const import Platform
from homeassistant.core import HomeAssistant
from homeassistant.components import bluetooth
from homeassistant.exceptions import ConfigEntryNotReady
from homeassistant.helpers.update_coordinator import DataUpdateCoordinator

from bleak_retry_connector import close_stale_connections_by_address

from .src.taco_init import setup_write_loop, send_initial_write_requests
from .src.ble_data_update_coordinator import BleDataUpdateCoordinator
from .src.taco_config_entry import TacoConfigEntry, TacoRuntimeData
from .src.ble_config_flow import BLE_CONF_DEVICE_ADDRESS


from .const import DOMAIN, taco_gatt
from .config_flow import CONF_TACO_DEVICE_PASSWORD


_LOGGER = logging.getLogger(__name__)


PLATFORMS: list[Platform] = [Platform.BINARY_SENSOR, Platform.SWITCH]

# TODO add RSSI as a sensor


async def async_setup_entry(hass: HomeAssistant, entry: TacoConfigEntry) -> bool:
    """Set up device from a config entry."""
    _LOGGER.info("Setting up a Taco!: %s", entry)

    hass.data.setdefault(DOMAIN, {})

    address = entry.data.get(BLE_CONF_DEVICE_ADDRESS)
    assert address
    await close_stale_connections_by_address(address)

    # Start bluetooth setup.
    ble_device = bluetooth.async_ble_device_from_address(
        hass, address.upper(), connectable=True
    )
    if not ble_device:
        raise ConfigEntryNotReady(
            translation_domain=DOMAIN,
            translation_key="device_not_found_error",
            translation_placeholders={"address": address},
        )

    # Start our data coordinators, responsible for reading/writing bluetooth data.
    #
    # Store these and other important info in runtime_data so
    # sensors and other entities can access it.
    ble_coordinator = BleDataUpdateCoordinator(hass, ble_device, taco_gatt)
    update_coordinator = DataUpdateCoordinator(
        hass,
        _LOGGER,
        # With the address, so the two controllers can be told apart in the log.
        name=f"{DOMAIN} {address}",
        config_entry=entry,
        # No setup_method, poll sets the connection up itself whenever needed,
        # and reports a broken link the way the coordinator expects.
        update_method=ble_coordinator.poll,
        update_interval=ble_coordinator.update_interval,
        always_update=False,
    )
    entry.runtime_data = TacoRuntimeData(
        address=address,
        password=entry.data.get(CONF_TACO_DEVICE_PASSWORD),
        update_coordinator=update_coordinator,
        ble_coordinator=ble_coordinator,
    )

    try:
        # Very important Taco setup.
        await send_initial_write_requests(entry.runtime_data)
        entry.runtime_data.remove_listeners = await setup_write_loop(
            hass, entry.runtime_data
        )

        # Need to get data now because some of the entry setup will use it.
        await update_coordinator.async_config_entry_first_refresh()

        # Subscribe entries.
        await hass.config_entries.async_forward_entry_setups(entry, PLATFORMS)
    except (Exception, asyncio.CancelledError):
        # Home Assistant does not call async_unload_entry for a setup that
        # failed, and each retry starts over with new coordinators. So stop
        # the write loop and close the connection here, or they stay behind,
        # the connection holding on to one of the proxy's few slots.
        entry.runtime_data.remove_listeners()
        await update_coordinator.async_shutdown()
        await ble_coordinator.shutdown()
        raise

    # Trigger a force read for all the entrys that just subscribed.
    await ble_coordinator.force_data_update()

    return True


async def async_unload_entry(hass: HomeAssistant, entry: TacoConfigEntry) -> bool:
    """Unload a config entry."""
    if not await hass.config_entries.async_unload_platforms(entry, PLATFORMS):
        # Home Assistant marks the entry as failed to unload, and its
        # entities may still be there. Leave everything running for them.
        return False

    entry.runtime_data.remove_listeners()
    await entry.runtime_data.update_coordinator.async_shutdown()
    await entry.runtime_data.ble_coordinator.shutdown()

    return True
