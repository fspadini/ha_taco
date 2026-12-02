"""Shared setup for the tests."""

import sys
import types
from pathlib import Path

import homeassistant.components as _components

REPOSITORY = Path(__file__).resolve().parent.parent

# The real homeassistant.components.bluetooth pulls in the adapter and dbus
# stack. The integration only uses it to look devices up, so stub it out.
BLE_DEVICE = types.SimpleNamespace(address="AA:BB:CC:DD:EE:FF", name="taco", details={})

_bluetooth = types.ModuleType("homeassistant.components.bluetooth")
_bluetooth.async_ble_device_from_address = (
    lambda hass, address, connectable=True: BLE_DEVICE
)
_bluetooth.async_discovered_service_info = lambda hass, connectable=True: []
_bluetooth.BluetoothServiceInfoBleak = object
sys.modules["homeassistant.components.bluetooth"] = _bluetooth
_components.bluetooth = _bluetooth

# So that the src package can be imported on its own, without the
# integration's __init__.py (which test_init.py loads separately).
sys.path.insert(0, str(REPOSITORY))
