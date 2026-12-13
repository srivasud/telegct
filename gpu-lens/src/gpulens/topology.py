"""Where is this GPU physically? cluster / rack / tray / slot.

Resolution order (first non-empty wins, per field):

1. Environment: GPULENS_CLUSTER, GPULENS_RACK, GPULENS_TRAY (handy for
   Kubernetes: populate from node labels via the downward API).
2. Inventory file (GPULENS_INVENTORY, TOML) keyed by hostname - the source of
   truth for Helios and Instinct racks until the platform reports location.
3. What the GPU platform itself reports (NVML platform info today).
4. "unknown".

Example inventory (see examples/inventory.toml)::

    [defaults]
    cluster = "helios-lab"

    [hosts."helios-r01-t03"]
    rack = "R01"
    tray = "T03"
    slots = ["OAM0", "OAM1", "OAM2", "OAM3"]   # by GPU index
"""

from __future__ import annotations

import logging
import os
import socket
from functools import lru_cache
from typing import Any

try:
    import tomllib  # py311+
except ImportError:  # Python 3.10: optional, only needed for an inventory file (D-011)
    try:
        import tomli as tomllib  # type: ignore[no-redef]
    except ImportError:
        tomllib = None  # type: ignore[assignment]

from gpulens.model import DeviceInfo, Location

log = logging.getLogger("gpulens")


@lru_cache(maxsize=4)
def load_inventory(path: str | None) -> dict[str, Any]:
    if not path or not os.path.exists(path):
        return {}
    if tomllib is None:
        log.warning(
            "gpulens: ignoring inventory %s: reading TOML on Python 3.10 needs the "
            "'tomli' package; using env/platform placement instead",
            path,
        )
        return {}
    with open(path, "rb") as f:
        return tomllib.load(f)


class LocationResolver:
    def __init__(
        self, inventory_path: str | None = None, hostname: str | None = None
    ) -> None:
        self.inventory = load_inventory(
            inventory_path or os.environ.get("GPULENS_INVENTORY")
        )
        self.host = hostname or os.environ.get("GPULENS_HOST") or socket.gethostname()

    def _host_entry(self) -> dict[str, Any]:
        hosts = self.inventory.get("hosts", {})
        return hosts.get(self.host) or hosts.get(self.host.split(".")[0]) or {}

    def resolve(self, device: DeviceInfo | None = None) -> Location:
        env = os.environ
        defaults = self.inventory.get("defaults", {})
        entry = self._host_entry()
        plat = device.platform if device else {}

        def pick(field: str, env_key: str, plat_key: str | None, fallback: str) -> str:
            return (
                env.get(env_key)
                or entry.get(field)
                or defaults.get(field)
                or (plat.get(plat_key) if plat_key else None)
                or fallback
            )

        slot = ""
        if device is not None:
            slots = entry.get("slots") or []
            if device.index < len(slots):
                slot = str(slots[device.index])
            else:
                slot = plat.get("slot") or f"gpu{device.index}"

        pod = ""
        if env.get("POD_NAME"):
            pod = f"{env.get('POD_NAMESPACE', 'default')}/{env['POD_NAME']}"

        return Location(
            cluster=pick("cluster", "GPULENS_CLUSTER", None, "default"),
            rack=pick("rack", "GPULENS_RACK", "chassis", "unknown"),
            tray=pick("tray", "GPULENS_TRAY", "tray", "unknown"),
            slot=slot,
            host=self.host,
            node=env.get("NODE_NAME", ""),
            pod=pod,
        )
