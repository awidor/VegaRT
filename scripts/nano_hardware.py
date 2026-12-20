#!/usr/bin/env python3
"""Read the two HIP device reports and join PCI locations to Linux KFD nodes."""
import argparse
import json
from pathlib import Path
import subprocess


def topology(root):
    nodes = {}
    for path in root.glob("*/properties"):
        fields = {}
        for line in path.read_text().splitlines():
            parts = line.split()
            if len(parts) == 2:
                try:
                    fields[parts[0]] = int(parts[1])
                except ValueError:
                    pass
        if not fields.get("simd_count") or "location_id" not in fields:
            continue
        loc = fields["location_id"]
        pci = f"{fields.get('domain', 0):04x}:{(loc >> 8) & 255:02x}:{(loc >> 3) & 31:02x}.{loc & 7}"
        nodes[pci] = {k: fields.get(k) for k in ("gfx_target_version", "num_sdma_engines",
                                               "num_sdma_xgmi_engines", "hive_id")}
    return nodes


def probe(binary, mask=False):
    nodes = topology(Path("/sys/class/kfd/kfd/topology/nodes"))
    command = [str(binary)] + (["--mask"] if mask else [])
    cards = []
    for line in subprocess.check_output(command, text=True).splitlines():
        device = json.loads(line)
        device["kfd"] = nodes.get(device["pci"].lower())
        device["peer_to"] = 1 - device["gpu"]
        for key in ("peer", "concurrent", "cooperative", "map_host", "mask48", "cus"):
            if device[key] < 0:
                device[key] = None
        cards.append(device)
    if sorted(card["gpu"] for card in cards) != [0, 1]:
        raise RuntimeError("incomplete HIP inventory")
    return cards


def check_power(cards, watts, root=Path("/sys/bus/pci/devices")):
    """Require the configured board limit. This never changes it."""
    for card in cards:
        path, = (root / card["pci"].lower()).glob("hwmon/hwmon*/power1_cap")
        cap = int(path.read_text())
        if cap != round(watts * 1_000_000):
            raise AssertionError(f"expected {watts} W on GPU {card['gpu']}, got {cap / 1e6:g} W")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", default="kernels/build/bench_nemo_hardware")
    parser.add_argument("--mask", action="store_true", help="create, verify and destroy a 48 CU stream")
    args = parser.parse_args()
    print(json.dumps(probe(args.binary, args.mask), indent=2))
