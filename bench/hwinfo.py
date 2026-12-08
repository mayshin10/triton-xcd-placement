"""Query the running AMD GPU at run time (no hard-coded XCD/CU counts).

Sources: torch device properties, and the KFD topology in sysfs
(/sys/class/kfd/kfd/topology/nodes/*/properties), which reports num_xcc and SIMD counts.
"""
import glob
import json
import os
import sys

import torch

KFD_NODES = "/sys/class/kfd/kfd/topology/nodes"


def _kfd_gpu_nodes():
    nodes = []
    for path in sorted(glob.glob(f"{KFD_NODES}/*/properties")):
        props = {}
        try:
            with open(path) as f:
                for line in f:
                    k, _, v = line.strip().partition(" ")
                    if v.lstrip("-").isdigit():
                        props[k] = int(v)
        except PermissionError:
            # With a partial-node allocation (e.g. --gpus=mi300a:1), the GPUs not given to the job
            # are hidden by the device cgroup and reading their properties fails with EPERM.
            continue
        if props.get("simd_count", 0) > 0:  # CPU agents report 0 SIMDs
            props["_path"] = os.path.dirname(path)
            nodes.append(props)
    return nodes


def _match_kfd(dev_props, nodes):
    # KFD location_id = PCI bus/device/function packed as (bus << 8) | (dev << 3) | fn.
    # MI300A APUs share bus numbers and differ only in PCI domain, so match the domain too.
    bus = getattr(dev_props, "pci_bus_id", None)
    devno = getattr(dev_props, "pci_device_id", None)
    domain = getattr(dev_props, "pci_domain_id", None)
    if bus is not None and devno is not None:
        for n in nodes:
            loc = n.get("location_id", -1)
            if ((loc >> 8) & 0xFF == bus and (loc >> 3) & 0x1F == devno
                    and (domain is None or n.get("domain", domain) == domain)):
                return n
    return nodes[0] if nodes else None


def device_info(device=0):
    p = torch.cuda.get_device_properties(device)
    info = {
        "name": p.name,
        "gcn_arch": getattr(p, "gcnArchName", ""),
        "torch_cu_count": p.multi_processor_count,
        "total_memory_bytes": p.total_memory,
        "l2_cache_bytes": getattr(p, "L2_cache_size", None),
        "hip_visible_devices": os.environ.get("HIP_VISIBLE_DEVICES"),
    }
    node = _match_kfd(p, _kfd_gpu_nodes())
    if node:
        simd_per_cu = node.get("simd_per_cu", 4) or 4
        info.update({
            "kfd_node": node["_path"],
            "num_xcd": node.get("num_xcc"),
            "cu_count": node["simd_count"] // simd_per_cu,
            "lds_bytes_per_cu": node.get("lds_size_in_kb", 0) * 1024 or None,
            "max_engine_clk_mhz": node.get("max_engine_clk_fcompute"),
            "kfd_location_id": node.get("location_id"),
        })
        if info["num_xcd"]:
            info["cu_per_xcd"] = info["cu_count"] // info["num_xcd"]
    return info


if __name__ == "__main__":
    info = device_info()
    print(json.dumps(info, indent=2))
    if len(sys.argv) > 1:
        with open(sys.argv[1], "w") as f:
            json.dump(info, f, indent=2)
