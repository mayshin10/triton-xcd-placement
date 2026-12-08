"""Pick a rocm/pytorch Docker tag whose ROCm version is not newer than the host's.

Usage: python3 scripts/pick_image.py <host_rocm_version_file>
Prints the chosen tag. Userspace newer than the host driver is the risky direction,
so we take the newest ROCm <= host (same major.minor preferred), then the newest PyTorch.
"""
import json
import re
import sys
import urllib.request

TAG_RE = re.compile(r"^rocm(\d+)\.(\d+)(?:\.(\d+))?_ubuntu24\.04_py3\.12_pytorch_release_(\d+)\.(\d+)\.(\d+)$")


def list_tags():
    url = "https://hub.docker.com/v2/repositories/rocm/pytorch/tags?page_size=100"
    tags = []
    for _ in range(30):
        with urllib.request.urlopen(url, timeout=30) as r:
            d = json.load(r)
        tags += [t["name"] for t in d["results"]]
        url = d.get("next")
        if not url:
            break
    return tags


def main():
    host = open(sys.argv[1]).read().strip()
    m = re.match(r"(\d+)\.(\d+)(?:\.(\d+))?", host)
    if not m:
        sys.exit(f"cannot parse host ROCm version: {host!r}")
    hv = tuple(int(x or 0) for x in m.groups())
    cands = []
    for t in list_tags():
        tm = TAG_RE.match(t)
        if not tm:
            continue
        g = [int(x or 0) for x in tm.groups()]
        rv, pv = tuple(g[:3]), tuple(g[3:])
        if rv[:2] <= hv[:2]:
            cands.append((rv[:2] == hv[:2], rv, pv, t))
    if not cands:
        sys.exit(f"no rocm/pytorch tag with ROCm <= {host}")
    print(max(cands)[3])


if __name__ == "__main__":
    main()
