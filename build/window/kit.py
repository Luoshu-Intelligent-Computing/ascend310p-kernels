#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Stage pinned 310P3 long-window sources or inspect an offline build; never dlopen it."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
# Host, adjacent device library, required entry points.
BINDINGS = {
    "moe-merge": [("moe_merge", "merge", ["moe_merge_prefill_2048_v1"])],
    "prefill-hc": [("prefill_hc", "hcrow", ["prefill_hc_norm_v1", "prefill_hc_mix_v1"])],
    "qsa-prefill": [("qsa_prefill", "qsa_prefill", ["qsa_prefill_qk_256_v1", "qsa_prefill_pv_256_v1"])],
    "gdn-vector": [("gdn_prefill", "gdn_prefill", ["gdn_prefill_128_v1"])],
    "w4-expand": [("w4_expand", "expand", ["w4_expand_n16_v1"])],
    "w8-scale": [("prefill_scale", "prefill_scale", ["prefill_scale_v1"]),
                 ("swiglu_scale", "swiglu_scale", ["swiglu_scale_v1"])],
}


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def pinned(path, expected):
    require(path.resolve() == path.absolute() and path.is_file(), f"not a regular input: {path}")
    data = path.read_bytes()
    require(sha256(data).hexdigest() == expected, f"digest mismatch: {path}")
    return data


def manifest(name, expected):
    return pinned(HERE / name, expected).decode("ascii").splitlines()


def stage(dest):
    root = dest.resolve()
    require(root != ROOT and ROOT not in root.parents, "choose a new path outside the checkout")
    sources = manifest("SOURCES.sha256", "f6d565f1a7c9bda5b3ba50bdb1d046d52630e7176ee5b44d1d8ceab693fedb98")
    dest.mkdir()
    lines = []
    for item in sources:
        digest, src = item.split("  ")
        # Drop only the ops/ or window/ component. Duplicate overlays are an error.
        name = src.split("/", 1)[1]
        target = dest / name
        target.parent.mkdir(exist_ok=True)
        with target.open("xb") as f:
            f.write(pinned(ROOT / src, digest))
        lines.append(f"{digest}  {name}\n")
    (dest / "SOURCES.sha256").write_text("".join(lines))
    (dest / "compile.sh").write_bytes(pinned(
        HERE / "compile.sh", "f656562d8ad620d6eaa39865a66419a91449482b8bfb5683cbf9d53e02879d2c"))
    (dest / "LIBRARIES.sha256").write_bytes(pinned(
        HERE / "LIBRARIES.sha256", "3bcb2e2bb8d5e84ebbee6171b00af0ab75a0f3f4974d4e4e85613fc19b286e7b"))


def symbols(lib, mode):
    data = subprocess.check_output(["nm", "-D", mode, lib], text=True)
    return {line.split()[-1] for line in data.splitlines() if line.strip()}


def verify(dest):
    root = dest.resolve(strict=True)
    pins = manifest("LIBRARIES.sha256", "3bcb2e2bb8d5e84ebbee6171b00af0ab75a0f3f4974d4e4e85613fc19b286e7b")
    hashes = {}
    for item in pins:
        digest, name = item.split("  ")
        pinned(root / name, digest)
        hashes[name] = digest
    actual = {str(p.relative_to(root)) for p in root.glob("*/lib/*.so*")}
    require(actual == set(hashes), "unexpected or missing shared objects")
    result = {}
    for op, pairs in BINDINGS.items():
        for host, device, entries in pairs:
            lib = root / op / "lib" / f"lib{host}.so"
            sibling = lib.with_name(f"lib{device}_device.so")
            dynamic = subprocess.check_output(["readelf", "-d", lib], text=True,
                                              env=dict(os.environ, LC_ALL="C"))
            require(f"Shared library: [{sibling.name}]" in dynamic, f"missing dependency: {host}")
            require(any(key + " [$ORIGIN]" in dynamic for key in ("runpath:", "rpath:")),
                    f"missing origin: {host}")
            require(set(entries) <= symbols(lib, "--defined-only"), f"missing binding: {host}")
            calls = {s for s in symbols(lib, "--undefined-only") if s.startswith("aclrtlaunch_")}
            require(calls and calls <= symbols(sibling, "--defined-only"), f"bad launcher: {host}")
            result[host] = dict(entries=entries, device=sibling.name, calls=sorted(calls))
    return dict(libraries=hashes, bindings=result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("stage", "verify"))
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    if args.action == "stage":
        stage(args.directory)
    else:
        print(json.dumps(verify(args.directory), indent=2, sort_keys=True))
