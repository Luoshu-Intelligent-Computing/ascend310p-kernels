# 310P3 Eco W4 long-window prefill libraries

**Experimental Research Preview 2 — Source Release**. Single-slot TP1 K0, FP16 KV. This recipe builds **seven** host/device
pairs for 81,920+2,048 (primary) and 98,304+512 (explicit experiment). It is
not the short Decode kit. There is no change to the default runtime or its
4096 limit. Do not install this kit on top of another kit or expose both
sets of same-named shared libraries to a process.

## Offline build from the repository root

Use an x86-64 Podman host, Python 3, binutils, C++ compiler and an existing
verified local copy of
`quay.io/ascend/vllm-ascend@sha256:a72d7f5561f975f09442529a83d5f4ebcd843c14d0ef7bef6260a1f9f72eb97c`.
The registry manifest above and the config ID below are different identifiers.
Use CANN 9.3.0.P036 in this image. Repackaging an image can change its
manifest digest. Check its original source and config ID separately.

```bash
set -euo pipefail
image=c1b5e010d3cb04d31e2de254766b1345cbaa476096d123b26620cee13dd53add
test "$(podman image inspect "$image" --format '{{.Id}}')" = "$image"
out=$(mktemp -d)
echo "$out"
python3 -B build/window/check_qsa.py
export KERNELS="$PWD" KIT="$out/build"
python3 -B build/window/kit.py stage "$out/src"
mkdir "$out/build"
podman run --network none --pull=never --cpus 3 --memory 12g --timeout 900 --rm \
  -v "$out/src:/src:ro" -v "$out/build:/build" --entrypoint bash \
  "$image" /src/compile.sh >"$out/build.log" 2>&1
python3 -B build/window/kit.py verify "$out/build" >"$out/abi.json"
```

No NPU device or host SDK mount. Build into an empty output directory.
The staging tool creates a new source tree from the 31 regular files in
[SOURCES.sha256](SOURCES.sha256), reusing nine unchanged inputs under
`ops/` and selecting 22 separate files under `window/` where a different
revision or additional source is needed. The latter is **not** a standalone
source tree. Do not overlay it on `ops/`. Staging removes just the first
path component and rejects duplicate destinations. The source snapshot and
compiler paths matter for byte identity. A different compiler or library
digest requires a new review, not a relaxed check.

## Runtime mapping

Mount each `$out/build/<directory>/lib` read-only. Retain each device
library next to the matching host library. The expected SHA-256 hashes
are in [LIBRARIES.sha256](LIBRARIES.sha256).

| Directory | Host targets | Specialization |
|---|---|---|
| moe-merge | moe_merge | Top8, includes moe_merge_prefill_2048_v1 |
| prefill-hc | prefill_hc | HC_ROW_PIPELINE=ON, norm + mix |
| qsa-prefill | qsa_prefill | QSA_STRIPE_PIPELINE=ON, QK + PV |
| gdn-vector | gdn_prefill | 128-wide prefill, not WY |
| w4-expand | w4_expand | N16 to NZ temporary |
| w8-scale | prefill_scale, swiglu_scale | activation / SwiGLU, both in this directory |

QSA host launch guards require rows in 32..4096 in multiples of 32,
520..24576 groups, first >= 2048, first + rows <= 4 × groups. The caller is
responsible for ID bounds, valid masks, 32-byte alignment and disjoint
buffers. The CPU ABI test mocks the device launcher. The last valid
96K group index is 24575. Changing a host bound does not expand device
memory or grant general long-context support.

**Experimentally verified, 2026-12-27**: independent offline CPU build,
14/14 files matched the archived W4 long-window run by digest. The staged
tree was checked byte-for-byte against the build inputs. 112 CPU launcher
cases passed; the static check verifies the pinned files, required host
entries, adjacent DT_NEEDED and $ORIGIN path plus referenced device exports.
Static verification does not load the libraries or assert model correctness.
The direct INT4 extension, OPP, WY, weights, and text runtime are independent
prerequisites. This is a source release only. See [compatibility and rollback](../../QWEN4.md).
