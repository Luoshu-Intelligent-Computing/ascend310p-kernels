# Qwen4 on 310P3: standalone kernels

This is contributor research, not an upstream support statement. The
[offline preview](https://github.com/ychy7001/ascend310p-llm/tree/research/qwen4-preview-20261227/docs/qwen4/preview)
covers the model, input generator, checkpoint revisions, image and limitations.
No weights, CANN SDK, driver or compiled operators are included here.

## Decode kit (CANN 9.2.1)

The [build script](build/qwen4-decode.sh) builds nine pairs of launcher and
device libraries. Host checks use Python and a C++ compiler, not an NPU.
From the repository root:

```bash
set -e
for op in moe-merge hc-norm gdn-vector decode-vector gdn-gate qsa-pages moe-route moe-router w8-scale; do
    python3 -B "gates/$op/check_cpu.py"
done
```

For 310P3, source the CANN environment first. Choose a fresh, empty output
directory outside this tree. Keep the libraries in their original layout.

```bash
kit=$(mktemp -d)
bash build/qwen4-decode.sh "$kit"
sha256sum -c --quiet "$kit/SOURCES.sha256"
(cd "$kit" && sha256sum -c --quiet LIBRARIES.sha256)
```

See each [operator](ops/) for its shape, dtype and buffer contract and the
corresponding [gates](gates/) for device checks. Host checks alone do not
validate numeric behavior. The image uses a subset per profile. The kit is
not a full image build: the WY implementation and INT4 extension are separate
dependencies. Do not override the pinned image libraries for a baseline run.

## Independent prefill experiment (CANN 9.3.0.P036)

[Signed W4 N16 expansion](ops/w4-expand/) is **not** in the kit or the published
image. [Six device cases](gates/w4-expand/310p3-20261227.json) checked unpacking,
not quantization accuracy or model speed. This operation expands signed codes
into INT8 NZ scratch for selected grouped projections. It does not apply scales
or offsets. A consumer must check metadata, preserve a fallback and manage
the workspace lifetime. No vLLM-Ascend integration is claimed.
