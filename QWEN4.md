# Qwen4 on 310P3: standalone kernels

This is contributor research, not an upstream support statement. The
[offline preview](https://github.com/ychy7001/ascend310p-llm/tree/c9e1943a34a993b085b260d46b567b8a27d9fe0e/docs/qwen4/preview)
covers the model, input generator, checkpoint revisions, image and limitations.
No weights, CANN SDK, driver or compiled operators are included here.

## Experimental Research Preview 2 — Source Release

Long prefill / 长窗预填充 (CANN 9.3.0.P036). [Pinned build inputs](https://github.com/Luoshu-Intelligent-Computing/ascend310p-kernels/blob/53cb8385f0d956efd8856aa343c4b97911298fb9/build/window/README.md).
Use the matching locally built INT4 OPP 9.3 and the WY component from the pinned base.

[Build and verify the seven pairs](build/window/README.md) in a separate
directory. The primary source profile is single-chip Eco W4 80K+2048, TP1, K0,
one FP16 KV slot. 96K+512 requires explicit selection. These libraries are not an
upgrade in place for the Decode kit. Keep the matching runtime and the
external WY and INT4 dependencies separate. To roll back, end the process
and restore the original profile and library paths together.

七对库服务于单芯 W4 80K+2048 主档，96K+512 须显式启用。按[构建说明](build/window/README.md)
在空目录构建并检查库摘要与 ABI。不要覆盖短窗九对库。切回首版时退出进程，
同时恢复原配置与原库目录。WY、INT4 扩展和 OPP 不在本套件内。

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

### Fixed consumer: whole-model comparison

Separate custom runner, vLLM 0.35.0, Eco W4 TP1, one slot, K0, FP16 KV,
8192 capacity, no prefix caching or chunking, no persistent expanded layers.
Same projection consumer, QSA, merge and reserved workspace. Serial / pipelined /
pipelined / serial in separate containers; per length warm both modes then
on/off/off/on, 32 forced output tokens. Input rate = tokens / mean TTFT
(four trials per cell), not isolated prefill kernel throughput.

| Input | Direct INT4 (new build) | Serial expansion | Pipelined expansion | Direct to expanded | Pipeline alone |
|---:|---:|---:|---:|---:|---:|
| 4096 | 565.32 | 897.01 | 932.64 | +64.97% | +3.97% |
| 7936 | 528.53 | 918.80 | 936.14 | +77.12% | +1.89% |

The full switch changes the projection path, not just unpack speed. Separate
untimed diagnostics: identical first-step logits hashes between builds for each
mode. At 4095 no dispatch and exact equality; at 4096/7936 off vs on relative
L2 was 0.1842/0.1550 despite unchanged argmax and matching timed token sequences.
Both modes scored 3/6 on a separate strict smoke set. **Not quality parity**.
Peak allocated bytes in diagnostics: 24915972096, 24947646464, 25729025024
respectively, both modes with workspace allocated; not whole-device usage.

Run `python3 gates/w4-expand/recompute.py` on the [reduced records](gates/w4-expand/prefill.json).
The script checks the candidate libraries against the device gate, compares
diagnostic hashes and recomputes timings. It does not rerun the private model
driver or independently score the unpublished prompts. No upstream speedup implied.

## Separate long-window prefill kit (CANN 9.3.0.P036)

The [isolated 310P3 W4 build](build/window/README.md) stages seven
host/device pairs for a research K0 runtime. It does not replace this
page's Decode kit, raise public model limits or include the external INT4
extension, OPP, or WY. Build and verify it in a separate output tree.
