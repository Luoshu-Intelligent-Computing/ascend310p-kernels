# ascend310p-kernels

[中文](README.md) · English | [Operator catalog](ops/README.md) · [Patches](patches/vllm-ascend/README.md) · [Model releases](https://github.com/ychy7001/ascend310p-llm)

Standalone Ascend C operators, patch queues and numerical checks for Atlas 300I DUO / 310P3. No models, drivers, SDKs or compiled operators. Community project.

## Start with a model

| Model | Scope | Build and reproduce |
|---|---|---|
| [Qwen3.6](https://github.com/ychy7001/ascend310p-llm/blob/e38477cd03da698fb77b4aad79a8dbc29ab216fd/docs/qwen36/w8a8-wy-delivery.md) | Default two-chip W8 image: do not reapply patches | [GDN](gates/gdn-state-table/) · [WY](gates/wy/) |
| [Qwen3.8 Flash Next](https://github.com/ychy7001/ascend310p-llm/blob/e38477cd03da698fb77b4aad79a8dbc29ab216fd/docs/qwen38/README.md) | Two-chip 16K experiment on separate forks | [Causal mask](gates/chunk-fwd-o/) · [0002–0004](patches/vllm-ascend/README.md) |
| [Qwen4 Preview 1](https://github.com/ychy7001/ascend310p-llm/blob/e38477cd03da698fb77b4aad79a8dbc29ab216fd/docs/qwen4/preview/RUN.md) | W4 TP1 / W8 TP2 · CANN 9.2.1 | [Nine decode pairs](QWEN4.md) · [Script](build/qwen4-decode.sh) |
| [Qwen4 Preview 2](https://github.com/ychy7001/ascend310p-llm/blob/e38477cd03da698fb77b4aad79a8dbc29ab216fd/docs/qwen4/window/README.en.md) | W4 TP1 · CANN 9.3.0.P036 · source only | [Seven long-prefill pairs](build/window/README.md) |

**Experimental Research Preview 2 — Source Release**: 80K+2048 primary; 96K+512 opt-in. Single slot, FP16 KV, K0, APC off. WY comes from the specified base; build INT4 OPP 9.3 and the Torch adapter separately. Never mix libraries. Exit and restore the original image and mounts to roll back.

## Validation and ownership

Check CPU references, device tolerances, repeatability and historical triggers. Model-level quality and performance require separate validation. [Gates](gates/) · [Research only](ops/w4-expand/)

We maintain standalone operators and tests. Apply each patch series only to its pinned base. [#18730](https://github.com/vllm-project/vllm-ascend/pull/18730) closed, not merged → [#21864](https://github.com/vllm-project/vllm-ascend/pull/21864) resubmitted, open; [#17640](https://github.com/vllm-project/vllm-ascend/pull/17640) external, merged; [#28798](https://github.com/vllm-project/vllm-ascend/pull/28798) open (2026-12-27).

[Apache-2.0](LICENSE) · Retain upstream notices. External artifacts have separate terms. [Dependencies](https://github.com/ychy7001/ascend310p-llm/blob/e38477cd03da698fb77b4aad79a8dbc29ab216fd/runtime/qwen4_window/DEPENDENCIES.md)
