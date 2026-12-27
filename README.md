# ascend310p-kernels

中文 · [English](README.en.md) | [自研算子目录](ops/README.md) · [补丁](patches/vllm-ascend/README.md) · [模型交付](https://github.com/ychy7001/ascend310p-llm)

Atlas 300I DUO / 310P3 的独立 Ascend C 算子、上游补丁和数值验证。此仓库不分发模型、驱动、SDK 或预编译算子。非官方项目。

## 按模型选入口

| Model | 范围 | 构建与复现 |
|---|---|---|
| [Qwen3.6](https://github.com/ychy7001/ascend310p-llm/blob/e38477cd03da698fb77b4aad79a8dbc29ab216fd/docs/qwen36/w8a8-wy-delivery.md) | 双芯 W8 默认镜像不需重打补丁 | [GDN](gates/gdn-state-table/) · [WY](gates/wy/) |
| [Qwen3.8 Flash Next](https://github.com/ychy7001/ascend310p-llm/blob/e38477cd03da698fb77b4aad79a8dbc29ab216fd/docs/qwen38/README.md) | 双芯实验，16K；独立 fork 基线 | [Causal mask](gates/chunk-fwd-o/) · [0002–0004](patches/vllm-ascend/README.md) |
| [Qwen4 Preview 1](https://github.com/ychy7001/ascend310p-llm/blob/e38477cd03da698fb77b4aad79a8dbc29ab216fd/docs/qwen4/preview/RUN.md) | W4 TP1 / W8 TP2 · CANN 9.2.1 | [九对解码库](QWEN4.md) · [Script](build/qwen4-decode.sh) |
| [Qwen4 Preview 2](https://github.com/ychy7001/ascend310p-llm/blob/e38477cd03da698fb77b4aad79a8dbc29ab216fd/docs/qwen4/window/README.md) | W4 TP1 · CANN 9.3.0.P036 · 仅源码 | [七对长窗预填充库](build/window/README.md) |

**Experimental Research Preview 2 — Source Release**: 80K+2048 主档，96K+512 须显式选择。单槽、FP16 KV、K0、APC 关闭；WY 随指定基础镜像，INT4 OPP 9.3 和 Torch 适配器另建。不要混装两套同名库，回滚须结束进程并恢复原镜像和挂载。

## 验证与归属

先查算子 CPU 参考，再做设备容差、重复性和历史触发输入回归。模型精度及性能由模型仓单独验收。 [Gates](gates/) · [研究对照](ops/w4-expand/)

本项目维护独立算子和测试。补丁只适用于各自锁定基线，不能串用。 [#18730](https://github.com/vllm-project/vllm-ascend/pull/18730) 已关闭未合并 → [#21864](https://github.com/vllm-project/vllm-ascend/pull/21864) 重提，审阅中; [#17640](https://github.com/vllm-project/vllm-ascend/pull/17640) 他人贡献，已合并; [#28798](https://github.com/vllm-project/vllm-ascend/pull/28798) 审阅中 (2026-12-27).

[Apache-2.0](LICENSE) · 保留第三方文件头；源码许可不覆盖外部制品。 [Dependencies](https://github.com/ychy7001/ascend310p-llm/blob/e38477cd03da698fb77b4aad79a8dbc29ab216fd/runtime/qwen4_window/DEPENDENCIES.md)
