# 自研算子索引 / Project operator catalog

[九对解码库 / Nine decode pairs](../QWEN4.md) · [独立长窗构建 / Separate prefill build](../build/window/README.md)

| Source | Function | Tests |
|---|---|---|
| [decode-vector](decode-vector/) | 解码向量 / decode vectors | [gate](../gates/decode-vector/) |
| [gdn-gate](gdn-gate/) | 门控 / beta and decay | [gate](../gates/gdn-gate/) |
| [gdn-vector](gdn-vector/) | GDN 输入输出 / prepare & finish | [gate](../gates/gdn-vector/) |
| [hc-norm](hc-norm/) | 四流残差 / HC residual + RMS | [gate](../gates/hc-norm/) |
| [moe-merge](moe-merge/) | Top8 加权合并 / indexed merge | [gate](../gates/moe-merge/) |
| [moe-route](moe-route/) | 256 专家稳定分组 / stable grouping | [gate](../gates/moe-route/) |
| [moe-router](moe-router/) | FP32 路由 / router logits | [gate](../gates/moe-router/) |
| [qsa-pages](qsa-pages/) | QSA 物理页查找 / page lookup | [gate](../gates/qsa-pages/) |
| [w8-scale](w8-scale/) | 显式逐 token 尺度 / explicit per-token scale | [gate](../gates/w8-scale/) |
| [w4-expand](w4-expand/) | N16 → INT8 NZ · 仅实验 / research only | [gate](../gates/w4-expand/) |

前九项属于首版构建集合，不代表每个模型调用全部算子。最后一项不进预览镜像。
The first nine are build inputs, not a per-model execution trace. W4 expand is outside the image.

长窗另按 [31 项清单](../build/window/SOURCES.sha256) 组合 9 个复用输入与 22 个独立文件：
[HC](../window/prefill-hc/)、[QSA](../window/qsa-prefill/)、[GDN](../window/gdn-vector/)、[merge](../window/moe-merge/)、[scale](../window/w8-scale/)。
Stage from the manifest; these directories alone are not a complete kit.
WY and the external INT4 OPP are not claimed as project operators.
