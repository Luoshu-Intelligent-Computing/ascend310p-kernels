# docs/upstream

准备回上游的材料：提交模板、最小复现、定位过程、与维护者的往返记录。一件修复一个文件，修复合并后整篇删除。

状态快照（2026-12-27），区分上游合并和本地实验：

| 候选 | 目标 | 状态 |
| --- | --- | --- |
| `pr17640/0001-wy-kernel-fp32.patch` | [#17640](https://github.com/vllm-project/vllm-ascend/pull/17640)（他人 PR 已合并） | 本地独立补丁 G0 162/162 通过，模型级参考待补，未提交 |
| `0001-gdn-17856-state-table.patch` | [#18730](https://github.com/vllm-project/vllm-ascend/pull/18730) → [#21864](https://github.com/vllm-project/vllm-ascend/pull/21864) | 原 PR 关闭未合并；同一 HEAD 重提，仍开放 |
| 310P softmax 路由 | [#28798](https://github.com/vllm-project/vllm-ascend/pull/28798) | 审阅中；eager 路由微基准，非整模加速 |

复现材料放在 `ascend310p-llm` 的 `results/` 与 `docs/`，本目录只放对外文本。
