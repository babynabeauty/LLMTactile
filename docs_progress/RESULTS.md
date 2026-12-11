# LLMTactile 仿真结果（冻结版，2026-12-11）

这里记录当前用来证明方法有效的仿真结果，以及每个数字来自哪次任务、哪份数据、哪个文件。之后的系统实验和真机测试另起记录，不改这里的数字。

## 1. 结论

1. **PoseCoder 的抓法比固定模板好。** 都用固定力时，成功率 10% → 24%。
2. **按物体定力有用。** 固定力 24% → HandPrior 68% → ForceBelief 76%，压坏率 36% → 3%。
3. **贝叶斯更新有用。** HandPrior 从第 1 次的 68% 升到第 6 次的 75%，总成功 76%。
4. **风险模型第 1 次就更准。** ForceBelief 第 1 次就有 76%，等于 HandPrior 更新 6 次后的水平。
5. **软面包也成立。** 6 个 SoftVTBench 面包上，固定力 6%，HandPrior + 更新 79%，ForceBelief + 更新 82%，一次都没压坏；ForceBelief 第 1 次成功 46%，HandPrior 29%。

## 2. 刚体：11 个物体 × 8 个实例 × 连抓 6 次

成功的定义：提起 5 cm、保持 2 秒、不掉、不坏。

| 做法 | 成功 | 压坏 | 掉落 | 第 1 次 → 第 6 次 | 来源 |
|---|---|---|---|---|---|
| 固定模板 + 固定力 | 10% | 40% | 32%（另有 18% 抓不到） | 10% → 9% | 任务 V，`frontend_V`，提交 4831faf |
| PoseCoder + 固定力（2 / 1 / 1 N） | 24% | 36% | 40% | 24% → 25% | 任务 P，`frontend_P`，提交 97b40d7 |
| HandPrior，不更新 | 68% | 3% | 29% | 69% → 68% | 任务 P |
| HandPrior + 更新 | 76% | 4% | 21% | 68% → 75% | 任务 P |
| ForceBelief，不更新 | 76% | 3% | 20% | 76% → 77% | 任务 U，`frontend_U`，提交 d398d2b |
| ForceBelief + 更新 | 76% | 4% | 21% | 76% → 76% | 任务 U |

## 3. 软面包：6 个面包 × 4 个实例 × 连抓 6 次

判坏标准是 SoftVTBench 的整体形变 d > τ。压痕只记录，不算坏。

| 做法 | 成功 | 压坏 | 掉落 | 第 1 次 → 第 6 次 | 来源 |
|---|---|---|---|---|---|
| PoseCoder + 固定力（拇指 2 N） | 6% | 0% | 94% | 4% → 4% | 任务 W4，`soft_W4`，提交 953111e |
| HandPrior + 更新 | 79% | 0% | 21% | 29% → 96% | 任务 W4 |
| ForceBelief + 更新 | 82% | 0% | 18% | 46% → 83% | 任务 W4 |

- 固定力 1–4 N 下哪些面包能拿住，见任务 W3（`soft_W3`，提交 7dd73d3）：24 次里拿住 14 次。
- d 的最大值是 1.53%，τ 是 7.1–10.7%。

## 4. 用到的程序和模型

- **PoseCoder**：`risk_mvp/frontend/policies/agent_G.py`，由编码 agent 在任务 G 里写出，之后没改过。
- **ForceBelief**：
  - CensorBayes 是 `risk_mvp/censor_bayes.py`；
  - 模型文件是 5090 上的 `outputs/risk_mvp/frontend_Q/censorbayes.pt`，SHA256 `6018be5f1b929a4f3b5adeec9d26261d633bbfdcf2e2062af656a44f67d9bf16`；
  - 分力器是 `risk_mvp/allocator.py`。
- **HandPrior**：`risk_mvp/bayes_prior.py` 里的手写先验，加上同一套贝叶斯更新和分力器。
- **连抓脚本**：刚体用 `risk_mvp/frontend/e2e.py`，软面包用 `risk_mvp/frontend/soft_e2e.py`（`--flow rigid`）。
- **原始数据**：GitHub `tmp-grasp-results` 分支里对应的目录。

## 5. 作废的结果（不用）

- **任务 Q、R、S 里 CensorBayes 的结果**：当时接线有错，风险曲线没有先转成凸曲线（见任务 T）。
- **任务 W1**：软面包的手位置被额外偏移了。
- **W1b / W2**：软面包用的是旧的抓取流程，已被 W3 / W4 取代。

## 6. 已知局限（写论文时要说明）

- 只跑了一个种子。刚体上每个物体 8 个实例，ForceBelief 和 HandPrior 的差别主要来自 2–3 个物体（泡沫砖、柠檬、草莓）。
- 刚体的损坏阈值是仿真里设定的；分力器用的是真实质量，真机上要靠称重得到。
- 茶杯、汤罐在 PoseCoder 的抓法下全部掉落，原因在抓的位置。纸杯 PoseCoder 没有抓法，没参与测试。
- 软面包上 HandPrior 用的是总体先验，Astra 没看过这 6 个面包。面包从来没被压坏，所以更新实际上只是不断加力。
