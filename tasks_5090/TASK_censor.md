# 5090 任务：ForceBelief 线（新物体）

> 本文件放 ForceBelief（CensorBayes + 分配器）在 48 个物体上的任务。老的风险模型线任务在 `tasks_5090/TASK_risk.md`（不改），抓取线在 `tasks_5090/TASK_grasp.md`。
> 编号带 `censor`。结果上传到 `tmp-censor-results/`（`DEST=tmp-censor-results bash risk_mvp/share.sh ...`），日志放 `outputs/risk_mvp/task_logs_censor`。文件开头是**当前任务**，执行这一节即可；后面的"已完成任务"只是记录，不要再执行。

---

## 当前任务：2026-12-11-censor-A1（32 个新物体的 Astra 软硬度评估）

**可以和抓取线的 X4 同时跑**（用户要求）：出图只占几分钟 GPU、显存很小；问 Astra 走网络，不用 GPU。

目的：ForceBelief 的输入里有 Astra 对每个区域的判断（易碎／普通／结实 + 置信度 + 理由）和对整个物体的判断（安全力范围、材质）。老的 16 个物体已经有了（`outputs/risk_mvp/vlm_cues/labels.json`、`outputs/risk_mvp/vlm_soft/labels.json`），这次给 32 个新物体补上，做法和老物体完全一样：

- 物体清单和模型路径读 `docs/dataset_48_readiness.json`（`kind` 为 `new` 的 32 个，`geometry_path` 是 `risk_mvp/assets/expansion_48/visual_v1/NN/visual.glb`，带纹理）。
- 刚体三类（局部易损、薄壁与脆弱结构、坚固物体，24 个）：分 5 个区域，用风险线对没有抓取快照的物体的默认分法（凸包，`partition(k=5, seed=0)`），四个方向的图上标区域编号。
- 柔软可压缩（8 个）：整个物体算 1 个区域，和老面包一样；提问时告诉 Astra"这是软的、可变形的物体"（`hints.json`，和老面包同一句话）。
- 问 Astra：`vlm_query.py` 不改，同样的提示词，每个物体问 3 次（共 96 次调用，4 个并行）。
- 老物体不重问。不训练，不跑仿真抓取，不调用编码 agent 做别的事。

```bash
cd ~/Documents/ChatGPT/Shiqi/tactile-genesis && git pull github main
.venv/bin/python -m pytest -q risk_mvp/tests/test_frontend.py 2>&1 | tail -3
A=outputs/risk_mvp/censor_A1; mkdir -p $A outputs/risk_mvp/task_logs_censor
# 1. 出图（约 5 分钟）
.venv/bin/python risk_mvp/frontend/new_objects_sheets.py --out $A/sheets 2>&1 | tee $A/sheets.log
# 2. 问 Astra（约 30–60 分钟；中断后重跑同一条命令会接着问）
.venv/bin/python risk_mvp/vlm_query.py --images $A/sheets --out $A/vlm --hints $A/sheets/hints.json 2>&1 | tee $A/vlm.log
cp $A/*.log outputs/risk_mvp/task_logs_censor/
DEST=tmp-censor-results bash risk_mvp/share.sh $A/sheets $A/vlm outputs/risk_mvp/task_logs_censor
```

**第 1 步之后先看检查**：`sheets.log` 最后一行 `checks failed` 应为 `none`。每个物体有两项检查：模型尺寸和 `dimensions_mm` 差多少、Genesis 里物体的包围盒和文件里的差多少（朝向装反或原点偏了会在这里看出来），超过 3 mm 记为 `CHECK FAILED`。**有失败就停下，不要问 Astra**，直接上传 `$A/sheets` 和日志。再打开 `$A/sheets/sheet.png` 看一眼：32 个物体都应该正着立在桌上、有纹理，刚体物体上有区域编号。

要上传的内容：`sheets/`（`summary.json`、`hints.json`、每个物体的 `<id>_plain.png`、`sheet.png`），`vlm/`（`labels.json`、`vlm_labels.png`、每个物体的 `<id>_plain.json`），以及日志。

---

## 已完成任务（记录，不要再执行）

（暂无）
