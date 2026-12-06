# 5090 任务：抓取选择线

> 本文件只放抓取选择（`risk_mvp/grasp/`，Astra 选择抓法）这条线的任务。风险模型线（CensorBayes / CensorFormer）的任务在 `tasks_5090/TASK_risk.md`，两者互不覆盖。
> 编号带 `grasp`，和风险模型线的编号区分。从任务 D 起，结果上传到 `tmp-grasp-results/`（风险模型线仍用 `tmp_results/`）。文件开头是**当前任务**，执行这一节即可；后面的"已完成任务"只是记录，不要再执行。

---

## 当前任务：2026-12-05-grasp-D

- 发布者：云端 Claude 会话（抓取选择这条线）
- 执行者：5090 上的 agent（或你本人）
- 可以和风险模型线的任务 2026-12-06-E 同时跑（用户确认 GPU 基本空闲；两边的结果目录已分开）。`git pull` 之前先看一眼要拉下来的改动：`git fetch github && git diff --stat HEAD github/main`，如果改动涉及 `risk_mvp/` 下风险模型线的文件（`train_risk.py`、`censor_bayes.py` 等），等风险任务跑完再 pull，以免中途换掉它的代码。耗时记录里注明是并行跑的。
- 这条线**单独验证"让编码 agent 改写抓取前端"**（参考 PyRUA-Dex），不涉及 CensorFormer / CensorBayes 和分力器，它们在另一条线上验证。新代码在 `risk_mvp/frontend/`，不导入风险模型的代码。

### 规则

1. 先 `git pull`，然后严格按顺序执行下面的步骤。
2. 每一步的输出都用 `tee` 写进日志，日志目录是 **`outputs/risk_mvp/task_logs_grasp`**。某一步失败时，**不要修改代码**：记下失败的步骤，继续执行其他步骤，最后照常上传。
3. 不要删除 `outputs/risk_mvp` 下已有的数据目录。**这次不调用任何大模型**（不用 codex，不耗额度）。
4. 最后只运行一次"上传"那一步的命令。**这条线的结果上传到 `tmp-grasp-results/`**（`DEST=tmp-grasp-results`），不再用 `tmp_results/`，和风险模型线互不覆盖。
5. 上传成功后告诉用户"任务 2026-12-05-grasp-D 已完成"。

### 目的（约 30–40 分钟，只用仿真）

在让 agent 改前端（下一个任务 E）之前，先把评价工具跑通，并测出两个基线：

- **评价工具**：每个物体 24 个随机摆放（随机角度、1 cm 内的位移、摩擦 0.6–1.0、质量 ±20%）。策略只能看到带噪声的测量，每个摆放最多尝试 3 次。结果分三个阶段打分：够到物体 → 施力的手指都碰到 → 提起后拿住。
- **训练物体**：草莓、玻璃杯、茶杯、纸杯（抓取选择扫描里模板表现较差、还有提升空间的 4 个）。**留出物体**：灯泡、横放的小鸡蛋。
- **两个基线**：固定模板（`template`），以及训练集上最常成功的抓法（`frequent`：三指、不转向、滚转 −20°）。
- **测时间**：一次完整评价要多久，决定下一个任务里 agent 每小时能改几轮。

另外：`risk_mvp/grasp/episode.py` 加了几个可选参数（每个摆放各自的位置、角度、靠近方向、力，以及重置后的回调），默认值下行为不变。第 1 步用回归测试确认这一点。

### 步骤

```bash
cd ~/Documents/ChatGPT/Shiqi/tactile-genesis
git pull --no-rebase --no-edit github main
mkdir -p outputs/risk_mvp/task_logs_grasp && rm -f outputs/risk_mvp/task_logs_grasp/*
.venv/bin/python -m pytest -q risk_mvp/tests/test_grasp.py risk_mvp/tests/test_frontend.py 2>&1 | tee outputs/risk_mvp/task_logs_grasp/0_tests.log
```

#### 1. 回归测试（约 2 分钟）：模板位姿上，改过的抓取过程和原来的结果一致

旧代码的结果复用任务 A 的 `grasp_regress/old`。

```bash
.venv/bin/python risk_mvp/grasp/sweep.py --objects 056_tennis_ball 061_foam_brick --sets tripod --yaws 0 --tilts 0 --heights M --jitter old --placements 0 --out outputs/risk_mvp/grasp_regress/new_D 2>&1 | tee outputs/risk_mvp/task_logs_grasp/1a_regress_new.log
.venv/bin/python risk_mvp/grasp/regress.py --old outputs/risk_mvp/grasp_regress/old --new outputs/risk_mvp/grasp_regress/new_D 2>&1 | tee outputs/risk_mvp/task_logs_grasp/1b_regress.log
```

#### 2. 快速检查（约 2–3 分钟）：一个物体、8 个摆放

```bash
.venv/bin/python risk_mvp/frontend/eval_stages.py run --policy risk_mvp/frontend/policies/template.py --split train --objects teacup --layouts 8 --out outputs/risk_mvp/frontend_D/smoke 2>&1 | tee outputs/risk_mvp/task_logs_grasp/2_smoke.log
```

#### 3. 两个基线（约 20–30 分钟）：训练物体和留出物体各跑一次

```bash
P=outputs/risk_mvp/frontend_D
for pol in template frequent; do
  .venv/bin/python risk_mvp/frontend/eval_stages.py run --policy risk_mvp/frontend/policies/$pol.py --split train --out $P/${pol}_train 2>&1 | tee outputs/risk_mvp/task_logs_grasp/3_${pol}_train.log
  FRONTEND_HOLDOUT=1 .venv/bin/python risk_mvp/frontend/eval_stages.py run --policy risk_mvp/frontend/policies/$pol.py --split holdout --out $P/${pol}_holdout 2>&1 | tee outputs/risk_mvp/task_logs_grasp/3_${pol}_holdout.log
done
```

#### 4. 对比图（几秒）

```bash
P=outputs/risk_mvp/frontend_D
.venv/bin/python risk_mvp/frontend/eval_stages.py compare template=$P/template_train frequent=$P/frequent_train template=$P/template_holdout frequent=$P/frequent_holdout --out $P/compare 2>&1 | tee outputs/risk_mvp/task_logs_grasp/4_compare.log
```

### 上传（最后只运行这一次）

```bash
P=outputs/risk_mvp
DEST=tmp-grasp-results bash risk_mvp/share.sh $P/task_logs_grasp $P/grasp_regress/new_D $P/frontend_D
```

### 记录了什么

- `frontend_D/<策略>_<train|holdout>/results.json`：每个摆放的参数、每次尝试的计划和结果、各阶段通过率、每个物体的耗时；`summary.txt` 是摘要；
- `frontend_D/compare/compare.png` 和 `compare.md`：两个基线在三个阶段上的对比；
- `task_logs_grasp/1b_regress.log`：回归测试结果。

### 我会看什么

1. **回归测试**：`1b_regress.log` 要显示 `REGRESSION PASSED`。没通过，说明 `episode.py` 的改动影响了原来的行为，要先修。
2. **耗时**：一次完整的训练评价要几分钟。超过 10 分钟，就要减少摆放数或物体数，否则 agent 一小时只能改几轮。
3. **提升空间**：训练物体上，模板的拿住率最好在 30%–70% 之间。接近 100% 说明这些物体太容易，没有提升空间，要换物体；接近 0 说明可能是评价工具或者随机化的问题（比如位移太大），要先查。
4. **基线的差距**：`frequent` 比 `template` 高多少，作为下一个任务里 agent 要超过的那条线。
5. **哪个阶段失败最多**：决定 agent 最可能在哪里有收获。

### 下一个任务（E，预告）

如果这次的工具正常、有提升空间，下一个任务让 1 个编码 agent 在 5090 上按 `risk_mvp/frontend/AGENT.md` 改 `policy.py`，限时 1 小时，然后在留出物体上评价。用 Codex（用户已确定）。

---

## 已完成任务（记录，不要再执行）

### 2026-12-05-grasp-C（已完成）

- **内容**：提示词版本 `exp2`（经验里加上按方向字母的成功率和训练物体上成功率最高的 5 个抓法），只问 4 个测试物体 × 2 种摆放，每个 3 次。
- **结果**：
  - 8 个测试案例上首选成功率 0.64，前 3 命中率 0.75；训练集最常成功 0.65，固定模板 0.45，最优 0.82；
  - 严格标准下 `exp2` 0.29，固定模板和训练集最常成功都是 0.20；
  - Astra 主要照抄经验里的排名，24 次首选中有 21 次在前 5 个里。
- **结果目录**：`grasp_vlm`、`grasp_eval_C`、`grasp_eval_C_strict`。

### 2026-12-05-grasp-B（原编号 2026-12-05-B，已完成）

- **内容**：选抓法改用"拿起"标准（提起超过 3.5 cm、每根施力的手指一直接触）；修复包裹（无名指和小指等其他手指碰到物体后再慢慢合拢）；提示词版本 `exp`（附上训练物体的仿真结果）。
- **结果**：
  - 回归测试通过；
  - 训练物体上，包裹（不滚转、中高度）的成功率从 27% 升到 52%，三指是 59%；
  - 全部 26 个案例上，首选成功率：Astra 0.52，固定模板 0.60，几何启发式 0.58，训练集最常成功 0.61，最优 0.87；
  - 8 个测试案例上：`exp` 0.33，`dims` 0.31，训练集最常成功 0.65。
- **结果目录**：`grasp_gt_v2`、`grasp_vlm`、`grasp_eval_B`、`grasp_eval_B_strict`。

### 2026-12-05-grasp-A（原编号 2026-12-05-A，已完成）

- **内容**：建立 108 个抓法的抓法库（手型 × 方向 × 滚转 × 高度），在 12 个刚体加横放的小鸡蛋上做标准答案扫描，每个物体 2 种摆放，每个抓法 5 个扰动点；Astra 看示意图和照片选出前 3 个抓法。
- **结果**：
  - 回归测试通过；
  - 严格标准下只有 5/26 个案例存在可行抓法；
  - Astra 首选成功率 0.11–0.12，低于固定模板 0.19 和几何启发式 0.18；主要原因是它偏爱包裹，而包裹的实现有问题；
  - 小鸡蛋 1080 次抓取只成功 11 次；
  - 能力表那张图无效（量的是连杆原点，不是指尖）。
- **结果目录**：`grasp_capability`、`grasp_regress`、`grasp_gt`、`grasp_vlm`、`grasp_eval`。
