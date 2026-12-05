# 5090 任务：抓取选择线

> 本文件只放抓取选择（`risk_mvp/grasp/`，Astra 选择抓法）这条线的任务。风险模型线（CensorBayes / CensorFormer）的任务在 `tasks_5090/TASK_risk.md`，两者互不覆盖。
> 编号带 `grasp`，和风险模型线的编号区分。文件开头是**当前任务**，执行这一节即可；后面的"已完成任务"只是记录，不要再执行。

---

## 当前任务：2026-12-05-grasp-C

- 发布者：云端 Claude 会话（抓取选择这条线）
- 执行者：5090 上的 agent（或你本人）

### 规则

1. 先 `git pull`，然后严格按顺序执行下面的步骤。
2. 每一步的输出都用 `tee` 写进日志。日志目录是 **`outputs/risk_mvp/task_logs_grasp`**（风险模型线用 `task_logs`，两边互不清除）。某一步失败时，**不要修改代码**：记下失败的步骤，继续执行其他步骤，最后照常上传。
3. 不要删除 `outputs/risk_mvp` 下已有的数据目录。这次不跑仿真，只问 Astra 并评价。
4. 最后只运行一次"上传"那一步的命令。注意 `share.sh` 会整体替换 `tmp_results/`；以前上传的结果仍然保存在 git 历史里。
5. 上传成功后告诉用户"任务 2026-12-05-grasp-C 已完成"。

### 目的（约 30 分钟）

任务 B 中，带经验的 Astra（`exp`）在 8 个测试案例上的首选成功率是 0.33，和不带经验时（0.31）差不多，远低于"训练集最常成功"（0.65）。它学会了用三指，但没有用上"滚转 − 更好"这一条；在灯泡上还选了斜向（成功率 0.2），而正向有 0.6。

原因之一是我们给的经验不完整：A–D 四个方向字母对每个物体都代表同样的、相对机械臂的方向，但经验里没有按方向统计。这次的新版本 `exp2` 补上了两项：

- 按方向字母的成功率：A 44%，B 59%，C 42%，D 56%；
- 训练物体上平均成功率最高的 5 个抓法，第一名是"三指、方向 B、滚转 −、中高度"，68%。

还是只问 4 个测试物体 × 2 种摆放，每个问 3 次，共 24 次。目的是分清两种可能：Astra 不会用经验，还是我们给的经验不全。

### 步骤

```bash
cd ~/Documents/ChatGPT/Shiqi/tactile-genesis
git pull --no-rebase --no-edit github main
mkdir -p outputs/risk_mvp/task_logs_grasp && rm -f outputs/risk_mvp/task_logs_grasp/*
.venv/bin/python -m pytest -q risk_mvp/tests/test_grasp.py 2>&1 | tee outputs/risk_mvp/task_logs_grasp/0_tests.log
```

#### 1. 用 `exp2` 提问（约 20–30 分钟，24 次）

经验从任务 B 的 `grasp_gt_v2` 生成，原文保存在 `grasp_vlm/experience_exp2.txt`。

```bash
.venv/bin/python risk_mvp/grasp/vlm_select.py ask --variants exp2 --experience outputs/risk_mvp/grasp_gt_v2 --objects 018_plum lightbulb goose_egg_lying egg_lying --out outputs/risk_mvp/grasp_vlm --repeats 3 --workers 2 --timeout 900 2>&1 | tee outputs/risk_mvp/task_logs_grasp/1_vlm_exp2.log
```

#### 2. 评价（约 1 分钟，只用 CPU）：两种标准各一次

```bash
.venv/bin/python risk_mvp/grasp/eval.py --gt outputs/risk_mvp/grasp_gt_v2 --vlm outputs/risk_mvp/grasp_vlm --out outputs/risk_mvp/grasp_eval_C --criterion held 2>&1 | tee outputs/risk_mvp/task_logs_grasp/2a_eval_held.log
.venv/bin/python risk_mvp/grasp/eval.py --gt outputs/risk_mvp/grasp_gt_v2 --vlm outputs/risk_mvp/grasp_vlm --out outputs/risk_mvp/grasp_eval_C_strict --criterion strict 2>&1 | tee outputs/risk_mvp/task_logs_grasp/2b_eval_strict.log
```

### 上传（最后只运行这一次）

```bash
P=outputs/risk_mvp
bash risk_mvp/share.sh $P/task_logs_grasp $P/grasp_vlm $P/grasp_eval_C $P/grasp_eval_C_strict
```

### 记录了什么

- `grasp_vlm/answers/*_exp2_*.json`：24 个回答的原文和解析结果；`grasp_vlm/experience_exp2.txt`：Astra 看到的经验；
- `grasp_eval_C/metrics.json`：各方法在 8 个测试案例上的指标，按"拿起"标准；`grasp_eval_C_strict/` 是严格标准下的结果。

### 我会看什么

1. **在 8 个测试案例上，`astra_exp2` 的首选成功率**，和 `astra_exp`（0.33）、训练集最常成功（0.65）、几何启发式（0.42）、固定模板（0.45）比较。
2. **它是否采纳了经验**：是否选了方向 B 或 D、滚转 −，以及在灯泡上是否不再选斜向。
3. **判断标准**：
   - 达到 0.55 以上（和"训练集最常成功"相差不到 0.1），说明 Astra 能用好完整的经验，之前是我们给的经验不全；
   - 仍然在 0.35 左右，说明把经验写成文字交给 Astra 不起作用，这条线按方案 3 收尾。
   - 案例只有 8 个，差别小于 0.1 不能下结论。

---

## 已完成任务（记录，不要再执行）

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
