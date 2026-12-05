# 5090 当前任务（每次覆盖，只保留最新一份）

- 任务编号：2026-12-05-A
- 发布者：云端 Claude 会话（读取 `tmp_results/` 的结果）
- 执行者：5090 上的 agent（或你本人）

## 规则

1. 先 `git pull`，然后严格按顺序执行下面的步骤。
2. 每一步的输出都用 `tee` 写进日志。某一步失败时，**不要修改代码**：记下失败的步骤，继续执行其他步骤，最后照常上传。
3. 不要删除 `outputs/risk_mvp` 下已有的数据目录。这次的输出全部写到新目录 `outputs/risk_mvp/grasp_*`，不动风险流程的数据。
4. 最后只运行一次"上传"那一步的命令。
5. 上传成功后告诉用户"任务 2026-12-05-A 已完成"。

## 目的（约 1.5–2.5 小时，大部分时间无人值守）

第一次验证 **Astra 选择抓法的能力**。新代码放在 `risk_mvp/grasp/`，是一条需要显式调用的支线：现有的三指模板流程（`cuboid_tripod.json` → `pregrasp_search` → `snapshot` → `collect`）一行都没有改。

- **抓法库**：在现有三个手型模板（捏、三指、包裹）的基础上，把整个手掌位姿绕竖直轴转动（4 个方向）、绕抓取轴滚转（3 档）、上下移动（3 档），共 108 个抓法。每个抓法再加 5 个 ±5 mm 的扰动点。
- **标准答案**：在仿真里把每个物体、每种摆放下的所有抓法都跑一遍，记录成功率和有名字的失败原因。
- **方式 A**：Astra 看示意图和照片，选出最好的 3 个抓法。
- **评价**：和固定模板、随机选择、训练集最常成功、几何启发式、最优抓法比较。

物体是四类划分里的 12 个刚体，加上**直接横放在桌面上的 41 mm 鸡蛋**（`egg_lying`，不带支架），每个物体有 0° 和 90° 两种摆放。

## 步骤

```bash
cd ~/Documents/ChatGPT/Shiqi/tactile-genesis
git pull --no-rebase --no-edit github main
mkdir -p outputs/risk_mvp/task_logs && rm -f outputs/risk_mvp/task_logs/*
```

### 1. 手的能力表（约 2 分钟）

目的：查看每个手型张开和合拢时，拇指到其他手指的距离，和物体宽度对照。

```bash
.venv/bin/python risk_mvp/grasp/capability.py --out outputs/risk_mvp/grasp_capability 2>&1 | tee outputs/risk_mvp/task_logs/1_capability.log
```

### 2. 回归测试：新代码和旧代码在模板位姿上的结果是否一致（约 5 分钟）

目的：确认新的抓取过程和 `pregrasp_search` 完全等价。如果这一步不通过，第 4 步的标准答案就不可信。

```bash
.venv/bin/python risk_mvp/pregrasp_search.py --objects 056_tennis_ball 061_foam_brick --out outputs/risk_mvp/grasp_regress/old 2>&1 | tee outputs/risk_mvp/task_logs/2a_regress_old.log
.venv/bin/python risk_mvp/grasp/sweep.py --objects 056_tennis_ball 061_foam_brick --sets tripod --yaws 0 --tilts 0 --heights M --jitter old --placements 0 --out outputs/risk_mvp/grasp_regress/new 2>&1 | tee outputs/risk_mvp/task_logs/2b_regress_new.log
.venv/bin/python risk_mvp/grasp/regress.py --old outputs/risk_mvp/grasp_regress/old --new outputs/risk_mvp/grasp_regress/new 2>&1 | tee outputs/risk_mvp/task_logs/2c_regress.log
```

日志的最后一行应当是 `REGRESSION PASSED`。如果是 `FAILED`，照样继续执行后面的步骤。

### 3. 方式 A 用到的物体照片（约 5 分钟）

```bash
.venv/bin/python risk_mvp/grasp/vlm_select.py render --out outputs/risk_mvp/grasp_vlm 2>&1 | tee outputs/risk_mvp/task_logs/3_vlm_render.log
```

### 4. Astra 选抓法（后台运行）和标准答案扫描（前台运行），两者同时进行

Astra 查询共 156 次（13 个物体 × 2 种摆放 × 2 种提示词 × 重复 3 次），并发数为 2，大约需要 1–2 小时。标准答案扫描大约 30–60 分钟。两者互不依赖，所以同时运行。如果 Astra 查询中断，重新运行同一条命令即可，已有的回答不会重复询问。

```bash
nohup .venv/bin/python risk_mvp/grasp/vlm_select.py ask --out outputs/risk_mvp/grasp_vlm --repeats 3 --workers 2 --timeout 900 > outputs/risk_mvp/task_logs/4a_vlm_ask.log 2>&1 &
VLM_PID=$!
.venv/bin/python risk_mvp/grasp/sweep.py --out outputs/risk_mvp/grasp_gt --replay 2>&1 | tee outputs/risk_mvp/task_logs/4b_sweep.log
wait $VLM_PID; echo "vlm ask exit $?" | tee -a outputs/risk_mvp/task_logs/4a_vlm_ask.log
```

### 5. 评价（约 1 分钟，只用 CPU）

```bash
.venv/bin/python risk_mvp/grasp/eval.py --gt outputs/risk_mvp/grasp_gt --vlm outputs/risk_mvp/grasp_vlm --out outputs/risk_mvp/grasp_eval 2>&1 | tee outputs/risk_mvp/task_logs/5_eval.log
```

## 上传（最后只运行这一次）

```bash
P=outputs/risk_mvp
bash risk_mvp/share.sh $P/task_logs $P/grasp_capability $P/grasp_regress $P/grasp_gt $P/grasp_vlm $P/grasp_eval
```

## 记录了什么

- `grasp_gt/<物体>.json`：每一次抓取的抓法、扰动、是否成功、失败原因、提起高度、滑移、转角、接触点，以及接触点所在的区域；
- `grasp_gt/gt.json`：每个物体和摆放下，每个抓法的成功率和失败原因计数，以及几何特征（沿各方向的宽度、高度）；
- `grasp_vlm/answers/*.json`：Astra 的原始回答；`choices.json`：解析后的抓法排序；`sheets/*.png`：Astra 看到的图；
- `grasp_eval/metrics.json`：各方法的首选成功率、前 3 命中率、遗憾值，按全部、可行、各类别、测试物体、小鸡蛋分别统计。

## 我会看什么

1. **`2c_regress.log`**：新旧代码在网球和泡沫砖上的成功数之差不超过 2，逐个环境的一致率不低于 90%。不通过就先修代码，后面的结论都不用。
2. **`grasp_eval/gt_map.png`**：如果大部分物体只有"三指 0° 中高度"这一个抓法可行，说明抓法库太窄，比较没有意义。
3. **`grasp_eval/topk_bar.png`**：Astra 的首选成功率要高于固定模板和随机，并且**不低于几何启发式**，才算通过验证。如果低于几何启发式，就如实报告。
4. **`stage_failures.png`、`width_vs_success.png`、`egg_lying_best_frames.png`**：小鸡蛋有没有任何一个抓法能稳定抓起；如果没有，主要是哪一种失败原因（碰桌面、合拢前误碰，还是某根手指没碰到）。
