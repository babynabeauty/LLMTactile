# 5090 当前任务（每次覆盖，只保留最新一份）

- 任务编号：2026-12-04-P（补完 O 中没跑成的部分，并收集面包诊断数据）
- 发布者：云端 Claude 会话（读取 `tmp_results/` 的结果）
- 执行者：5090 上的 agent（或你本人）

## 规则

1. 先 `git pull`，然后严格按顺序执行下面的步骤。
2. 每一步的输出都用 `tee` 写进日志。某一步失败时，**不要修改代码**：记下失败的步骤，跳过依赖它的步骤，继续执行其他步骤，最后照常上传。
3. **不要删除** `outputs/risk_mvp/vlm_cues`、`vlm_soft`、`soft_collect_b1`：已经得到的 Astra 回答会自动复用，重新运行同一条命令会从中断的地方继续。
4. 最后只运行一次"上传"那一步的命令。
5. 上传成功后告诉用户"任务 2026-12-04-P 已完成"。

## 背景（任务 O 的结果）

- 面包采集已完成（48 个实例），这次不用重跑。但即使握力很小，面包也常被判定压坏，需要拿到力曲线来诊断，所以这次要上传几份原始轨迹。
- Astra 遇到 429（限流）和 600 s 超时，刚体标注没有完成，所以刚体采集和训练都被跳过了。
- 姿态搜索中，茶杯和鸡蛋 45 个候选位姿全部失败：茶杯多为拇指提前碰到，鸡蛋多为拇指没碰到。这次扩大搜索范围再试一次。

## 步骤

```bash
cd ~/Documents/ChatGPT/Shiqi/tactile-genesis
git pull --no-rebase --no-edit github main
mkdir -p outputs/risk_mvp/task_logs && rm -f outputs/risk_mvp/task_logs/*
codex exec --skip-git-repo-check "Reply with the single word: ok" 2>&1 | tail -3 | tee outputs/risk_mvp/task_logs/0_codex_check.log
```

### 1. 茶杯、鸡蛋：扩大位姿搜索（约 5 分钟）

这一步写到单独的目录，不覆盖 `pregrasp_v2`。

```bash
.venv/bin/python risk_mvp/pregrasp_search.py --objects teacup egg --dx -30 -22.5 -15 -7.5 0 7.5 --dy -15 -5 5 15 --dz -20 -10 0 10 20 --out outputs/risk_mvp/pregrasp_wide 2>&1 | tee outputs/risk_mvp/task_logs/1_search_wide.log
grep -E '^(teacup|egg) \{' outputs/risk_mvp/task_logs/1_search_wide.log | cut -c1-200
```

**只有当**茶杯或鸡蛋的 `n_success` > 0 时，才对成功的那个物体执行下面两条（把 `<成功的物体>` 换成 teacup 和/或 egg）。否则跳过这两条，并在日志里写明：

```bash
.venv/bin/python risk_mvp/snapshot.py --search outputs/risk_mvp/pregrasp_wide --out outputs/risk_mvp/snapshots --objects <成功的物体> 2>&1 | tee outputs/risk_mvp/task_logs/1_snapshot.log
.venv/bin/python risk_mvp/appearance.py --objects <成功的物体> 2>&1 | tee outputs/risk_mvp/task_logs/1_appearance.log
```

### 2. Astra 刚体标注（续跑，降低并发）

- 用 2 路并发、900 s 超时，会复用已有的回答。
- 如果连续 30 分钟一个 `ok` 都没有（全是 429 或超时），就停止这一步，记录下来，直接进入第 4 步。不要一直等。
- 如果中途停了，可以等限额恢复后再运行同一条命令，它会接着跑。

```bash
.venv/bin/python risk_mvp/vlm_query.py --images outputs/risk_mvp/appearance --out outputs/risk_mvp/vlm_cues --jobs 2 --timeout 900 2>&1 | tee outputs/risk_mvp/task_logs/2_vlm.log
```

### 3. Astra 面包标注（4 个面包，带软物体提示）

```bash
.venv/bin/python risk_mvp/vlm_query.py --images outputs/risk_mvp/soft_appearance --out outputs/risk_mvp/vlm_soft --hints configs/v1/softvt_vlm_hints.json --jobs 2 --timeout 900 2>&1 | tee outputs/risk_mvp/task_logs/3_vlm_soft.log
```

### 4. 刚体采集（约 20–30 分钟；只有第 2 步全部完成才跑）

```bash
.venv/bin/python risk_mvp/collect.py --objects paper_cup glass_cup teacup lightbulb egg --instances 30 --out outputs/risk_mvp/collect_v2 2>&1 | tee outputs/risk_mvp/task_logs/4_collect.log
```

这次**不训练**。先确认面包的损坏判定是否合理，再训练。

## 上传（最后只运行这一次）

除了日志，还要上传：
- 面包试抓的力曲线图（`soft_grasp.png`）和 `summary.json`；
- 4 个面包实例的原始轨迹（npz，每个几 MB）：肉桂卷 inst0000、编织面包 inst0001、凯撒面包 inst0002、芝麻圈 inst0003。

```bash
P=outputs/risk_mvp
bash risk_mvp/share.sh $P/task_logs $(ls $P/pregrasp_wide/summary.json $P/pregrasp_wide/overview.png \
  $P/vlm_cues/labels.json $P/vlm_soft/labels.json $P/collect_v2/summary.json \
  $P/bread_grasp/*/soft_grasp.png $P/bread_grasp/*/summary.json \
  $P/soft_collect_b1/inst000[0-3]/grasp_*.npz $P/soft_collect_b1/inst000[0-3]/summary.json \
  $P/appearance/teacup_plain.png $P/appearance/egg_plain.png 2>/dev/null)
```

## 我会看什么

- 面包：拇指力曲线在哪个阶段（闭合、提起、保持）冲过阈值，是控制器超调还是接触力读数有尖峰。据此修改判定或控制，再决定面包数据要不要重采。
- 茶杯、鸡蛋能否抓起。抓不起来就要调整物体尺寸或换物体。
- Astra 标注是否完成。
