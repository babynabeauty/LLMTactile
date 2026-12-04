# 5090 当前任务（每次覆盖，只保留最新一份）

- 任务编号：2026-12-04-V
- 发布者：云端 Claude 会话（读取 `tmp_results/` 的结果）
- 执行者：5090 上的 agent（或你本人）

## 规则

1. 先 `git pull`，然后严格按顺序执行下面的步骤。
2. 每一步的输出都用 `tee` 写进日志。某一步失败时，**不要修改代码**：记下失败的步骤，跳过依赖它的步骤，继续执行其他步骤，最后照常上传。
3. 不要删除 `outputs/risk_mvp` 下已有的数据目录。
4. 最后只运行一次"上传"那一步的命令。
5. 上传成功后告诉用户"任务 2026-12-04-V 已完成"。

## 目的（约 1 小时）

任务 U 中，放在蛋杯里的鹅蛋是 0/120。原因是蛋杯的柱子正好在指尖高度，挡住了手指。现在改成**鹅蛋横躺在桌面上**（`goose_egg_lying`，56 mm 粗，和网球差不多）。云端用 CPU 做的小规模搜索里，握力 6/3/3 N（拇指/食指/中指）时 45 个位姿中有 41 个能提起来，其中 5 个满足严格的成功标准。鹅蛋的阈值是 40–90 N，6 N 远压不坏它，它本来就是"看起来易碎、其实很硬"的坚硬类物体。

这一轮：

1. **鹅蛋（横放）**：用握力 6/3/3 N 搜索位姿，然后做快照、渲染、Astra 标注和采集。
2. **四类模型训练**（3 个种子）：这一次坚硬类应该有测试结果了。

## 步骤

```bash
cd ~/Documents/ChatGPT/Shiqi/tactile-genesis
git pull --no-rebase --no-edit github main
mkdir -p outputs/risk_mvp/task_logs && rm -f outputs/risk_mvp/task_logs/*
```

### 1. 直立鸡蛋：安装资产，然后搜索位姿（约 5 分钟）

```bash
.venv/bin/python -c "import shutil; shutil.rmtree('risk_mvp/assets/ycb/goose_egg_lying', ignore_errors=True)"
ls configs/v1/objaverse_assets/goose_egg_lying/ | tee outputs/risk_mvp/task_logs/1_egg_files.log
.venv/bin/python risk_mvp/objects.py download 2>&1 | grep -i egg | tee outputs/risk_mvp/task_logs/1_egg_install.log
.venv/bin/python risk_mvp/pregrasp_search.py --objects goose_egg_lying --dx -15 -7.5 0 --dy -10 -5 0 5 10 --dz -5 0 5 --target 6 3 3 --out outputs/risk_mvp/pregrasp_goose_egg_lying 2>&1 | tee outputs/risk_mvp/task_logs/1_egg_search.log
grep -E '^goose_egg_lying \{' outputs/risk_mvp/task_logs/1_egg_search.log | cut -c1-300
```

### 2. 快照、渲染、Astra 标注、采集（只有第 1 步 `n_success` > 0 才跑；约 20 分钟）

否则跳过这一步，并在日志里写明。

```bash
.venv/bin/python risk_mvp/snapshot.py --search outputs/risk_mvp/pregrasp_goose_egg_lying --out outputs/risk_mvp/snapshots --objects goose_egg_lying 2>&1 | tee outputs/risk_mvp/task_logs/2_egg_snapshot.log
.venv/bin/python risk_mvp/appearance.py --objects goose_egg_lying 2>&1 | tee outputs/risk_mvp/task_logs/2_egg_appearance.log
.venv/bin/python risk_mvp/vlm_query.py --images outputs/risk_mvp/appearance --out outputs/risk_mvp/vlm_cues --jobs 2 --timeout 900 2>&1 | tee outputs/risk_mvp/task_logs/2_egg_vlm.log
.venv/bin/python risk_mvp/collect.py --objects goose_egg_lying --instances 30 --out outputs/risk_mvp/collect_v2 2>&1 | tee outputs/risk_mvp/task_logs/2_egg_collect.log
```

### 3. 四类模型训练（3 个种子，约 30 分钟；即使鸡蛋失败也要跑）

鸡蛋失败的话，坚硬类就没有测试样本，日志里会显示这一点。

```bash
for SEED in 0 1 2; do .venv/bin/python risk_mvp/train_risk.py --data multi --no-geometry --steps 4000 --seed $SEED --out outputs/risk_mvp/risk_multi_nogeo_seed$SEED 2>&1 | tee outputs/risk_mvp/task_logs/3_multi_nogeo_seed$SEED.log; done
```

## 上传（最后只运行这一次）

```bash
P=outputs/risk_mvp
bash risk_mvp/share.sh $P/task_logs $P/risk_multi_nogeo_seed0 $P/risk_multi_nogeo_seed1 $P/risk_multi_nogeo_seed2 \
  $(ls $P/pregrasp_goose_egg_lying/summary.json $P/pregrasp_goose_egg_lying/overview.png $P/appearance/goose_egg_lying_plain.png \
  $P/vlm_cues/labels.json $P/collect_v2/summary.json $P/snapshots/goose_egg_lying*.png 2>/dev/null)
```

## 我会看什么

- 直立鸡蛋能否抓起，Astra 怎么判断它，以及它的压坏率。
- 四类模型：每一类测试物体上 CensorFormer 和贝叶斯的误差对比，以及历史抓取变多时误差的变化曲线。
