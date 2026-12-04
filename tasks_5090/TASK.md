# 5090 当前任务（每次覆盖，只保留最新一份）

- 任务编号：2026-12-04-R
- 发布者：云端 Claude 会话（读取 `tmp_results/` 的结果）
- 执行者：5090 上的 agent（或你本人）

## 规则

1. 先 `git pull`，然后严格按顺序执行下面的步骤。
2. 每一步的输出都用 `tee` 写进日志。某一步失败时，**不要修改代码**：记下失败的步骤，跳过依赖它的步骤，继续执行其他步骤，最后照常上传。
3. 不要删除 `outputs/risk_mvp` 下已有的数据目录。
4. 最后只运行一次"上传"那一步的命令。
5. 上传成功后告诉用户"任务 2026-12-04-R 已完成"。

## 目的（约 1.5 小时）

1. **鸡蛋放到蛋托上**。蛋托由 4 根细柱组成，高 25 mm。鸡蛋被抬高后，手指能伸到它的赤道以下。本地 CPU 测试中，鸡蛋在蛋托上 3 秒内纹丝不动。完成位姿搜索后，接着做快照、渲染、Astra 标注和采集。
2. **四类模型的第一次正式训练**：不用几何特征，3 个种子。面包用现有数据（`soft_collect_b1`），其损坏标签用的是实测拇指力。
3. **面包控制器第二轮测试**：先碰上的手指在三指都碰上之前主动让开，不再把面包夹着往前推。这是为之后重采面包做准备，不影响这次训练。

## 步骤

```bash
cd ~/Documents/ChatGPT/Shiqi/tactile-genesis
git pull --no-rebase --no-edit github main
mkdir -p outputs/risk_mvp/task_logs && rm -f outputs/risk_mvp/task_logs/*
```

### 1. 鸡蛋（蛋托）：搜索位姿，然后快照、渲染、Astra 标注、采集（约 25 分钟）

```bash
.venv/bin/python risk_mvp/pregrasp_search.py --objects egg --dx -30 -22.5 -15 -7.5 0 7.5 --dy -15 -5 5 15 --dz -20 -10 0 10 20 --out outputs/risk_mvp/pregrasp_egg 2>&1 | tee outputs/risk_mvp/task_logs/1_egg_search.log
grep -E '^egg \{' outputs/risk_mvp/task_logs/1_egg_search.log | cut -c1-300
```

下面四条**只有当** `n_success` > 0 时才跑，否则跳过并在日志里写明：

```bash
.venv/bin/python risk_mvp/snapshot.py --search outputs/risk_mvp/pregrasp_egg --out outputs/risk_mvp/snapshots --objects egg 2>&1 | tee outputs/risk_mvp/task_logs/1_egg_snapshot.log
.venv/bin/python risk_mvp/appearance.py --objects egg 2>&1 | tee outputs/risk_mvp/task_logs/1_egg_appearance.log
.venv/bin/python risk_mvp/vlm_query.py --images outputs/risk_mvp/appearance --out outputs/risk_mvp/vlm_cues --jobs 2 --timeout 900 2>&1 | tee outputs/risk_mvp/task_logs/1_egg_vlm.log
.venv/bin/python risk_mvp/collect.py --objects egg --instances 30 --out outputs/risk_mvp/collect_v2 2>&1 | tee outputs/risk_mvp/task_logs/1_egg_collect.log
```

### 2. 四类模型训练（3 个种子，约 30 分钟）

即使第 1 步失败也要跑。那样坚硬类就没有测试样本，日志里会显示这一点。

```bash
for SEED in 0 1 2; do .venv/bin/python risk_mvp/train_risk.py --data multi --no-geometry --steps 4000 --seed $SEED --out outputs/risk_mvp/risk_multi_nogeo_seed$SEED 2>&1 | tee outputs/risk_mvp/task_logs/2_multi_nogeo_seed$SEED.log; done
```

### 3. 面包控制器第二轮（6 次运行，约 20 分钟）

```bash
bash risk_mvp/run_bread_ctrl2.sh 2>&1 | tee outputs/risk_mvp/task_logs/3_bread_ctrl2.log
```

## 上传（最后只运行这一次）

```bash
P=outputs/risk_mvp
bash risk_mvp/share.sh $P/task_logs $P/risk_multi_nogeo_seed0 $P/risk_multi_nogeo_seed1 $P/risk_multi_nogeo_seed2 \
  $(ls $P/bread_ctrl2/*/summary.json $P/bread_ctrl2/*/grasp_*.npz $P/bread_ctrl2/*/soft_grasp.png \
  $P/pregrasp_egg/summary.json $P/pregrasp_egg/overview.png $P/appearance/egg_plain.png $P/vlm_cues/labels.json $P/collect_v2/summary.json 2>/dev/null)
```

## 我会看什么

- 鸡蛋放到蛋托上后能否抓起，以及它的采集结果和 Astra 的判断。
- 四类模型：每一类测试物体上 CensorFormer 和贝叶斯的误差对比，以及历史抓取变多时误差怎么变化。
- 面包控制器：超调倍数和抓起成功率是否同时变好。如果是，就用这个设置重采面包。
