# 5090 当前任务（每次覆盖，只保留最新一份）

- 任务编号：2026-12-04-T
- 发布者：云端 Claude 会话（读取 `tmp_results/` 的结果）
- 执行者：5090 上的 agent（或你本人）

## 规则

1. 先 `git pull`，然后严格按顺序执行下面的步骤。
2. 每一步的输出都用 `tee` 写进日志。某一步失败时，**不要修改代码**：记下失败的步骤，跳过依赖它的步骤，继续执行其他步骤，最后照常上传。
3. 不要删除 `outputs/risk_mvp` 下已有的数据目录。
4. 最后只运行一次"上传"那一步的命令。
5. 上传成功后告诉用户"任务 2026-12-04-T 已完成"。

## 目的（约 1 小时）

上一轮（S）直立鸡蛋的模型文件被 `.gitignore` 挡住，没有提交，所以安装失败。这一次文件已经补上，安装程序在缺文件时也会直接报错，不会再假装安装成功。这轮重跑鸡蛋和训练：

1. **直立鸡蛋放在蛋杯里**（`egg_upright`）：先搜索位姿，能抓起的话再做快照、渲染、Astra 标注和采集。它是坚硬类的测试物体。
2. **四类模型训练**（3 个种子）：这一次坚硬类应该有测试结果了。

## 步骤

```bash
cd ~/Documents/ChatGPT/Shiqi/tactile-genesis
git pull --no-rebase --no-edit github main
mkdir -p outputs/risk_mvp/task_logs && rm -f outputs/risk_mvp/task_logs/*
```

### 1. 直立鸡蛋：安装资产，然后搜索位姿（约 5 分钟）

```bash
.venv/bin/python -c "import shutil; shutil.rmtree('risk_mvp/assets/ycb/egg_upright', ignore_errors=True)"
ls configs/v1/objaverse_assets/egg_upright/ | tee outputs/risk_mvp/task_logs/1_egg_files.log
.venv/bin/python risk_mvp/objects.py download 2>&1 | grep -i egg | tee outputs/risk_mvp/task_logs/1_egg_install.log
.venv/bin/python risk_mvp/pregrasp_search.py --objects egg_upright --dx -30 -22.5 -15 -7.5 0 7.5 --dy -15 -5 5 15 --dz -20 -10 0 10 20 --out outputs/risk_mvp/pregrasp_egg_upright 2>&1 | tee outputs/risk_mvp/task_logs/1_egg_search.log
grep -E '^egg_upright \{' outputs/risk_mvp/task_logs/1_egg_search.log | cut -c1-300
```

### 2. 快照、渲染、Astra 标注、采集（只有第 1 步 `n_success` > 0 才跑；约 20 分钟）

否则跳过这一步，并在日志里写明。

```bash
.venv/bin/python risk_mvp/snapshot.py --search outputs/risk_mvp/pregrasp_egg_upright --out outputs/risk_mvp/snapshots --objects egg_upright 2>&1 | tee outputs/risk_mvp/task_logs/2_egg_snapshot.log
.venv/bin/python risk_mvp/appearance.py --objects egg_upright 2>&1 | tee outputs/risk_mvp/task_logs/2_egg_appearance.log
.venv/bin/python risk_mvp/vlm_query.py --images outputs/risk_mvp/appearance --out outputs/risk_mvp/vlm_cues --jobs 2 --timeout 900 2>&1 | tee outputs/risk_mvp/task_logs/2_egg_vlm.log
.venv/bin/python risk_mvp/collect.py --objects egg_upright --instances 30 --out outputs/risk_mvp/collect_v2 2>&1 | tee outputs/risk_mvp/task_logs/2_egg_collect.log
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
  $(ls $P/pregrasp_egg_upright/summary.json $P/pregrasp_egg_upright/overview.png $P/appearance/egg_upright_plain.png \
  $P/vlm_cues/labels.json $P/collect_v2/summary.json $P/snapshots/egg_upright*.png 2>/dev/null)
```

## 我会看什么

- 直立鸡蛋能否抓起，Astra 怎么判断它，以及它的压坏率。
- 四类模型：每一类测试物体上 CensorFormer 和贝叶斯的误差对比，以及历史抓取变多时误差的变化曲线。
