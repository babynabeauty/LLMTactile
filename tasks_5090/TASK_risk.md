# 5090 任务：风险模型线（每次覆盖，只保留最新一份）

> 本文件只放风险模型（CensorBayes / CensorFormer）这条线的任务。抓取选择那条线的任务在 `tasks_5090/TASK.md`，两者互不覆盖。

- 任务编号：2026-12-05-C
- 发布者：云端 Claude 会话（风险模型这条线）
- 执行者：5090 上的 agent（或你本人）
- 抓取那条线的任务 2026-12-05-A、B 已跑完；本任务属于风险模型那条线，和它们无关。

## 规则

1. 先 `git pull`，然后严格按顺序执行下面的步骤。
2. 每一步的输出都用 `tee` 写进日志。某一步失败时，**不要修改代码**：记下失败的步骤，继续执行其他步骤，最后照常上传。
3. 不要删除 `outputs/risk_mvp` 下已有的数据目录。这次**不采集**，只用已有数据训练。
4. 最后只运行一次"上传"那一步的命令。
5. 上传成功后告诉用户"任务 2026-12-05-C 已完成"。

## 目的（约 40 分钟）

在真实仿真数据上第一次验证新架构 **CensorBayes**（`risk_mvp/censor_bayes.py`）：
- 神经网络只学**先验**，以相对类别先验的校正量表示，输入是抓取前的信息（Astra 的回答、触觉、先验特征），历史抓取摘要被清零；
- 历史抓取用**精确的删失贝叶斯更新**（和 `bayes_prior.py` 相同的分层模型：物体尺度 + 区域偏移）；
- 5 个网络集成，对不熟悉的物体退回类别先验。

离线实验里，它在第一次抓新物体时比所有手工基线都好，抓过几次之后和贝叶斯一样精确（见 `docs_figs/offline_proof_v4.png`）。这次在四类真实数据上检验，和 `bayes`（Astra 先验）、`bayes_grp`（类别先验）以及旧的 CensorFormer 比较。

## 步骤

```bash
cd ~/Documents/ChatGPT/Shiqi/tactile-genesis
git pull --no-rebase --no-edit github main
mkdir -p outputs/risk_mvp/task_logs && rm -f outputs/risk_mvp/task_logs/*
```

### 1. CensorBayes，3 个种子（每个约 8–10 分钟）

```bash
for SEED in 0 1 2; do .venv/bin/python risk_mvp/train_risk.py --data multi --no-geometry --model censorbayes --steps 3000 --seed $SEED --out outputs/risk_mvp/cb_multi_seed$SEED 2>&1 | tee outputs/risk_mvp/task_logs/1_cb_seed$SEED.log; done
```

### 2. 消融：只用 1 个网络（没有集成和退回机制），种子 0

```bash
.venv/bin/python risk_mvp/train_risk.py --data multi --no-geometry --model censorbayes --members 1 --steps 3000 --seed 0 --out outputs/risk_mvp/cb_multi_single 2>&1 | tee outputs/risk_mvp/task_logs/2_cb_single.log
```

### 3. 对照：旧 CensorFormer，种子 0（和任务 W 相同的设置，用于同一次运行中的对比）

```bash
.venv/bin/python risk_mvp/train_risk.py --data multi --no-geometry --steps 4000 --seed 0 --out outputs/risk_mvp/risk_multi_nogeo_seed0 2>&1 | tee outputs/risk_mvp/task_logs/3_old_seed0.log
```

## 上传（最后只运行这一次）

```bash
P=outputs/risk_mvp
bash risk_mvp/share.sh $P/task_logs $P/cb_multi_seed0 $P/cb_multi_seed1 $P/cb_multi_seed2 $P/cb_multi_single $P/risk_multi_nogeo_seed0
```

## 我会看什么

- 每一类测试物体（李子、灯泡、鹅蛋、芝麻圈）上，CensorBayes 和 `bayes_grp`、`bayes` 的误差对比，分别看第一次抓和有历史抓取之后。
- 有历史抓取之后，它是否和贝叶斯一样好。这一点由设计保证，如果不成立就说明实现有问题。
- `familiarity`：哪些测试物体被判定为"不熟悉"，从而退回类别先验。
