# 5090 任务：风险模型线（每次覆盖，只保留最新一份）

> 本文件只放风险模型（CensorBayes / CensorFormer）这条线的任务。抓取选择那条线的任务在 `tasks_5090/TASK_grasp.md`，两者互不覆盖。

- 任务编号：2026-12-06-E（轻捏探测 E1 的公平复测）
- 发布者：云端 Claude 会话（风险模型这条线）
- 执行者：5090 上的 agent（或你本人）

## 规则

1. 先 `git pull`，然后严格按顺序执行下面的步骤。
2. 每一步的输出都用 `tee` 写进日志。某一步失败时，**不要修改代码**：记下失败的步骤，继续执行其他步骤，最后照常上传。
3. 不要删除 `outputs/risk_mvp` 下已有的数据目录。这次**不采集、不跑仿真**，只训练。
4. 不要和抓取那条线的任务同时跑（会抢 GPU，上传也会互相覆盖 `tmp_results/`）。
5. 最后只运行一次"上传"那一步的命令。
6. 上传成功后告诉用户"任务 2026-12-06-E 已完成"。

## 目的（约 1 小时）

任务 D 的比较不公平：`bayes_grp` 和 `bayes_lin` 是用训练物体的**真实阈值**拟合的，而 CensorBayes 只能看到删失的抓取结果。现实中机器人拿不到真实阈值。这次改成公平比较：

1. **公平基线**：模型、更新方式、训练损失都和 CensorBayes 完全相同，只是把先验限制成更简单的形式，并且只用删失结果拟合。
   - `bayes_grp_cens`：每类一组常数；
   - `bayes_lin_cens`：每类一个线性函数，输入是触觉 3 列和 Astra 的区域先验。

   原来的 `bayes_grp*` 和 `bayes_lin*` 保留，作为"偷看真实阈值"的上限参考。
2. **CensorBayes 的基础先验**改用公平拟合的类别先验（`--cb-base cens`，现在是默认值）。
3. **先验网络加线性旁路**：卡片直接线性地进入输出，近似线性的"刚度 → 强度"关系更容易学到。训练步数从 3000 加到 6000。
4. **判断标准**只看触觉理论上有信息的两类：局部损坏（李子）和可形变（芝麻圈）。易碎类（灯泡的相关度只有 0.2）和坚硬类（从未压坏）只报告、不考核。

## 步骤

```bash
cd ~/Documents/ChatGPT/Shiqi/tactile-genesis
git pull --no-rebase --no-edit github main
mkdir -p outputs/risk_mvp/task_logs && rm -f outputs/risk_mvp/task_logs/*
```

### 1. ρ = 0.9，3 个种子（每次约 10–12 分钟）

```bash
for SEED in 0 1 2; do .venv/bin/python risk_mvp/train_risk.py --data multi --no-geometry --model censorbayes --probe-rho 0.9 --steps 6000 --seed $SEED --out outputs/risk_mvp/cbe_rho0.9_seed$SEED 2>&1 | tee outputs/risk_mvp/task_logs/1_rho0.9_seed$SEED.log; done
```

### 2. ρ = 0.9，惩罚系数改为 0.001，种子 0

```bash
.venv/bin/python risk_mvp/train_risk.py --data multi --no-geometry --model censorbayes --probe-rho 0.9 --steps 6000 --cb-lam 0.001 --seed 0 --out outputs/risk_mvp/cbe_rho0.9_lam0.001 2>&1 | tee outputs/risk_mvp/task_logs/2_rho0.9_lam0.001.log
```

### 3. 对照 ρ = 0，种子 0

```bash
.venv/bin/python risk_mvp/train_risk.py --data multi --no-geometry --model censorbayes --probe-rho 0 --steps 6000 --seed 0 --out outputs/risk_mvp/cbe_rho0_seed0 2>&1 | tee outputs/risk_mvp/task_logs/3_rho0_seed0.log
```

## 上传（最后只运行这一次）

```bash
P=outputs/risk_mvp
bash risk_mvp/share.sh $P/task_logs $P/cbe_rho0.9_seed0 $P/cbe_rho0.9_seed1 $P/cbe_rho0.9_seed2 $P/cbe_rho0.9_lam0.001 $P/cbe_rho0_seed0
```

## 我会看什么

**通过标准（ρ = 0.9）**：
- 在局部损坏类和可形变类上，第一次抓新物体时，CensorBayes 的误差低于 `bayes_grp_cens` 和 `bayes_lin_cens`；
- 3 个种子都要做到。

**同时报告**：
- 带 `*` 的两个"偷看真实阈值"的基线，作为上限参考；
- 有历史抓取之后各方法的表现；
- 日志里 `censored-fit group priors` 一行，即只从删失结果拟合出的每类阈值中位数，看它和真实值差多少。
