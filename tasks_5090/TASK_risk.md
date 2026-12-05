# 5090 任务：风险模型线（每次覆盖，只保留最新一份）

> 本文件只放风险模型（CensorBayes / CensorFormer）这条线的任务。抓取选择那条线的任务在 `tasks_5090/TASK_grasp.md`，两者互不覆盖。

- 任务编号：2026-12-05-D（轻捏探测实验 E1）
- 发布者：云端 Claude 会话（风险模型这条线）
- 执行者：5090 上的 agent（或你本人）

## 规则

1. 先 `git pull`，然后严格按顺序执行下面的步骤。
2. 每一步的输出都用 `tee` 写进日志。某一步失败时，**不要修改代码**：记下失败的步骤，继续执行其他步骤，最后照常上传。
3. 不要删除 `outputs/risk_mvp` 下已有的数据目录。这次**不采集、不跑仿真**，只用已有数据训练。
4. 不要和抓取那条线的任务同时跑（会抢 GPU，上传也会互相覆盖 `tmp_results/`）。
5. 最后只运行一次"上传"那一步的命令。
6. 上传成功后告诉用户"任务 2026-12-05-D 已完成"。

## 目的（约 1–1.5 小时）

设计文档见 `docs/touch_probe_design.md`。抓之前每根手指轻捏一下，读出所接触区域的刚度。刚体的读数由传感器模型 `risk_mvp/probe.py` 在**构建数据集时**生成：
- 刚度和损坏阈值之间的相关度由材料决定：纸杯 0.9，水果 0.8，鹅蛋 0.7，网球和泡沫 0.3，玻璃、陶瓷、灯泡 0.2，罐头 0.1；
- 水果的压伤点摸起来更软；
- 全局开关 ρ 缩放所有材料的相关度。ρ = 0 表示触觉不含强度信息，即现在的数据。

在 ρ = 0、0.5、0.9 下比较：
- **CensorBayes**（新架构）
- `bayes_grp`：类别先验 + 精确更新
- `bayes_lin`：按类别的线性回归先验（用探测读数和 Astra 的数值）+ 精确更新，是新加的最强手工基线
- `bayes`：Astra 先验 + 精确更新

面包部分仍用原数据（E2 才重采）。

## 步骤

```bash
cd ~/Documents/ChatGPT/Shiqi/tactile-genesis
git pull --no-rebase --no-edit github main
mkdir -p outputs/risk_mvp/task_logs && rm -f outputs/risk_mvp/task_logs/*
```

### 1. ρ = 0.9 和 ρ = 0.5，各 3 个种子；ρ = 0 一个种子（对照），共 7 次训练，每次约 8–10 分钟

```bash
for RHO in 0.9 0.5; do for SEED in 0 1 2; do .venv/bin/python risk_mvp/train_risk.py --data multi --no-geometry --model censorbayes --probe-rho $RHO --steps 3000 --seed $SEED --out outputs/risk_mvp/cbp_rho${RHO}_seed$SEED 2>&1 | tee outputs/risk_mvp/task_logs/1_rho${RHO}_seed$SEED.log; done; done
.venv/bin/python risk_mvp/train_risk.py --data multi --no-geometry --model censorbayes --probe-rho 0 --steps 3000 --seed 0 --out outputs/risk_mvp/cbp_rho0_seed0 2>&1 | tee outputs/risk_mvp/task_logs/1_rho0_seed0.log
```

## 上传（最后只运行这一次）

```bash
P=outputs/risk_mvp
bash risk_mvp/share.sh $P/task_logs $P/cbp_rho0.9_seed0 $P/cbp_rho0.9_seed1 $P/cbp_rho0.9_seed2 $P/cbp_rho0.5_seed0 $P/cbp_rho0.5_seed1 $P/cbp_rho0.5_seed2 $P/cbp_rho0_seed0
```

## 我会看什么（判断标准见设计文档第 8 节）

- **ρ = 0.9**：第一次抓新物体时，CensorBayes 在局部损坏类和易碎类上比 `bayes_grp` 平均低 ≥ 15%，3 个种子都要做到，并且不输给 `bayes_lin`。
- **ρ = 0**：结果应和任务 C 一致。
- **有历史抓取之后**：CensorBayes 和贝叶斯基线一样好。
