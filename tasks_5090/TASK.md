# 5090 当前任务（每次覆盖，只保留最新一份）

- 任务编号：2026-12-04-I
- 发布者：云端 Claude 会话（读取 `tmp_results/` 的结果）
- 执行者：5090 上的 agent（或你本人）

## 规则

1. 先 `git pull`，然后严格按顺序执行下面的步骤。
2. 每一步的输出都用 `tee` 写进日志。某一步失败时，**不要修改代码**：记下失败的步骤，继续执行其他步骤，最后照常上传。
3. 最后只运行一次"上传"那一步的命令（`share.sh` 每次都会覆盖 `tmp_results/`）。
4. 上传成功后告诉用户"任务 2026-12-04-I 已完成"。

## 目的

任务 H 中，去掉几何特征后，普通 CensorFormer 在留出物体上大幅变好：

| 类别 | 有几何 | 无几何 |
|---|---|---|
| 整体易碎 | 0.86 | **0.14** |
| 整体坚硬 | 1.35 | **0.24** |
| 可形变 | 0.16 | **0.06** |
| 局部损坏 | 0.25 | 0.26 |

易碎类的 0.14 甚至好于残差设置下贝叶斯的 0.19。但普通模型的评估样本和贝叶斯不同（历史抓取是随机抽取的 0–10 条，不是按顺序），不能直接比较。现在已修改：普通模型的每个评估样本也计算同一组历史抓取下的贝叶斯结果。

这次只训练，约 10 分钟：
1. 无几何的普通模型，用 3 个随机种子各训练一次，看结果是否稳定，并和同样本下的贝叶斯对比。
2. 有几何的普通模型（种子 0），作为对照。

## 步骤

```bash
cd ~/Documents/ChatGPT/Shiqi/tactile-genesis
git pull --no-rebase --no-edit github main
mkdir -p outputs/risk_mvp/task_logs && rm -f outputs/risk_mvp/task_logs/*
```

### 1. 无几何的普通模型，3 个种子

```bash
for SEED in 0 1 2; do .venv/bin/python risk_mvp/train_risk.py --data multi --no-geometry --steps 4000 --seed $SEED --out outputs/risk_mvp/risk_multi_nogeo_seed$SEED 2>&1 | tee outputs/risk_mvp/task_logs/1_multi_nogeo_seed$SEED.log; done
```

### 2. 有几何的普通模型（对照）

```bash
.venv/bin/python risk_mvp/train_risk.py --data multi --steps 4000 --seed 0 --out outputs/risk_mvp/risk_multi_geo_seed0 2>&1 | tee outputs/risk_mvp/task_logs/2_multi_geo_seed0.log
```

## 上传（最后只运行这一次）

```bash
bash risk_mvp/share.sh outputs/risk_mvp/task_logs
```

## 我会看什么

- 每个日志末尾的分类别表格（模型 / 先验 / 贝叶斯），以及"历史抓取卡片数 0 / 1 / 4 / 10"时的误差。
- 3 个种子的结果是否一致，无几何的模型在哪些类别上稳定优于贝叶斯。
