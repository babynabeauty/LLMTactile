# 5090 当前任务（每次覆盖，只保留最新一份）

- 任务编号：2026-12-04-W
- 发布者：云端 Claude 会话（读取 `tmp_results/` 的结果）
- 执行者：5090 上的 agent（或你本人）

## 规则

1. 先 `git pull`，然后严格按顺序执行下面的步骤。
2. 每一步的输出都用 `tee` 写进日志。某一步失败时，**不要修改代码**：记下失败的步骤，继续执行其他步骤，最后照常上传。
3. 不要删除 `outputs/risk_mvp` 下已有的数据目录。这次不采集新数据，只训练。
4. 最后只运行一次"上传"那一步的命令。
5. 上传成功后告诉用户"任务 2026-12-04-W 已完成"。

## 目的（约 15 分钟）

任务 V 中，CensorFormer 在坚硬类（鹅蛋）上的误差比贝叶斯低约 4 倍，但这可能来自不公平的比较：模型的输入里有类别标签，它知道"这是坚硬类"，而贝叶斯不知道。这次做两项检查：

1. **公平基线 `bayes_grp`**：贝叶斯的先验不用 Astra 的回答，而是用同类训练物体的真实阈值分布（每类的中位数和离散度），也就是让贝叶斯同样知道类别。这项不需要单独运行，每次训练都会自动额外报告它。
2. **消融 `--no-group`**：把模型输入里的类别标签清零后重新训练，看 CensorFormer 的优势还剩多少。

两种设置（带类别标签、不带类别标签）各跑 3 个种子。每次约 1 分钟。

## 步骤

```bash
cd ~/Documents/ChatGPT/Shiqi/tactile-genesis
git pull --no-rebase --no-edit github main
mkdir -p outputs/risk_mvp/task_logs && rm -f outputs/risk_mvp/task_logs/*
```

### 1. 带类别标签（和任务 V 相同的模型，多报告 bayes_grp）

```bash
for SEED in 0 1 2; do .venv/bin/python risk_mvp/train_risk.py --data multi --no-geometry --steps 4000 --seed $SEED --out outputs/risk_mvp/risk_multi_nogeo_seed$SEED 2>&1 | tee outputs/risk_mvp/task_logs/1_group_seed$SEED.log; done
```

### 2. 不带类别标签（消融）

```bash
for SEED in 0 1 2; do .venv/bin/python risk_mvp/train_risk.py --data multi --no-geometry --no-group --steps 4000 --seed $SEED --out outputs/risk_mvp/risk_multi_nogeo_nogroup_seed$SEED 2>&1 | tee outputs/risk_mvp/task_logs/2_nogroup_seed$SEED.log; done
```

## 上传（最后只运行这一次）

```bash
P=outputs/risk_mvp
bash risk_mvp/share.sh $P/task_logs $P/risk_multi_nogeo_seed0 $P/risk_multi_nogeo_seed1 $P/risk_multi_nogeo_seed2 \
  $P/risk_multi_nogeo_nogroup_seed0 $P/risk_multi_nogeo_nogroup_seed1 $P/risk_multi_nogeo_nogroup_seed2
```

## 我会看什么

- 每一类：CensorFormer 对比 `bayes`（Astra 先验）和 `bayes_grp`（类别先验）。
- 去掉类别标签后，坚硬类和可形变类的优势还在不在。如果还在，就说明优势来自触觉和历史抓取，而不是类别标签。
