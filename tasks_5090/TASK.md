# 5090 当前任务（每次覆盖，只保留最新一份）

- 任务编号：2026-12-04-J
- 发布者：云端 Claude 会话（读取 `tmp_results/` 的结果）
- 执行者：5090 上的 agent（或你本人）

## 规则

1. 先 `git pull`，然后严格按顺序执行下面的步骤。
2. 每一步的输出都用 `tee` 写进日志。某一步失败时，**不要修改代码**：记下失败的步骤，继续执行其他步骤，最后照常上传。
3. 最后只运行一次"上传"那一步的命令（`share.sh` 每次都会覆盖 `tmp_results/`）。
4. 上传成功后告诉用户"任务 2026-12-04-J 已完成"。

## 目的

任务 I 中，无几何模型的"历史抓取卡片数 0 / 1 / 4 / 10"曲线是错的：画曲线时重新生成的验证样本忘了去掉几何，模型拿到了训练时从未见过的输入。分类别的总表不受影响。现在已修复，重跑一遍得到正确的曲线（只训练，约 6 分钟）。

## 步骤

```bash
cd ~/Documents/ChatGPT/Shiqi/tactile-genesis
git pull --no-rebase --no-edit github main
mkdir -p outputs/risk_mvp/task_logs && rm -f outputs/risk_mvp/task_logs/*
for SEED in 0 1 2; do .venv/bin/python risk_mvp/train_risk.py --data multi --no-geometry --steps 4000 --seed $SEED --out outputs/risk_mvp/risk_multi_nogeo_seed$SEED 2>&1 | tee outputs/risk_mvp/task_logs/1_multi_nogeo_seed$SEED.log; done
```

## 上传（最后只运行这一次）

```bash
bash risk_mvp/share.sh outputs/risk_mvp/task_logs
```

## 我会看什么

每类的误差如何随历史抓取卡片数（0 / 1 / 4 / 10）变化，以及和同样本下贝叶斯的对比。
