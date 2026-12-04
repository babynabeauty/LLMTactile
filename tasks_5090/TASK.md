# 5090 当前任务（每次覆盖，只保留最新一份）

- 任务编号：2026-12-04-H
- 发布者：云端 Claude 会话（读取 `tmp_results/` 的结果）
- 执行者：5090 上的 agent（或你本人）

## 规则

1. 先 `git pull`，然后严格按顺序执行下面的步骤。
2. 每一步的输出都用 `tee` 写进日志。某一步失败时，**不要修改代码**：记下失败的步骤，继续执行其他步骤，最后照常上传。
3. 最后只运行一次"上传"那一步的命令（`share.sh` 每次都会覆盖 `tmp_results/`）。
4. 上传成功后告诉用户"任务 2026-12-04-H 已完成"。

## 目的

任务 G 的 7 种设置里，残差 CensorFormer 在局部损坏和整体易碎两类上都比贝叶斯差，即使把修正量的惩罚加到最大也一样。查到原因是一个 bug：

- 残差模型的起点是用贝叶斯后验的**均值**（对数阈值的均值）构造的对数正态分布，而贝叶斯基线按后验的**中位数**评分。
- 只观察到"没坏"时，后验被截断、分布偏斜，均值比中位数高约 10%（例如 3 N 下没坏后，5.33 N 对 4.85 N）。
- 所以模型从一开始就落后贝叶斯约 0.1 的对数误差，正好是我们看到的差距。

现在起点改用后验中位数，宽度用 16%–84% 分位数。这次重新训练关键设置，并加上"去掉几何特征"的对比。只训练，不跑仿真，约 15 分钟。

## 步骤

```bash
cd ~/Documents/ChatGPT/Shiqi/tactile-genesis
git pull --no-rebase --no-edit github main
mkdir -p outputs/risk_mvp/task_logs && rm -f outputs/risk_mvp/task_logs/*
```

### 1. 四类残差模型（修复后）：步数 × 惩罚

```bash
for S in 1000 3000; do for L in 0.1 1; do .venv/bin/python risk_mvp/train_risk.py --data multi --residual --steps $S --res-l2 $L --out outputs/risk_mvp/risk_multi_res_s${S}_l$L 2>&1 | tee outputs/risk_mvp/task_logs/1_multi_res_s${S}_l$L.log; done; done
```

### 2. 去掉几何特征的对比

每类只有 2–8 个训练物体，几何特征几乎等于物体编号，模型可能在"记物体"。

```bash
.venv/bin/python risk_mvp/train_risk.py --data multi --residual --no-geometry --steps 3000 --res-l2 0.1 --out outputs/risk_mvp/risk_multi_res_nogeo 2>&1 | tee outputs/risk_mvp/task_logs/2_multi_res_nogeo.log
.venv/bin/python risk_mvp/train_risk.py --data multi --no-geometry --steps 4000 --out outputs/risk_mvp/risk_multi_nogeo 2>&1 | tee outputs/risk_mvp/task_logs/2_multi_nogeo.log
.venv/bin/python risk_mvp/train_risk.py --data multi --steps 4000 --out outputs/risk_mvp/risk_multi 2>&1 | tee outputs/risk_mvp/task_logs/2_multi_geo.log
```

### 3. 软物体残差模型（修复后）

```bash
.venv/bin/python risk_mvp/train_risk.py --data soft --residual --collect outputs/risk_mvp/soft_collect_d1 --steps 2000 --out outputs/risk_mvp/risk_soft_res 2>&1 | tee outputs/risk_mvp/task_logs/3_soft_residual.log
```

## 上传（最后只运行这一次）

```bash
bash risk_mvp/share.sh outputs/risk_mvp/task_logs
```

## 我会看什么

- 第 1 步：修复后，残差模型在局部损坏和整体易碎两类上是否至少追平贝叶斯。
- 第 2 步：去掉几何后，留出物体上的误差是变好（说明之前在记物体）还是变差。普通模型有无几何各一次，残差模型无几何一次，和第 1 步对比。
- 第 3 步：软物体残差模型是否追平或超过贝叶斯（任务 G 中是 0.043 对 0.032）。
