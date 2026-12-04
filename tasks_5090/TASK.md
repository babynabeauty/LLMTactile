# 5090 当前任务（每次覆盖，只保留最新一份）

- 任务编号：2026-12-03-G
- 发布者：云端 Claude 会话（读取 `tmp_results/` 的结果）
- 执行者：5090 上的 agent（或你本人）

## 规则

1. 先 `git pull`，然后严格按顺序执行下面的步骤。
2. 每一步的输出都用 `tee` 写进日志。某一步失败时，**不要修改代码**：记下失败的步骤，继续执行其他步骤，最后照常上传。
3. 最后只运行一次"上传"那一步的命令（`share.sh` 每次都会覆盖 `tmp_results/`）。
4. 上传成功后告诉用户"任务 2026-12-03-G 已完成"。

## 目的

任务 F 里，四类一起训练的残差 CensorFormer 只在软物体上追平了贝叶斯更新（误差 0.031 对 0.032）。在局部损坏和整体易碎两类上，它反而比贝叶斯差（0.31 对 0.23、0.29 对 0.19），说明模型学到的"修正"在没见过的物体上帮了倒忙，是过拟合。

这次只训练，不跑仿真，约 15 分钟：
1. 补跑任务 F 第 1 步。上次漏写了 `--collect`，读到的是刚体数据目录，所以 0 个样本。
2. 四类一起训练残差模型，扫描两个控制过拟合的参数：
   - 训练步数：1000 / 3000；
   - 修正量的惩罚 `--res-l2`：0.01（默认）/ 0.1 / 1。越大，模型越贴近贝叶斯。
3. 另外试一次"VLM 随机丢弃"（训练时 30% 的样本不给 Astra 的标注），让模型不过度依赖 VLM，学会更多利用触觉和历史抓取。

## 步骤

```bash
cd ~/Documents/ChatGPT/Shiqi/tactile-genesis
git pull --no-rebase --no-edit github main
mkdir -p outputs/risk_mvp/task_logs && rm -f outputs/risk_mvp/task_logs/*
```

### 1. 软物体残差模型（补跑）

```bash
.venv/bin/python risk_mvp/train_risk.py --data soft --residual --collect outputs/risk_mvp/soft_collect_d1 --steps 2000 --out outputs/risk_mvp/risk_soft_res 2>&1 | tee outputs/risk_mvp/task_logs/1_soft_residual.log
```

### 2. 四类残差模型：步数 × 惩罚

```bash
for S in 1000 3000; do for L in 0.01 0.1 1; do .venv/bin/python risk_mvp/train_risk.py --data multi --residual --steps $S --res-l2 $L --out outputs/risk_mvp/risk_multi_res_s${S}_l$L 2>&1 | tee outputs/risk_mvp/task_logs/2_multi_res_s${S}_l$L.log; done; done
```

### 3. 四类残差模型 + VLM 随机丢弃

```bash
.venv/bin/python risk_mvp/train_risk.py --data multi --residual --steps 3000 --res-l2 0.1 --vlm-dropout 0.3 --out outputs/risk_mvp/risk_multi_res_vd 2>&1 | tee outputs/risk_mvp/task_logs/3_multi_res_vlmdrop.log
```

### 4. 去掉几何特征的对比（消融）

每类只有 2–8 个训练物体，几何特征几乎等于物体编号，模型可能在"记物体"，而不是用触觉、VLM 和历史抓取。下面去掉几何特征各训练一次，和上面对应的设置对比：

```bash
.venv/bin/python risk_mvp/train_risk.py --data multi --residual --no-geometry --steps 3000 --res-l2 0.1 --out outputs/risk_mvp/risk_multi_res_nogeo 2>&1 | tee outputs/risk_mvp/task_logs/4_multi_res_nogeo.log
.venv/bin/python risk_mvp/train_risk.py --data multi --no-geometry --steps 4000 --out outputs/risk_mvp/risk_multi_nogeo 2>&1 | tee outputs/risk_mvp/task_logs/4_multi_nogeo.log
.venv/bin/python risk_mvp/train_risk.py --data soft --no-geometry --collect outputs/risk_mvp/soft_collect_d1 --steps 2000 --out outputs/risk_mvp/risk_soft_nogeo 2>&1 | tee outputs/risk_mvp/task_logs/4_soft_nogeo.log
```

## 上传（最后只运行这一次）

```bash
bash risk_mvp/share.sh outputs/risk_mvp/task_logs
```

## 我会看什么

- 每个设置的分类别表格（日志末尾的 `per group` 和 `error after n earlier grasps`）：哪个设置在四类上都不差于贝叶斯，并在某些类上更好。
- 第 4 步：去掉几何后，留出物体上的误差是变好（说明之前在记物体）还是变差。
- 注意：整体坚硬类的阈值误差意义不大。这些物体从来没被压坏，阈值远高于用过的力，误差自然很大。对它们主要看 NLL，也就是"在实际用的力下，预测的损坏概率是否接近 0"。
