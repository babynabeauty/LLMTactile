# 5090 当前任务（每次覆盖，只保留最新一份）

- 任务编号：2026-12-03-F
- 发布者：云端 Claude 会话（读取 `tmp_results/` 的结果）
- 执行者：5090 上的 agent（或你本人）

## 规则

1. 先 `git pull`，然后严格按顺序执行下面的步骤。
2. 每一步的输出都用 `tee` 写进日志。某一步失败时，**不要修改代码**：记下失败的步骤，继续执行其他步骤，最后照常上传。
3. 最后只运行一次"上传"那一步的命令（`share.sh` 每次都会覆盖 `tmp_results/`）。
4. 上传成功后告诉用户"任务 2026-12-03-F 已完成"。

## 目的

第一次用**四类物体一起**训练一个 CensorFormer，并在每类的留出物体上分别测试。这次只训练和评估，不跑仿真，总共约 10–20 分钟。

| 类别 | 训练物体 | 测试物体（留出） | 数据 |
|---|---|---|---|
| 局部损坏 | 草莓、桃子、柠檬 | 李子 | `outputs/risk_mvp/collect` |
| 整体易碎 | 纸杯 a、玻璃杯 | 纸杯 c | `outputs/risk_mvp/collect_v2` |
| 整体坚硬 | 网球、番茄汤罐头 | 泡沫块、鸡蛋 | `outputs/risk_mvp/collect_v2` |
| 可形变软物体 | SoftVTBench 8 个 | 软圆柱、pastry011 | `outputs/risk_mvp/soft_collect_d1` |

铁方块各种尝试都抓不起来，这次先不放进数据集。

每种设置都会和两个基线对比：
- **先验：** 只看 VLM / 类别给出的初始判断，不用任何抓取历史。
- **贝叶斯：** 先验加上对历史抓取的精确贝叶斯更新。

两种模型：
- **普通 CensorFormer：** 从零学习。上次在软物体上，10 次历史抓取后误差 0.12，而理想贝叶斯能到 0.012，说明数据太少，模型学不会推断规则。
- **残差 CensorFormer（`--residual`）：** 以贝叶斯后验为起点，只学习贝叶斯没考虑到的修正（比如触觉和物体外观）。

## 步骤

```bash
cd ~/Documents/ChatGPT/Shiqi/tactile-genesis
git pull --no-rebase --no-edit github main
mkdir -p outputs/risk_mvp/task_logs && rm -f outputs/risk_mvp/task_logs/*
```

### 1. 只用软物体：残差模型

```bash
.venv/bin/python risk_mvp/train_risk.py --data soft --residual --steps 2000 --out outputs/risk_mvp/risk_soft_res 2>&1 | tee outputs/risk_mvp/task_logs/1_soft_residual.log
```

### 2. 四类一起：普通模型和残差模型

```bash
.venv/bin/python risk_mvp/train_risk.py --data multi --steps 4000 --out outputs/risk_mvp/risk_multi 2>&1 | tee outputs/risk_mvp/task_logs/2_multi.log
.venv/bin/python risk_mvp/train_risk.py --data multi --residual --steps 4000 --out outputs/risk_mvp/risk_multi_res 2>&1 | tee outputs/risk_mvp/task_logs/2_multi_residual.log
```

## 上传（最后只运行这一次）

```bash
P=outputs/risk_mvp
bash risk_mvp/share.sh $P/task_logs $(ls $P/risk_soft_res/report.json $P/risk_multi/report.json $P/risk_multi_res/report.json $P/risk_multi_res/compare.png 2>/dev/null)
```

注意：三个 `report.json` 同名，会放进 `tmp_results` 里各自父目录名对应的文件夹（`risk_soft_res/`、`risk_multi/`、`risk_multi_res/`），不会互相覆盖。

## 我会看什么

- 每一类上，模型的阈值误差和 NLL 是否优于先验和贝叶斯。
- 历史抓取从 0 到 9 次，各类的误差曲线。
- 残差模型是否至少不差于贝叶斯，并在 0 次历史时借助触觉和 VLM 优于先验。
