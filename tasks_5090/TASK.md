# 5090 当前任务（每次覆盖，只保留最新一份）

- 任务编号：2026-12-04-K（取代 J；J 如果还没跑就不用跑了，这次的训练会顺带给出正确的曲线）
- 发布者：云端 Claude 会话（读取 `tmp_results/` 的结果）
- 执行者：5090 上的 agent（或你本人）

## 规则

1. 先 `git pull`，然后严格按顺序执行下面的步骤。
2. 每一步的输出都用 `tee` 写进日志。某一步失败时，**不要修改代码**：记下失败的步骤，继续执行其他步骤，最后照常上传。
3. 最后只运行一次"上传"那一步的命令（`share.sh` 每次都会覆盖 `tmp_results/`）。
4. 上传成功后告诉用户"任务 2026-12-04-K 已完成"。

## 目的

可形变软物体目前没有任何外观线索：仿真里渲染出来是纯白色，也从没问过 Astra，所以 CensorFormer 在这一类上只能靠触觉和历史抓取，输给了贝叶斯。这次：

1. **给 10 个软物体加外观。** 按 SoftVTBench 的物体名生成贴图：红色橡胶球、奶油色泡沫块、棕褐色泡沫圆柱、金黄面包皮、白色漩涡、熊猫脸、巧克力、黄色千层、橙色南瓜棱纹。用和仿真相同的几何渲染四视角图。整个物体算作一个区域（编号 0）。
2. **问 Astra，并在提示词里告诉它这是软物体。** 提示里加一句"已知：这是柔软、可变形的物体（橡胶 / 泡沫 / 面包糕点），手指一压会明显变形；损坏指被永久压扁、撕裂"，见 `configs/v1/softvt_vlm_hints.json`。
3. **用 Astra 的回答重新训练。** 软物体的区域卡片、贝叶斯先验和类别先验都改用 Astra 的判断，和刚体物体一致。四类无几何模型，3 个种子。

预计 20–30 分钟，主要花在 Astra 调用上：10 个物体 × 3 次重复。

## 步骤

```bash
cd ~/Documents/ChatGPT/Shiqi/tactile-genesis
git pull --no-rebase --no-edit github main
mkdir -p outputs/risk_mvp/task_logs && rm -f outputs/risk_mvp/task_logs/*
```

### 1. 软物体外观：贴图并渲染四视角图

```bash
.venv/bin/python risk_mvp/soft_appearance.py --out outputs/risk_mvp/soft_appearance 2>&1 | tee outputs/risk_mvp/task_logs/1_soft_appearance.log
```

### 2. Astra 标注（带"软物体"提示）

```bash
.venv/bin/python risk_mvp/vlm_query.py --images outputs/risk_mvp/soft_appearance --out outputs/risk_mvp/vlm_soft --hints configs/v1/softvt_vlm_hints.json 2>&1 | tee outputs/risk_mvp/task_logs/2_vlm_soft.log
```

### 3. 重新训练（软物体现在有 Astra 先验）

```bash
for SEED in 0 1 2; do .venv/bin/python risk_mvp/train_risk.py --data multi --no-geometry --steps 4000 --seed $SEED --out outputs/risk_mvp/risk_multi_nogeo_vlm_seed$SEED 2>&1 | tee outputs/risk_mvp/task_logs/3_multi_nogeo_seed$SEED.log; done
.venv/bin/python risk_mvp/train_risk.py --data soft --no-geometry --collect outputs/risk_mvp/soft_collect_d1 --steps 2000 --out outputs/risk_mvp/risk_soft_nogeo_vlm 2>&1 | tee outputs/risk_mvp/task_logs/3_soft_nogeo.log
```

## 上传（最后只运行这一次）

```bash
P=outputs/risk_mvp
bash risk_mvp/share.sh $P/task_logs $(ls $P/soft_appearance/sheet.png $P/vlm_soft/labels.json $P/vlm_soft/vlm_labels.png 2>/dev/null)
```

## 我会看什么

- `sheet.png`：10 个软物体的外观是否像对应的东西。
- `labels.json`：Astra 对每个软物体的判断（材料、强弱、力范围）。
- 训练日志末尾的分类别表格：可形变类有了 Astra 先验后，CensorFormer 和贝叶斯分别如何变化；以及各类误差随历史抓取卡片数（0 / 1 / 4 / 10）的变化。
