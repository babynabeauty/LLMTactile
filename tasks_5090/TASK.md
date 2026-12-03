# 5090 当前任务（每次覆盖，只保留最新一份）

- 任务编号：2026-12-03-D
- 发布者：云端 Claude 会话（读取 `tmp_results/` 的结果）
- 执行者：5090 上的 agent（或你本人）

## 规则

1. 先 `git pull`，然后严格按顺序执行下面的步骤。
2. 每一步的输出都用 `tee` 写进日志。某一步失败时，**不要修改代码**：记下失败的步骤，跳过依赖它的步骤，继续执行其他步骤，最后照常上传。
3. 删除目录用 Python 的 `shutil.rmtree`。
4. 最后只运行一次"上传"那一步的命令（`share.sh` 每次都会覆盖 `tmp_results/`）。
5. 上传成功后告诉用户"任务 2026-12-03-D 已完成"。

## 目的

1. **软物体阈值整体上调。** 控制器加力时会冲过目标值，拇指持续峰值平均是目标的 1.26 倍，所以原来的阈值（中位数 5.5 N）让 71% 的抓取都"压坏"了。阈值中位数改为 7 N，重新生成标签（不重新仿真）后训练。
2. **薄壁玻璃杯（新物体）。** 下载 YCB 的 `065-b_cups`，换上玻璃贴图，然后走一遍：姿态搜索 → 快照 → 渲染 → Astra 标注。
3. **铁方块再试一次。** 330 g 的方块用 8/4/4 N 握力时，在保持阶段会滑掉，这次加大到 12/6/6 N。
4. **刚体物体按新设定采集（主要工作）。** 整体易碎和整体坚硬两类只生成"无局部薄弱处"的实例：
   - 整体易碎：纸杯 a、纸杯 d、玻璃杯；
   - 整体坚硬：网球、泡沫块、鸡蛋（阈值已改为接近真实的 20–45 N）、番茄汤罐头、铁方块。

   每个物体 30 个实例 × 10 次抓取。玻璃杯和铁方块如果第 2、3 步没成功，采集脚本会自动跳过它们。局部损坏类（水果）沿用已有数据，不用重采。

## 步骤

```bash
cd ~/Documents/ChatGPT/Shiqi/tactile-genesis
git pull --no-rebase --no-edit github main
mkdir -p outputs/risk_mvp/task_logs && rm -f outputs/risk_mvp/task_logs/*
```

### 1. 软物体：阈值上调后重新生成标签并训练（2 分钟内）

```bash
.venv/bin/python risk_mvp/soft_collect.py --n 40 --out outputs/risk_mvp/soft_collect_d1 2>&1 | tee outputs/risk_mvp/task_logs/1_relabel.log
for S in 800 2000; do .venv/bin/python risk_mvp/train_risk.py --data soft --collect outputs/risk_mvp/soft_collect_d1 --steps $S --out outputs/risk_mvp/risk_soft_s$S 2>&1 | tee outputs/risk_mvp/task_logs/1_train_soft_s$S.log; done
```

### 2. 玻璃杯：生成、姿态搜索、快照、渲染（约 10 分钟）

```bash
.venv/bin/python risk_mvp/objects.py download 2>&1 | tee outputs/risk_mvp/task_logs/2_objects.log
.venv/bin/python risk_mvp/pregrasp_search.py --objects glass_cup --out outputs/risk_mvp/pregrasp_v2 2>&1 | tee outputs/risk_mvp/task_logs/2_search_glass_cup.log
```

### 3. 铁方块：更大握力重新搜索

```bash
.venv/bin/python risk_mvp/pregrasp_search.py --objects iron_cube --target 12 6 6 --out outputs/risk_mvp/pregrasp_v2 2>&1 | tee outputs/risk_mvp/task_logs/3_search_iron.log
```

### 4. 快照、渲染、Astra 标注（玻璃杯和铁方块）

```bash
.venv/bin/python risk_mvp/snapshot.py --search outputs/risk_mvp/pregrasp_v2 --out outputs/risk_mvp/snapshots --objects glass_cup iron_cube 2>&1 | tee outputs/risk_mvp/task_logs/4_snapshot.log
.venv/bin/python risk_mvp/appearance.py --objects glass_cup iron_cube 2>&1 | tee outputs/risk_mvp/task_logs/4_appearance.log
.venv/bin/python risk_mvp/vlm_query.py --images outputs/risk_mvp/appearance --out outputs/risk_mvp/vlm_cues 2>&1 | tee outputs/risk_mvp/task_logs/4_vlm.log
```

### 5. 刚体采集：整体易碎和整体坚硬两类（约 30–60 分钟）

```bash
.venv/bin/python risk_mvp/collect.py --objects paper_cup_a paper_cup_d glass_cup 056_tennis_ball 061_foam_brick egg 005_tomato_soup_can iron_cube --instances 30 --out outputs/risk_mvp/collect_v2 2>&1 | tee outputs/risk_mvp/task_logs/5_collect.log
```

## 上传（最后只运行这一次）

```bash
P=outputs/risk_mvp
bash risk_mvp/share.sh $P/task_logs $P/soft_collect_d1/summary.txt $P/soft_collect_d1/soft_collect.png $P/risk_soft_s2000/report.json $P/risk_soft_s2000/compare.png \
  $P/pregrasp_v2/summary.json $(ls $P/pregrasp_v2/glass_cup_grid.png $P/pregrasp_v2/glass_cup_best_frames.png $P/pregrasp_v2/iron_cube_best_frames.png $P/appearance/glass_cup_plain.png 2>/dev/null) \
  $P/snapshots/summary.json $P/vlm_cues/labels.json $P/collect_v2/summary.json $(ls $P/collect_v2/collect_summary.png 2>/dev/null)
```

某个文件不存在（对应的步骤失败了）时，`share.sh` 会报 `no such file or dir` 并停止。这时把那一项从命令里删掉，再运行一次。

## 我会看什么

- 第 1 步：阈值上调后安全成功的比例，以及模型在留出软物体上的表现是否仍然好（上次 10 次历史抓取后误差 0.03）。
- 第 2–4 步：玻璃杯能否抓起；Astra 是否认出玻璃杯并判为易碎；铁方块用更大握力能否抓稳。
- 第 5 步：每个物体的损坏率和掉落率。易碎类应该常损坏，坚硬类应该很少损坏、更多是掉落。
