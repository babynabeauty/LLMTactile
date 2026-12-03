# 5090 当前任务（每次覆盖，只保留最新一份）

- 任务编号：2026-12-03-E
- 发布者：云端 Claude 会话（读取 `tmp_results/` 的结果）
- 执行者：5090 上的 agent（或你本人）

## 规则

1. 先 `git pull`，然后严格按顺序执行下面的步骤。
2. 每一步的输出都用 `tee` 写进日志。某一步失败时，**不要修改代码**：记下失败的步骤，跳过依赖它的步骤，继续执行其他步骤，最后照常上传。
3. 删除目录用 Python 的 `shutil.rmtree`。
4. 最后只运行一次"上传"那一步的命令（`share.sh` 每次都会覆盖 `tmp_results/`）。
5. 上传成功后告诉用户"任务 2026-12-03-E 已完成"。

## 目的

1. **信念模型改用对数刻度的力轴。** 原来的力轴是 0–10 N 均匀刻度，装不下新的阈值范围（纸杯约 0.4 N，铁块和罐头 30–80 N）。改成 0.1–100 N 的对数刻度后，用软物体数据重新训练。离线计算的理想贝叶斯更新在这份数据上能做到误差 0.012（10 次历史抓取后），这次看模型能接近多少。
2. **网球、泡沫块的阈值调高。** 原来 5–10 N 时，采集中约 60% 的抓取"压坏"了它们，不像坚硬物体。现在改为 15–40 N，需要重新采集。
3. **纸杯 d 换成纸杯 c。** 纸杯 d（71 mm）抓不稳：姿态搜索只有 3/45 成功，采集时 83% 掉落。换成 65 mm 的 YCB 杯子 `065-c` 并贴上纸质贴图。
4. **铁方块减到 200 g。** 330 g 时即使握力 12/6/6 N 也在每个姿态下滑掉。
5. **采集：** 纸杯 c、网球、泡沫块、铁方块。结果并入 `collect_v2`，之前采好的纸杯 a、玻璃杯、鸡蛋、罐头会保留。

## 步骤

```bash
cd ~/Documents/ChatGPT/Shiqi/tactile-genesis
git pull --no-rebase --no-edit github main
mkdir -p outputs/risk_mvp/task_logs && rm -f outputs/risk_mvp/task_logs/*
```

### 1. 软物体信念模型重新训练（对数力轴，2 分钟内）

```bash
for S in 800 2000; do .venv/bin/python risk_mvp/train_risk.py --data soft --collect outputs/risk_mvp/soft_collect_d1 --steps $S --out outputs/risk_mvp/risk_soft_s$S 2>&1 | tee outputs/risk_mvp/task_logs/1_train_soft_s$S.log; done
```

### 2. 纸杯 c：生成（会下载 YCB 的 065-c），姿态搜索

```bash
.venv/bin/python risk_mvp/objects.py download 2>&1 | tee outputs/risk_mvp/task_logs/2_objects.log
.venv/bin/python risk_mvp/pregrasp_search.py --objects paper_cup_c --out outputs/risk_mvp/pregrasp_v2 2>&1 | tee outputs/risk_mvp/task_logs/2_search_cup_c.log
```

### 3. 铁方块（200 g）重新搜索

```bash
.venv/bin/python risk_mvp/pregrasp_search.py --objects iron_cube --target 8 4 4 --out outputs/risk_mvp/pregrasp_v2 2>&1 | tee outputs/risk_mvp/task_logs/3_search_iron.log
```

### 4. 快照、渲染、Astra 标注

```bash
.venv/bin/python risk_mvp/snapshot.py --search outputs/risk_mvp/pregrasp_v2 --out outputs/risk_mvp/snapshots --objects paper_cup_c iron_cube 2>&1 | tee outputs/risk_mvp/task_logs/4_snapshot.log
.venv/bin/python risk_mvp/appearance.py --objects paper_cup_c iron_cube 2>&1 | tee outputs/risk_mvp/task_logs/4_appearance.log
.venv/bin/python risk_mvp/vlm_query.py --images outputs/risk_mvp/appearance --out outputs/risk_mvp/vlm_cues 2>&1 | tee outputs/risk_mvp/task_logs/4_vlm.log
```

### 5. 采集（约 20–30 分钟）

```bash
.venv/bin/python risk_mvp/collect.py --objects paper_cup_c 056_tennis_ball 061_foam_brick iron_cube --instances 30 --out outputs/risk_mvp/collect_v2 2>&1 | tee outputs/risk_mvp/task_logs/5_collect.log
```

## 上传（最后只运行这一次）

```bash
P=outputs/risk_mvp
bash risk_mvp/share.sh $P/task_logs $P/risk_soft_s2000/report.json $P/risk_soft_s2000/compare.png $P/pregrasp_v2/summary.json \
  $(ls $P/pregrasp_v2/paper_cup_c_best_frames.png $P/pregrasp_v2/iron_cube_best_frames.png $P/appearance/paper_cup_c_plain.png 2>/dev/null) \
  $P/snapshots/summary.json $P/vlm_cues/labels.json $P/collect_v2/summary.json $(ls $P/collect_v2/collect_summary.png 2>/dev/null)
```

某个文件不存在（对应的步骤失败了）时，`share.sh` 会报 `no such file or dir` 并停止。这时把那一项从命令里删掉，再运行一次。

## 我会看什么

- 第 1 步：对数力轴下，留出软物体的误差能否接近理想贝叶斯更新（10 次历史抓取后 0.012）。
- 第 2–4 步：纸杯 c 和 200 g 的铁方块能否稳定抓起。
- 第 5 步：网球、泡沫块的损坏率应降到很低；铁方块的风险应主要是掉落。
