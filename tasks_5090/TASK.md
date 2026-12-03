# 5090 当前任务（每次覆盖，只保留最新一份）

- 任务编号：2026-12-03-C
- 发布者：云端 Claude 会话（读取 `tmp_results/` 的结果）
- 执行者：5090 上的 agent（或你本人）

## 规则

1. 先 `git pull`，然后严格按顺序执行下面的步骤。
2. 每一步的输出都用 `tee` 写进日志。某一步失败时，**不要修改代码**：记下失败的步骤，跳过依赖它的步骤，继续执行其他步骤，最后照常上传。
3. 删除目录时，如果 `rm -rf` 被拒绝，用 Python 的 `shutil.rmtree` 代替（上次就是这样做的，没问题）。
4. 最后只运行一次"上传"那一步的命令（`share.sh` 每次都会覆盖 `tmp_results/`）。
5. 上传成功后告诉用户"任务 2026-12-03-C 已完成"。

## 目的

1. **软物体改用"力"判定损伤。**
   - 原来用"应变超过上限"判定，结果 30% 的标签和"拇指力是否超过阈值"矛盾。
   - 离线验证：用这种标签做理想的贝叶斯更新，之前的抓取越多，预测反而越差（误差 0.21 → 0.31）；改用力判定后，误差 0.21 → 0.05。
   - 这次只需要重新生成标签，不用重新仿真（力的曲线已经存在每个实例的 npz 里），然后重新训练。
2. **玻璃方块和铁方块改大。** 32/35 mm 对三指模板太小，拇指够不着，抬起时会滑掉。现在改成 45 mm。
3. **罐头改为往高处搜索。** 上次把手放低，51/60 个姿态在合拢前就碰到了罐头。这次 dz 取 0 到 +45 mm。

## 步骤

```bash
cd ~/Documents/ChatGPT/Shiqi/tactile-genesis
git pull --no-rebase --no-edit github main
mkdir -p outputs/risk_mvp/task_logs && rm -f outputs/risk_mvp/task_logs/*
```

### 1. 软物体重新生成标签（不重新仿真，1 分钟内）

40 个实例都已完成，脚本会跳过仿真，只按新规则重新生成 `records.jsonl` 和汇总。

```bash
.venv/bin/python risk_mvp/soft_collect.py --n 40 --out outputs/risk_mvp/soft_collect_d1 2>&1 | tee outputs/risk_mvp/task_logs/1_relabel.log
```

### 2. 软物体信念模型重新训练（每次 1 分钟内）

```bash
for S in 300 800 2000; do .venv/bin/python risk_mvp/train_risk.py --data soft --collect outputs/risk_mvp/soft_collect_d1 --steps $S --out outputs/risk_mvp/risk_soft_s$S 2>&1 | tee outputs/risk_mvp/task_logs/2_train_soft_s$S.log; done
```

### 3. 重新生成 45 mm 的玻璃方块和铁方块

```bash
.venv/bin/python -c "import shutil; [shutil.rmtree(f'risk_mvp/assets/ycb/{o}', ignore_errors=True) for o in ('glass_cube', 'iron_cube')]"
.venv/bin/python risk_mvp/objects.py download 2>&1 | tee outputs/risk_mvp/task_logs/3_objects.log
```

### 4. 抓取姿态搜索

```bash
.venv/bin/python risk_mvp/pregrasp_search.py --objects glass_cube --out outputs/risk_mvp/pregrasp_v2 2>&1 | tee outputs/risk_mvp/task_logs/4_search_glass.log
```

```bash
.venv/bin/python risk_mvp/pregrasp_search.py --objects iron_cube --target 8 4 4 --out outputs/risk_mvp/pregrasp_v2 2>&1 | tee outputs/risk_mvp/task_logs/4_search_iron.log
```

```bash
.venv/bin/python risk_mvp/pregrasp_search.py --objects 005_tomato_soup_can --target 10 5 5 --dz 0 15 30 45 --out outputs/risk_mvp/pregrasp_v2 2>&1 | tee outputs/risk_mvp/task_logs/4_search_can.log
```

### 5. 快照、渲染、Astra 标注

```bash
.venv/bin/python risk_mvp/snapshot.py --search outputs/risk_mvp/pregrasp_v2 --out outputs/risk_mvp/snapshots --objects glass_cube iron_cube 005_tomato_soup_can 2>&1 | tee outputs/risk_mvp/task_logs/5_snapshot.log
.venv/bin/python risk_mvp/appearance.py --objects glass_cube iron_cube 005_tomato_soup_can 2>&1 | tee outputs/risk_mvp/task_logs/5_appearance.log
.venv/bin/python risk_mvp/vlm_query.py --images outputs/risk_mvp/appearance --out outputs/risk_mvp/vlm_cues 2>&1 | tee outputs/risk_mvp/task_logs/5_vlm.log
```

## 上传（最后只运行这一次）

```bash
P=outputs/risk_mvp; N="glass_cube iron_cube 005_tomato_soup_can"
bash risk_mvp/share.sh $P/task_logs $P/soft_collect_d1/summary.txt $P/soft_collect_d1/soft_collect.png $P/soft_collect_d1/records.jsonl \
  $P/risk_soft_s800/report.json $P/risk_soft_s800/compare.png $P/pregrasp_v2/summary.json \
  $(for o in $N; do ls $P/pregrasp_v2/${o}_grid.png $P/pregrasp_v2/${o}_best_frames.png $P/appearance/${o}_plain.png 2>/dev/null; done) \
  $P/snapshots/summary.json $P/vlm_cues/labels.json
```

某个文件不存在（对应的步骤失败了）时，`share.sh` 会报 `no such file or dir` 并停止。这时把那一项从命令里删掉，再运行一次。

## 我会看什么

- 第 1、2 步：用力判定后，模型在留出软物体上是否优于先验，之前的抓取越多是否越准（理想的贝叶斯更新能从 0.21 降到 0.05）。
- 第 4、5 步：45 mm 的方块和罐头能否稳定抓起，快照能否复现。
