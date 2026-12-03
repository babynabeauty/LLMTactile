# 5090 当前任务（每次覆盖，只保留最新一份）

- 任务编号：2026-12-03-B
- 发布者：云端 Claude 会话（读取 `tmp_results/` 的结果）
- 执行者：5090 上的 agent（或你本人）

## 规则

1. 先 `git pull`，然后严格按顺序执行下面的步骤。
2. 每一步的输出都用 `tee` 写进日志。某一步失败时，**不要修改代码**：记下失败的步骤，跳过依赖它的步骤，继续执行其他步骤，最后照常上传。
3. 最后只运行一次"上传"那一步的命令（`share.sh` 每次都会覆盖 `tmp_results/`）。
4. 上传成功后告诉用户"任务 2026-12-03-B 已完成"。

## 目的

任务 A 的结果里发现了这些问题：

1. 玻璃方块和铁方块的网格有一半面朝里，渲染时只看得到两个面，碰撞也是坏的，所以拇指直接穿过去，抓不到。已修复，需要重新生成。
2. 鸡蛋原来是竖着生成的，放到桌上就倒了，抓取位置因此对不上。现在改为横躺生成（长轴沿 y 方向），需要重新生成。
3. 罐头 45 个姿态里只有 1 个成功，快照时复现失败。这次扩大搜索范围：手更低，握力更大。
4. 软物体信念模型明显过拟合：训练损失降到 0.15，留出物体上的 NLL 是 1.16，反而比先验（1.11）差。这次用更少的训练步数各训练一次，看能不能缓解。

## 步骤

```bash
cd ~/Documents/ChatGPT/Shiqi/tactile-genesis
git pull --no-rebase --no-edit github main
rm -rf outputs/risk_mvp/task_logs && mkdir -p outputs/risk_mvp/task_logs
```

### 1. 重新生成玻璃方块、铁方块、鸡蛋（几秒）

已经存在的资产不会被覆盖，所以要先删掉旧的再生成。

```bash
rm -rf risk_mvp/assets/ycb/glass_cube risk_mvp/assets/ycb/iron_cube risk_mvp/assets/ycb/egg
.venv/bin/python risk_mvp/objects.py download 2>&1 | tee outputs/risk_mvp/task_logs/1_objects.log
```

### 2. 抓取姿态搜索（每个物体几分钟）

```bash
.venv/bin/python risk_mvp/pregrasp_search.py --objects glass_cube egg --out outputs/risk_mvp/pregrasp_v2 2>&1 | tee outputs/risk_mvp/task_logs/2_search_light.log
```

```bash
.venv/bin/python risk_mvp/pregrasp_search.py --objects iron_cube --target 8 4 4 --out outputs/risk_mvp/pregrasp_v2 2>&1 | tee outputs/risk_mvp/task_logs/2_search_iron.log
```

罐头：手往下多搜两档（dz 到 −45 mm），握力加到拇指 10 N、食指和中指各 5 N。

```bash
.venv/bin/python risk_mvp/pregrasp_search.py --objects 005_tomato_soup_can --target 10 5 5 --dz -45 -30 -15 0 --out outputs/risk_mvp/pregrasp_v2 2>&1 | tee outputs/risk_mvp/task_logs/2_search_can.log
```

### 3. 抓取快照

```bash
.venv/bin/python risk_mvp/snapshot.py --search outputs/risk_mvp/pregrasp_v2 --out outputs/risk_mvp/snapshots --objects glass_cube egg iron_cube 005_tomato_soup_can 2>&1 | tee outputs/risk_mvp/task_logs/3_snapshot.log
```

### 4. 重新渲染这 4 个物体给 Astra 看的图

```bash
.venv/bin/python risk_mvp/appearance.py --objects glass_cube egg iron_cube 005_tomato_soup_can 2>&1 | tee outputs/risk_mvp/task_logs/4_appearance.log
```

### 5. Astra 标注

图片重新渲染过的物体会被重新提问，其余物体复用之前的回答。

```bash
.venv/bin/python risk_mvp/vlm_query.py --images outputs/risk_mvp/appearance --out outputs/risk_mvp/vlm_cues 2>&1 | tee outputs/risk_mvp/task_logs/5_vlm.log
```

### 6. 软物体信念模型：训练步数对比（每次 1 分钟内）

```bash
for S in 300 800 2000; do .venv/bin/python risk_mvp/train_risk.py --data soft --collect outputs/risk_mvp/soft_collect_d1 --steps $S --out outputs/risk_mvp/risk_soft_s$S 2>&1 | tee outputs/risk_mvp/task_logs/6_train_soft_s$S.log; done
```

## 上传（最后只运行这一次）

```bash
P=outputs/risk_mvp; N="glass_cube egg iron_cube 005_tomato_soup_can"
bash risk_mvp/share.sh $P/task_logs $P/risk_soft_s300/report.json $P/pregrasp_v2/summary.json \
  $(for o in $N; do ls $P/pregrasp_v2/${o}_grid.png $P/pregrasp_v2/${o}_best_frames.png $P/appearance/${o}_plain.png 2>/dev/null; done) \
  $P/snapshots/summary.json $P/snapshots/overview.png $P/vlm_cues/labels.json $P/vlm_cues/vlm_labels.png
```

某个文件不存在（对应的步骤失败了）时，`share.sh` 会报 `no such file or dir` 并停止。这时把那一项从命令里删掉，再运行一次。

## 我会看什么

- 第 2、3 步：玻璃方块、鸡蛋、铁方块、罐头是否都有成功的抓取姿态，快照能否复现。
- 第 4、5 步：方块是否六个面都正常显示；Astra 对玻璃方块和鸡蛋的判断（上次把两者都判为 strong）。
- 第 6 步：三种训练步数下，模型在留出软物体上的误差和 NLL，是否有一个设置优于先验。
