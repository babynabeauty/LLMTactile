# 5090 当前任务（每次覆盖，只保留最新一份）

- 任务编号：2026-12-04-M（取代 L；L 如果还没跑就不用跑了）
- 发布者：云端 Claude 会话（读取 `tmp_results/` 的结果）
- 执行者：5090 上的 agent（或你本人）

## 规则

1. 先 `git pull`，然后严格按顺序执行下面的步骤。
2. 每一步的输出都用 `tee` 写进日志。某一步失败时，**不要修改代码**：记下失败的步骤，跳过依赖它的步骤，继续执行其他步骤，最后照常上传。
3. 删除目录用 Python 的 `shutil.rmtree`。
4. 最后只运行一次"上传"那一步的命令（`share.sh` 每次都会覆盖 `tmp_results/`）。
5. 上传成功后告诉用户"任务 2026-12-04-M 已完成"。

## 目的

按用户的要求更新外观和物体：

1. **软物体用 SoftVTBench 自己的外观。** 贴图是从 SoftVTBench 演示视频的手眼相机画面里截出来的（`configs/v1/softvt_textures/`，已在仓库里）。注意：SoftVTBench 渲染出来的"奶油色立方体"和长方体其实是绿色，"棕褐色圆柱"是蓝色，"巧克力面包"是青色，以它们的实际外观为准。
2. **整体易碎类换物体：**
   - 纸杯：程序生成的真实纸杯外形（锥形杯身、卷边杯口、白色纸板、咖啡色印花带、侧面接缝），替代原来像花盆的纸杯 a。
   - 玻璃杯：程序生成的玻璃直身杯（厚底薄壁），渲染时半透明（不透明度 0.25），替代原来不像玻璃的 YCB 杯子贴图版。
   - 豆腐块：55×52×35 mm，90 g，阈值 0.5–2 N，替代纸杯 c，作为易碎类的测试物体。
3. 新物体走完整流程：姿态搜索 → 快照 → 渲染 → Astra 标注 → 采集。
4. 软物体用新外观重新渲染，带"软物体"提示问 Astra。
5. 四类模型重新训练。

**第 3 步的 Astra 标注和第 4 步都需要 codex 能联网**（上次失败的原因）。第 0 步会先测试。

## 步骤

```bash
cd ~/Documents/ChatGPT/Shiqi/tactile-genesis
git pull --no-rebase --no-edit github main
mkdir -p outputs/risk_mvp/task_logs && rm -f outputs/risk_mvp/task_logs/*
```

### 0. 测试 codex 能否联网

```bash
codex exec --skip-git-repo-check "Reply with the single word: ok" 2>&1 | tail -5 | tee outputs/risk_mvp/task_logs/0_codex_check.log
```

不通的话照常继续。不依赖 Astra 的步骤（1、2、第 4 步的渲染）仍然要做；依赖 Astra 的步骤（3 的 Astra 标注、5、6、7）跳过；最后上传并告诉用户 codex 连不上。

### 1. 生成新物体（玻璃杯的旧资产要先删掉）

```bash
.venv/bin/python -c "import shutil; shutil.rmtree('risk_mvp/assets/ycb/glass_cup', ignore_errors=True)"
.venv/bin/python risk_mvp/objects.py download 2>&1 | tee outputs/risk_mvp/task_logs/1_objects.log
```

### 2. 姿态搜索（每个物体几分钟）

```bash
.venv/bin/python risk_mvp/pregrasp_search.py --objects paper_cup glass_cup tofu --out outputs/risk_mvp/pregrasp_v2 2>&1 | tee outputs/risk_mvp/task_logs/2_search.log
```

### 3. 快照、渲染、Astra 标注（刚体新物体）

```bash
.venv/bin/python risk_mvp/snapshot.py --search outputs/risk_mvp/pregrasp_v2 --out outputs/risk_mvp/snapshots --objects paper_cup glass_cup tofu 2>&1 | tee outputs/risk_mvp/task_logs/3_snapshot.log
.venv/bin/python risk_mvp/appearance.py --objects paper_cup glass_cup tofu 2>&1 | tee outputs/risk_mvp/task_logs/3_appearance.log
.venv/bin/python risk_mvp/vlm_query.py --images outputs/risk_mvp/appearance --out outputs/risk_mvp/vlm_cues 2>&1 | tee outputs/risk_mvp/task_logs/3_vlm.log
```

### 4. 软物体：新外观重新渲染，带提示问 Astra

```bash
.venv/bin/python risk_mvp/soft_appearance.py --out outputs/risk_mvp/soft_appearance 2>&1 | tee outputs/risk_mvp/task_logs/4_soft_appearance.log
.venv/bin/python risk_mvp/vlm_query.py --images outputs/risk_mvp/soft_appearance --out outputs/risk_mvp/vlm_soft --hints configs/v1/softvt_vlm_hints.json 2>&1 | tee outputs/risk_mvp/task_logs/4_vlm_soft.log
```

### 5. 采集新易碎物体（约 15 分钟；需要第 3 步的 Astra 标注）

```bash
.venv/bin/python risk_mvp/collect.py --objects paper_cup glass_cup tofu --instances 30 --out outputs/risk_mvp/collect_v2 2>&1 | tee outputs/risk_mvp/task_logs/5_collect.log
```

### 6. 四类模型重新训练（3 个种子）

```bash
for SEED in 0 1 2; do .venv/bin/python risk_mvp/train_risk.py --data multi --no-geometry --steps 4000 --seed $SEED --out outputs/risk_mvp/risk_multi_nogeo_seed$SEED 2>&1 | tee outputs/risk_mvp/task_logs/6_multi_nogeo_seed$SEED.log; done
```

## 上传（最后只运行这一次）

```bash
P=outputs/risk_mvp
bash risk_mvp/share.sh $P/task_logs $(ls $P/pregrasp_v2/summary.json $P/appearance/paper_cup_plain.png $P/appearance/glass_cup_plain.png $P/appearance/tofu_plain.png $P/snapshots/summary.json $P/vlm_cues/labels.json $P/soft_appearance/sheet.png $P/vlm_soft/labels.json $P/collect_v2/summary.json 2>/dev/null)
```

## 我会看什么

- 新易碎物体能否抓起（第 2、3 步），Astra 对纸杯、玻璃杯、豆腐和 10 个软物体的判断。
- 采集中新易碎物体的损坏率和掉落率。
- 重新训练后各类的结果，尤其是有了 Astra 先验的可形变类。
