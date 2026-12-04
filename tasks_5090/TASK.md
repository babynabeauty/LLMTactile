# 5090 当前任务（每次覆盖，只保留最新一份）

- 任务编号：2026-12-04-O（取代 N；N 如果还没跑就不用跑了）
- 发布者：云端 Claude 会话（读取 `tmp_results/` 的结果）
- 执行者：5090 上的 agent（或你本人）

## 规则

1. 先 `git pull`，然后严格按顺序执行下面的步骤。
2. 每一步的输出都用 `tee` 写进日志。某一步失败时，**不要修改代码**：记下失败的步骤，跳过依赖它的步骤，继续执行其他步骤，最后照常上传。
3. 删除目录用 Python 的 `shutil.rmtree`。
4. 最后只运行一次"上传"那一步的命令（`share.sh` 每次都会覆盖 `tmp_results/`）。
5. 上传成功后告诉用户"任务 2026-12-04-O 已完成"。

## 目的

按用户确认的物体集（见 `docs_figs/all_objects.png`）重建数据集并训练。预计 4–5 小时。

| 类别 | 训练物体 | 测试物体 |
|---|---|---|
| 局部损坏 | 草莓、桃子、柠檬 | 李子 |
| 整体易碎 | 纸杯、玻璃杯、陶瓷茶杯 | 灯泡 |
| 整体坚硬 | 网球、番茄汤罐头 | 泡沫块、鸡蛋 |
| 可形变（FEM） | 肉桂卷、编织面包、凯撒面包、硬皮圆面包 | 芝麻面包圈 |

- 纸杯、玻璃杯、茶杯、灯泡、鸡蛋和 5 个面包都来自 Objaverse（CC-BY），已转换好放在 `configs/v1/objaverse_assets/`（作者和许可见 `credits.json`），不需要下载。
- 面包的 FEM 形状来自它们的网格，材料取自 SoftVTBench 的糕点参数。给 Astra 看的图用原始模型和贴图渲染。
- 依赖 Astra 的步骤需要 codex 能联网，第 0 步会先测试。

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

不通的话：不依赖 Astra 的步骤（1、2、3 的前两条、5、6 的第一条）照做，其余跳过，最后上传并告诉用户 codex 连不上。

### 1. 安装新的刚体物体（先删掉旧资产）

```bash
.venv/bin/python -c "import shutil; [shutil.rmtree(f'risk_mvp/assets/ycb/{o}', ignore_errors=True) for o in ('paper_cup', 'glass_cup', 'teacup', 'lightbulb', 'egg')]"
.venv/bin/python risk_mvp/objects.py download 2>&1 | tee outputs/risk_mvp/task_logs/1_objects.log
```

### 2. 刚体姿态搜索

```bash
.venv/bin/python risk_mvp/pregrasp_search.py --objects paper_cup glass_cup teacup lightbulb egg --out outputs/risk_mvp/pregrasp_v2 2>&1 | tee outputs/risk_mvp/task_logs/2_search.log
```

### 3. 快照、渲染、Astra 标注（刚体）

```bash
.venv/bin/python risk_mvp/snapshot.py --search outputs/risk_mvp/pregrasp_v2 --out outputs/risk_mvp/snapshots --objects paper_cup glass_cup teacup lightbulb egg 2>&1 | tee outputs/risk_mvp/task_logs/3_snapshot.log
.venv/bin/python risk_mvp/appearance.py --objects paper_cup glass_cup teacup lightbulb egg 2>&1 | tee outputs/risk_mvp/task_logs/3_appearance.log
.venv/bin/python risk_mvp/vlm_query.py --images outputs/risk_mvp/appearance --out outputs/risk_mvp/vlm_cues 2>&1 | tee outputs/risk_mvp/task_logs/3_vlm.log
```

### 4. 刚体采集（约 20–30 分钟；需要第 3 步的 Astra 标注）

```bash
.venv/bin/python risk_mvp/collect.py --objects paper_cup glass_cup teacup lightbulb egg --instances 30 --out outputs/risk_mvp/collect_v2 2>&1 | tee outputs/risk_mvp/task_logs/4_collect.log
```

### 5. 面包：先试抓，再采集

先试抓（每个面包 3 个握力，约 15 分钟），确认能抓起：

```bash
mkdir -p outputs/risk_mvp/bread_grasp
for B in bread_cinnamon_roll bread_braid bread_kaiser bread_semmel bread_sesame_ring; do .venv/bin/python risk_mvp/soft_grasp.py --grid 0 --force-sweep 1.5 2.5 3.5 --shape objaverse:$B --softvt pastry005 --out outputs/risk_mvp/bread_grasp/$B > outputs/risk_mvp/bread_grasp/$B.log 2>&1; grep '^done' outputs/risk_mvp/bread_grasp/$B.log | cut -c1-400 | tee -a outputs/risk_mvp/task_logs/5_bread_grasp.log; done
```

然后采集，5 个面包各 12 个实例（约 3 小时）：

```bash
.venv/bin/python risk_mvp/soft_collect.py --objects bread_cinnamon_roll bread_braid bread_kaiser bread_semmel bread_sesame_ring --n 60 --out outputs/risk_mvp/soft_collect_b1 2>&1 | tee outputs/risk_mvp/task_logs/5_soft_collect.log
```

### 6. 面包外观和 Astra 标注（带"软物体"提示）

```bash
.venv/bin/python risk_mvp/soft_appearance.py --objects bread_cinnamon_roll bread_braid bread_kaiser bread_semmel bread_sesame_ring --out outputs/risk_mvp/soft_appearance 2>&1 | tee outputs/risk_mvp/task_logs/6_soft_appearance.log
.venv/bin/python risk_mvp/vlm_query.py --images outputs/risk_mvp/soft_appearance --out outputs/risk_mvp/vlm_soft --hints configs/v1/softvt_vlm_hints.json 2>&1 | tee outputs/risk_mvp/task_logs/6_vlm_soft.log
```

### 7. 四类模型训练（3 个种子）

```bash
for SEED in 0 1 2; do .venv/bin/python risk_mvp/train_risk.py --data multi --no-geometry --steps 4000 --seed $SEED --out outputs/risk_mvp/risk_multi_nogeo_seed$SEED 2>&1 | tee outputs/risk_mvp/task_logs/7_multi_nogeo_seed$SEED.log; done
```

## 上传（最后只运行这一次）

```bash
P=outputs/risk_mvp
bash risk_mvp/share.sh $P/task_logs $(ls $P/pregrasp_v2/summary.json $P/snapshots/summary.json $P/vlm_cues/labels.json $P/collect_v2/summary.json $P/soft_appearance/sheet.png $P/vlm_soft/labels.json $P/soft_collect_b1/summary.txt $P/soft_collect_b1/soft_collect.png $P/appearance/paper_cup_plain.png $P/appearance/glass_cup_plain.png $P/appearance/teacup_plain.png $P/appearance/lightbulb_plain.png $P/appearance/egg_plain.png 2>/dev/null)
```

## 我会看什么

- 新刚体物体和面包能否抓起（第 2、5 步）。
- Astra 对每个新物体和面包的判断。
- 采集结果（损坏率、掉落率、安全握力区间）。
- 四类模型在各类测试物体上和贝叶斯的对比。
