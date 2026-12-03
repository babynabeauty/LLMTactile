# 5090 当前任务（每次覆盖，只保留最新一份）

- 任务编号：2026-12-03-A
- 发布者：云端 Claude 会话（读取 `tmp_results/` 的结果）
- 执行者：5090 上的 agent（或你本人）

## 规则

1. 先 `git pull`，然后严格按顺序执行下面的步骤。
2. 每一步的输出都用 `tee` 写进日志。某一步失败时，**不要修改代码**：记下失败的步骤，跳过依赖它的步骤，继续执行其他步骤，最后照常上传。日志里会有报错。
3. 最后只运行一次"上传"那一步的命令（`share.sh` 每次都会覆盖 `tmp_results/`）。
4. 上传成功后告诉用户"任务 2026-12-03-A 已完成"，并附上 `share.sh` 打印的最后一行。

## 目的

建立包含四类物体的数据集，训练一个 CensorFormer，然后在每一类上分别测试：

| 类别 | 训练物体 | 测试物体（留出） |
|---|---|---|
| 局部损坏 | 草莓、桃子、柠檬 | 李子 |
| 整体易碎 | 纸杯 a、玻璃方块 | 纸杯 d、鸡蛋 |
| 整体坚硬 | 网球、铁方块 | 泡沫块、番茄汤罐头 |
| 可形变软物体 | SoftVTBench 的 8 个 | 软圆柱、pastry011 |

本任务分两部分：
- A：训练软物体信念模型（软物体采集应该已经在跑）；
- B：给新物体建资产并做抓取姿态搜索，再用 Astra 标注。新物体是纸杯 ×2、玻璃方块、鸡蛋、铁方块、番茄汤罐头。

新物体的采集在下一个任务里做，要等这次确认每个物体都能抓起来以后。

## 步骤

```bash
cd ~/Documents/ChatGPT/Shiqi/tactile-genesis
git pull --no-rebase --no-edit github main
mkdir -p outputs/risk_mvp/task_logs
NEW_LIGHT="paper_cup_a paper_cup_d glass_cube egg"
NEW_HEAVY="iron_cube 005_tomato_soup_can"
```

### A1. 等软物体采集跑完

确认 40 个实例都已完成：下面这条应输出 40。不到 40 就等它跑完；如果采集进程已经不在运行，就用"补跑命令"补齐。

```bash
ls outputs/risk_mvp/soft_collect_d1/inst*/instance.json | wc -l
```

补跑命令（已完成的实例会自动跳过）：

```bash
.venv/bin/python risk_mvp/soft_collect.py --n 40 --out outputs/risk_mvp/soft_collect_d1 2>&1 | tee outputs/risk_mvp/task_logs/A1_soft_collect.log
```

### A2. 训练软物体信念模型（几分钟）

用 8 个训练物体的数据训练，在软圆柱和 pastry011 上测试，并和类别先验比较。

```bash
.venv/bin/python risk_mvp/train_risk.py --data soft --collect outputs/risk_mvp/soft_collect_d1 --out outputs/risk_mvp/risk_soft 2>&1 | tee outputs/risk_mvp/task_logs/A2_train_soft.log
```

### B1. 生成或下载新物体的资产（1–2 分钟）

生成纸杯（把 YCB 塑料杯换成纸质贴图）、玻璃方块、鸡蛋、铁方块，并从 YCB 下载番茄汤罐头。

```bash
.venv/bin/python risk_mvp/objects.py download 2>&1 | tee outputs/risk_mvp/task_logs/B1_objects.log
```

### B2. 抓取姿态搜索（每个物体几分钟）

在三指模板附近做网格搜索，看能不能稳定抓起。重物（铁方块、罐头）用更大的握力目标：拇指 8 N，食指和中指各 4 N。

```bash
.venv/bin/python risk_mvp/pregrasp_search.py --objects $NEW_LIGHT --out outputs/risk_mvp/pregrasp_v2 2>&1 | tee outputs/risk_mvp/task_logs/B2_search_light.log
```

```bash
.venv/bin/python risk_mvp/pregrasp_search.py --objects $NEW_HEAVY --target 8 4 4 --out outputs/risk_mvp/pregrasp_v2 2>&1 | tee outputs/risk_mvp/task_logs/B2_search_heavy.log
```

### B3. 抓取快照（记录每根手指落在哪个区域）

```bash
.venv/bin/python risk_mvp/snapshot.py --search outputs/risk_mvp/pregrasp_v2 --out outputs/risk_mvp/snapshots --objects $NEW_LIGHT $NEW_HEAVY 2>&1 | tee outputs/risk_mvp/task_logs/B3_snapshot.log
```

### B4. 渲染给 Astra 看的多视角图

```bash
.venv/bin/python risk_mvp/appearance.py --objects $NEW_LIGHT $NEW_HEAVY 2>&1 | tee outputs/risk_mvp/task_logs/B4_appearance.log
```

### B5. Astra 标注区域强度

不加 `--objects`：旧物体会复用之前的回答，只问新物体。每次调用可能要几分钟。

```bash
.venv/bin/python risk_mvp/vlm_query.py --images outputs/risk_mvp/appearance --out outputs/risk_mvp/vlm_cues 2>&1 | tee outputs/risk_mvp/task_logs/B5_vlm.log
```

## 上传（最后只运行这一次）

```bash
P=outputs/risk_mvp; N="paper_cup_a paper_cup_d glass_cube egg iron_cube 005_tomato_soup_can"
bash risk_mvp/share.sh $P/task_logs $P/risk_soft $P/soft_collect_d1/summary.txt $P/soft_collect_d1/soft_collect.png $P/soft_collect_d1/records.jsonl \
  $P/pregrasp_v2/summary.json $P/pregrasp_v2/overview.png $(for o in $N; do ls $P/pregrasp_v2/${o}_grid.png $P/pregrasp_v2/${o}_best_frames.png 2>/dev/null; done) \
  $P/snapshots/summary.json $P/snapshots/overview.png $(for o in $N; do ls $P/appearance/${o}_plain.png 2>/dev/null; done) \
  $P/vlm_cues/labels.json $P/vlm_cues/vlm_labels.png
```

某个文件不存在（对应的步骤失败了）时，`share.sh` 会报 `no such file or dir` 并停止。这时把那一项从命令里删掉，再运行一次。

## 我会看什么

- A2：留出的软物体上，模型的阈值误差是否低于类别先验；之前的抓取越多，误差是否越小。
- B2：6 个新物体各自是否有成功的抓取姿态（`summary.json` 里的 `n_success`），以及重物会不会打滑。
- B4 和 B5：纸杯看起来像不像纸杯、玻璃像不像玻璃；Astra 是否把纸杯、玻璃、鸡蛋判为易碎，把铁方块、罐头判为坚固。
