# 5090 当前任务（每次覆盖，只保留最新一份）

- 任务编号：2026-12-04-Q
- 发布者：云端 Claude 会话（读取 `tmp_results/` 的结果）
- 执行者：5090 上的 agent（或你本人）

## 规则

1. 先 `git pull`，然后严格按顺序执行下面的步骤。
2. 每一步的输出都用 `tee` 写进日志。某一步失败时，**不要修改代码**：记下失败的步骤，跳过依赖它的步骤，继续执行其他步骤，最后照常上传。
3. 不要删除 `outputs/risk_mvp` 下已有的数据目录（第 2 步里明确要删的已安装鸡蛋资产除外）。
4. 最后只运行一次"上传"那一步的命令。
5. 上传成功后告诉用户"任务 2026-12-04-Q 已完成"。

## 目的（约 40 分钟）

1. **面包控制器对比**：任务 P 的力曲线显示，手指闭合的过程中拇指力会冲到目标的 2–3 倍，而且三根手指与面包反复接触又脱开（抖动），所以握力很小时面包也被判压坏。
   - 这次比较 4 种闭合设置：默认、慢速闭合、慢速闭合加更浅的初始按压、在此基础上再加大手指阻尼。
   - 只在肉桂卷和芝麻圈上测试，看哪种设置能把超调压下来，同时还能把面包抓起。
2. **鸡蛋重新试抓**：鸡蛋横放时，抓取方向上只有 41 mm 宽，拇指够不到。现在把它绕竖直轴转了 90°，抓取方向变成 57 mm 的长轴，重新安装后再搜索位姿。如果能抓起，就接着做快照、渲染、Astra 标注和采集。

## 步骤

```bash
cd ~/Documents/ChatGPT/Shiqi/tactile-genesis
git pull --no-rebase --no-edit github main
mkdir -p outputs/risk_mvp/task_logs && rm -f outputs/risk_mvp/task_logs/*
```

### 1. 面包控制器对比（8 次运行，约 25 分钟）

```bash
bash risk_mvp/run_bread_ctrl.sh 2>&1 | tee outputs/risk_mvp/task_logs/1_bread_ctrl.log
```

### 2. 鸡蛋：重新安装转过的模型，然后搜索位姿（约 5 分钟）

```bash
.venv/bin/python -c "import shutil; shutil.rmtree('risk_mvp/assets/ycb/egg', ignore_errors=True)"
.venv/bin/python risk_mvp/objects.py download 2>&1 | grep -i egg | tee outputs/risk_mvp/task_logs/2_egg_install.log
.venv/bin/python risk_mvp/pregrasp_search.py --objects egg --dx -30 -22.5 -15 -7.5 0 7.5 --dy -15 -5 5 15 --dz -20 -10 0 10 20 --out outputs/risk_mvp/pregrasp_egg 2>&1 | tee outputs/risk_mvp/task_logs/2_egg_search.log
grep -E '^egg \{' outputs/risk_mvp/task_logs/2_egg_search.log | cut -c1-300
```

### 3. 鸡蛋的快照、渲染、Astra 标注、采集（只有第 2 步 `n_success` > 0 才跑；约 15 分钟）

否则跳过这一步，并在日志里写明。

```bash
.venv/bin/python risk_mvp/snapshot.py --search outputs/risk_mvp/pregrasp_egg --out outputs/risk_mvp/snapshots --objects egg 2>&1 | tee outputs/risk_mvp/task_logs/3_egg_snapshot.log
.venv/bin/python risk_mvp/appearance.py --objects egg 2>&1 | tee outputs/risk_mvp/task_logs/3_egg_appearance.log
.venv/bin/python risk_mvp/vlm_query.py --images outputs/risk_mvp/appearance --out outputs/risk_mvp/vlm_cues --jobs 2 --timeout 900 2>&1 | tee outputs/risk_mvp/task_logs/3_egg_vlm.log
.venv/bin/python risk_mvp/collect.py --objects egg --instances 30 --out outputs/risk_mvp/collect_v2 2>&1 | tee outputs/risk_mvp/task_logs/3_egg_collect.log
```

`vlm_query` 会复用其他物体已有的回答，只重新询问鸡蛋，因为它的图是新渲染的。`collect.py` 会把鸡蛋并入 `collect_v2`，不会覆盖其他物体。

## 上传（最后只运行这一次）

```bash
P=outputs/risk_mvp
bash risk_mvp/share.sh $P/task_logs $(ls $P/bread_ctrl/*/summary.json $P/bread_ctrl/*/grasp_*.npz $P/bread_ctrl/*/soft_grasp.png \
  $P/pregrasp_egg/summary.json $P/pregrasp_egg/overview.png $P/appearance/egg_plain.png $P/vlm_cues/labels.json $P/collect_v2/summary.json 2>/dev/null)
```

## 我会看什么

- 每种设置下，闭合阶段拇指的最大持续力 ÷ 目标力（超调倍数），以及抓起成功率。选出最好的设置后，再决定是否用它重采面包。
- 鸡蛋转过来以后能否抓起；能的话，看它的采集结果。
