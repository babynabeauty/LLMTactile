# 5090 当前任务（每次覆盖，只保留最新一份）

- 任务编号：2026-12-05-B
- 发布者：云端 Claude 会话（读取 `tmp_results/` 的结果）
- 执行者：5090 上的 agent（或你本人）

## 规则

1. 先 `git pull`，然后严格按顺序执行下面的步骤。
2. 每一步的输出都用 `tee` 写进日志。某一步失败时，**不要修改代码**：记下失败的步骤，继续执行其他步骤，最后照常上传。
3. 不要删除 `outputs/risk_mvp` 下已有的数据目录，任务 A 的 `grasp_gt`、`grasp_eval` 保持原样。这次的标准答案写到新目录 `grasp_gt_v2`（先复制任务 A 的结果，再只重跑包裹）。
4. 最后只运行一次"上传"那一步的命令。
5. 上传成功后告诉用户"任务 2026-12-05-B 已完成"。

## 目的（约 1 小时）

任务 A 的结论是 Astra 看图选抓法不如固定模板，也不如几何启发式，主要原因是它偏爱全手包裹，而包裹的成功率最低。这次做三件事：

1. **改成功标准**：选抓法时改用"拿起"标准，即提起超过 3.5 cm、合拢前没有误碰、每根施力的手指一直接触，允许物体在手里滑动或转动。原来的严格标准（滑移 < 3 mm、转动 < 10°）只留给风险流程挑快照用。两种标准都会报告。
2. **修复包裹**：任务 A 里，无名指和小指在合拢一开始就直接跳到握紧姿态；包裹失败的 2550 次中有 2117 次是拇指没碰到物体或中途丢失。现在改为等拇指、食指、中指都碰到物体后，无名指和小指再以 0.4 rad/s 合拢。**三指和捏的过程完全不变**（单元测试已确认），所以只重跑包裹，并在新的标准答案上重新评价任务 A 中 Astra 的回答。
3. **给 Astra 加上这只手的经验（提示词版本 `exp`）**：在提示词里附上 9 个训练物体的仿真结果，包括按手型、滚转、高度、抓取轴统计的成功率，以及每个训练物体最好的抓法。只在 4 个测试物体（李子、灯泡、横放鹅蛋、横放小鸡蛋）上提问，看缺的是"这只手的经验"还是"视觉判断"本身。

## 步骤

```bash
cd ~/Documents/ChatGPT/Shiqi/tactile-genesis
git pull --no-rebase --no-edit github main
mkdir -p outputs/risk_mvp/task_logs && rm -f outputs/risk_mvp/task_logs/*
.venv/bin/python -m pytest -q risk_mvp/tests/test_grasp.py 2>&1 | tee outputs/risk_mvp/task_logs/0_tests.log
```

### 1. 回归测试：三指模板位姿的结果和旧代码一致（约 5 分钟）

旧代码的结果直接复用任务 A 的 `grasp_regress/old`。

```bash
.venv/bin/python risk_mvp/grasp/sweep.py --objects 056_tennis_ball 061_foam_brick --sets tripod --yaws 0 --tilts 0 --heights M --jitter old --placements 0 --out outputs/risk_mvp/grasp_regress/new_B 2>&1 | tee outputs/risk_mvp/task_logs/1a_regress_new.log
.venv/bin/python risk_mvp/grasp/regress.py --old outputs/risk_mvp/grasp_regress/old --new outputs/risk_mvp/grasp_regress/new_B 2>&1 | tee outputs/risk_mvp/task_logs/1b_regress.log
```

### 2. 复制任务 A 的标准答案，只重跑包裹（约 15–20 分钟）

```bash
[ -e outputs/risk_mvp/grasp_gt_v2 ] || cp -r outputs/risk_mvp/grasp_gt outputs/risk_mvp/grasp_gt_v2
.venv/bin/python risk_mvp/grasp/sweep.py --sets wrap --out outputs/risk_mvp/grasp_gt_v2 --replay 2>&1 | tee outputs/risk_mvp/task_logs/2_sweep_wrap.log
```

### 3. 带经验的 Astra 查询（约 15–30 分钟，共 24 次）

经验从 `grasp_gt_v2` 的训练物体中生成，保存在 `grasp_vlm/experience.txt`。只问测试物体。任务 A 的 `plain`、`dims` 回答保留在同一个目录里，不会重复询问。

```bash
.venv/bin/python risk_mvp/grasp/vlm_select.py ask --variants exp --experience outputs/risk_mvp/grasp_gt_v2 --objects 018_plum lightbulb goose_egg_lying egg_lying --out outputs/risk_mvp/grasp_vlm --repeats 3 --workers 2 --timeout 900 2>&1 | tee outputs/risk_mvp/task_logs/3_vlm_exp.log
```

### 4. 评价（约 1 分钟，只用 CPU）：两种标准各一次

```bash
.venv/bin/python risk_mvp/grasp/eval.py --gt outputs/risk_mvp/grasp_gt_v2 --vlm outputs/risk_mvp/grasp_vlm --out outputs/risk_mvp/grasp_eval_B --criterion held 2>&1 | tee outputs/risk_mvp/task_logs/4a_eval_held.log
.venv/bin/python risk_mvp/grasp/eval.py --gt outputs/risk_mvp/grasp_gt_v2 --vlm outputs/risk_mvp/grasp_vlm --out outputs/risk_mvp/grasp_eval_B_strict --criterion strict 2>&1 | tee outputs/risk_mvp/task_logs/4b_eval_strict.log
```

## 上传（最后只运行这一次）

```bash
P=outputs/risk_mvp
bash risk_mvp/share.sh $P/task_logs $P/grasp_regress $P/grasp_gt_v2 $P/grasp_vlm $P/grasp_eval_B $P/grasp_eval_B_strict
```

## 记录了什么

- `grasp_gt_v2/`：任务 A 的三指和捏的结果，加上新跑的包裹结果。每次抓取都有 `held`（拿起标准）和 `success`（严格标准）两个判断；`gt.json` 里每个抓法有 `rates`（严格）和 `rates_held`（拿起）两套成功率。
- `grasp_vlm/experience.txt`：Astra 看到的经验原文；`answers/*_exp_*.json`：带经验的回答。
- `grasp_eval_B/`（拿起标准）和 `grasp_eval_B_strict/`（严格标准）：指标和图。

## 我会看什么

1. **`1b_regress.log`**：仍然是 `REGRESSION PASSED`，说明三指的过程没有被改坏。
2. **包裹修好了没有**：训练物体上包裹（不滚转、中高度）在拿起标准下的成功率，任务 A 是 27%，三指是 59%；同时看 `stage_failures.png` 里拇指失败的比例有没有下降。如果包裹仍然明显不如三指，就说明 Astra 偏爱包裹确实是判断错了，而不是我们的实现拖累了它。
3. **在新的标准答案上，Astra（`plain`、`dims`）和几何启发式、固定模板的差距**。
4. **带经验的 Astra（`astra_exp`）在 8 个测试案例上**，和 `astra_dims`、训练集最常成功、几何启发式比较。后两者也用了训练物体的信息，所以是公平的对照。测试案例只有 8 个，每个问 3 次，差别小于 0.1 不能算数。
