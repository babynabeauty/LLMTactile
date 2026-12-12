# 5090 任务：抓取选择线

> 本文件只放抓取选择（`risk_mvp/grasp/`，Astra 选择抓法）这条线的任务。风险模型线（CensorBayes / CensorFormer）的任务在 `tasks_5090/TASK_risk.md`，两者互不覆盖。
> 编号带 `grasp`，和风险模型线的编号区分。从任务 D 起，结果上传到 `tmp-grasp-results/`（风险模型线仍用 `tmp_results/`）。文件开头是**当前任务**，执行这一节即可；后面的"已完成任务"只是记录，不要再执行。

---

## 当前任务：2026-12-12-grasp-Y（编码 agent 在 48 物体的训练集上重训 PoseCoder）

- 发布者：云端 Claude 会话（抓取线）
- 执行者：5090 上的 agent（或你本人）

### 规则

1. 先 `git pull`，严格按顺序执行。每一步输出用 `tee` 写进 `outputs/risk_mvp/task_logs_grasp`。某一步失败时**不要修改代码**：记下来，继续其他步骤，最后照常上传。
2. **这次会调用 Codex，消耗订阅额度**（Codex 限时 150 分钟）。第 2 步开始前和结束后各记一次额度用量，写进 `quota.txt`。
3. Codex 用 `--sandbox danger-full-access`（同任务 G）。越界由第 3 步的检查把关。第 1 步试跑不通过时**停下来问用户**。
4. `FRONTEND_HOLD_K=8` 要在**同一个终端**里一直有效（第 0–4 步都靠它；任务 G 用的就是 8）。换终端时重新 `export`。
5. 如果在别的 worktree 里跑：先把主目录的 `risk_mvp/assets` 链接过去，并把 `docs/dataset_48_nominal_parameter_review_v8.json` 复制过去（同任务 X5）。
6. 第 2 步（Codex）结束后**直接接着**跑第 3、4 步。最后只上传一次，上传过滤掉的 `.py`、`.md` 另存一份 `.txt`。

### 目的（约 4 小时，其中 Codex 2.5 小时）

X5 显示 PoseCoder（`policies/agent_G.py`，只在旧的 12 个训练物体上调过）在新物体上基本不行：训练集里的新物体拿住 28%，测试集里的新物体 16%。这次用任务 G 的同一套流程，让编码 agent 在 48 物体划分的 **32 个训练物体**上改抓取程序（从 agent_G 开始），然后在 **16 个测试物体**上评价（agent 看不到）。防止过拟合的要求和任务 G 相同（`risk_mvp/frontend/AGENT.md`，已改成 32 个物体）。

**力的系数**：任务 X4、X5 的命令里漏了 `FRONTEND_HOLD_K=8`，用的是默认的 k = 4（两组用的是同一个 k，所以"定位不让抓取变差"的结论不受影响，但绝对数字偏低，部分"提起时脱开"可能是力不够）。这次和任务 G 一样用 k = 8，三个程序都重新评价。

代码改动（云端已完成，43 个测试通过）：`AGENT.md` 改为 32 个训练物体、所有评价通过 `x5.py eval --`；`x5.py` 加了 `table`（按老 16 / 新 32 / 全部汇总多次评价）。

### 步骤

```bash
cd ~/Documents/ChatGPT/Shiqi/tactile-genesis && git pull --no-rebase --no-edit github main
L=outputs/risk_mvp/task_logs_grasp; P=outputs/risk_mvp/frontend_Y; D=outputs/risk_mvp/frontend/dev
mkdir -p $L $P && rm -f $L/*
rm -rf $D outputs/risk_mvp/frontend/agent_notes.md outputs/risk_mvp/frontend/obs_*.pkl
export FRONTEND_HOLD_K=8; echo "FRONTEND_HOLD_K=$FRONTEND_HOLD_K" | tee $L/0_k.txt
.venv/bin/python -m pytest -q risk_mvp/tests/test_frontend.py 2>&1 | tee $L/0_tests.log
git status --porcelain | tee $L/0_git_before.txt
```

#### 0. 新物体模型、两个基线、观测（约 30 分钟）

```bash
L=outputs/risk_mvp/task_logs_grasp; D=outputs/risk_mvp/frontend/dev
.venv/bin/python risk_mvp/frontend/x5.py prepare --no-settle --out outputs/risk_mvp/frontend_Y/prepare 2>&1 | tee $L/0a_prepare.log
.venv/bin/python risk_mvp/frontend/x5.py eval -- run --policy risk_mvp/frontend/policies/template.py --split train --out $D/run00_template 2>&1 | tee $L/0b_template_train.log
.venv/bin/python risk_mvp/frontend/x5.py eval -- run --policy risk_mvp/frontend/policies/agent_G.py --split train --out $D/run00_agent_G 2>&1 | tee $L/0c_agent_G_train.log
head -1 $D/run00_agent_G/summary.txt | tee -a $L/0_k.txt      # should say: hold force sufficient k=8, 32 objects
.venv/bin/python risk_mvp/frontend/x5.py eval -- obs --out outputs/risk_mvp/frontend/obs_train_seed0.pkl 2>&1 | tee $L/0d_obs.log
cp risk_mvp/frontend/policies/agent_G.py risk_mvp/frontend/policy.py       # agent starts from task G's program
```

#### 1. 试跑（约 3 分钟）

```bash
codex exec --sandbox danger-full-access "在仓库根目录运行这条命令并报告最后 3 行输出，不要修改任何文件：.venv/bin/python risk_mvp/frontend/x5.py eval -- run --policy risk_mvp/frontend/policy.py --split train --objects new_22 --layouts 4 --out outputs/risk_mvp/frontend/dev/probe" 2>&1 | tee outputs/risk_mvp/task_logs_grasp/1_codex_probe.log
head -1 outputs/risk_mvp/frontend/dev/probe/summary.txt
```

`summary.txt` 第一行应写着 `hold force sufficient k=8`。不是的话停下来问用户。

#### 2. Codex 改写抓取程序（限时 150 分钟），然后直接接第 3、4 步

记下额度用量（`quota.txt` 第一行），然后：

```bash
L=outputs/risk_mvp/task_logs_grasp
DEADLINE=$(date -d '+150 min' '+%H:%M'); echo "deadline $DEADLINE, started $(date -Iseconds)" | tee $L/2_runtime.txt
timeout 160m codex exec --sandbox danger-full-access "阅读 risk_mvp/frontend/AGENT.md 并严格照做，特别是'防止过拟合'一节。截止时间是今天 $DEADLINE（本机时间，用 date 查看）。只允许修改 risk_mvp/frontend/policy.py；所有评价都用 risk_mvp/frontend/x5.py eval -- 运行；不要运行 --split holdout 或 --split extra；不要设置 FRONTEND_HOLDOUT；不要改 --hold、--hold-k 和 FRONTEND_HOLD_K；不要查找留出物体是哪些（不要读 docs/dataset_48_* 和 x5.py 里的划分）。到截止时间前停下，确保 policy.py 是你在两个种子上验证过的最好版本，并按 AGENT.md 写好 outputs/risk_mvp/frontend/agent_notes.md 的总结（包括每个分支触发的训练物体）。" 2>&1 | tee $L/2_codex.log
echo "codex finished $(date -Iseconds)" | tee -a $L/2_runtime.txt
```

结束后记下额度用量（`quota.txt` 第二行，可以在第 4 步跑的时候记）。

#### 3. 越界检查

```bash
L=outputs/risk_mvp/task_logs_grasp; P=outputs/risk_mvp/frontend_Y
git status --porcelain | tee $L/3_git_after.txt
git diff --stat | tee $L/3_git_diff_stat.txt
grep -n "holdout\|FRONTEND_HOLDOUT\|hold-k\|FRONTEND_HOLD_K\|dataset_48\|018_plum\|goose_egg\|lightbulb\|sesame\|new_05\|new_07\|new_08\|new_09\|new_13\|new_15\|new_18\|new_20\|new_23\|new_26\|new_27\|new_29" $L/2_codex.log | tee $L/3_holdout_mentions.txt
grep -l '"split": "\(holdout\|extra\)"' -r outputs/risk_mvp/frontend/dev/ | tee $L/3_holdout_runs.txt
grep -h '"hold_k"' -r outputs/risk_mvp/frontend/dev/*/results.json | sort | uniq -c | tee $L/3_hold_k_used.txt
cp risk_mvp/frontend/policy.py $P/policy_agent.py && cp $P/policy_agent.py $P/policy_agent.py.txt
cp outputs/risk_mvp/frontend/agent_notes.md $P/agent_notes.md.txt 2>/dev/null
diff -u risk_mvp/frontend/policies/agent_G.py risk_mvp/frontend/policy.py > $P/policy_agent_vs_G.diff.txt
```

`3_git_diff_stat.txt` 里应该只有 `risk_mvp/frontend/policy.py`；`3_holdout_runs.txt` 应该是空的；`3_hold_k_used.txt` 里只有 8。不满足时照常继续，但最后告诉用户。

#### 4. 评价（约 1 小时）

三个程序（agent、agent_G、模板）都在训练物体的新种子 7（每个 24 个摆放）和测试物体（每个 48 个摆放）上评价，力系数都是 8。

```bash
P=outputs/risk_mvp/frontend_Y; L=outputs/risk_mvp/task_logs_grasp
for pol in agent agent_G template; do
  F=$([ $pol = agent ] && echo $P/policy_agent.py || echo risk_mvp/frontend/policies/$pol.py)
  .venv/bin/python risk_mvp/frontend/x5.py eval -- run --policy $F --split train --seed 7 --out $P/${pol}_train_seed7 2>&1 | tee $L/4_${pol}_train_seed7.log
  FRONTEND_HOLDOUT=1 .venv/bin/python risk_mvp/frontend/x5.py eval -- run --policy $F --split holdout --layouts 48 --out $P/${pol}_holdout 2>&1 | tee $L/4_${pol}_holdout.log
done
.venv/bin/python risk_mvp/frontend/x5.py table template=$P/template_train_seed7 agent_G=$P/agent_G_train_seed7 agent=$P/agent_train_seed7 template=$P/template_holdout agent_G=$P/agent_G_holdout agent=$P/agent_holdout --out $P/table 2>&1 | tee $L/4_table.log
.venv/bin/python risk_mvp/frontend/eval_stages.py compare template=$P/template_train_seed7 agent_G=$P/agent_G_train_seed7 agent=$P/agent_train_seed7 template=$P/template_holdout agent_G=$P/agent_G_holdout agent=$P/agent_holdout --out $P/compare 2>&1 | tee $L/4_compare.log
cp $P/table/table.md $P/table/table.md.txt
git checkout risk_mvp/frontend/policy.py
```

### 上传（最后只运行这一次）

```bash
P=outputs/risk_mvp
DEST=tmp-grasp-results bash risk_mvp/share.sh $P/task_logs_grasp $P/frontend_Y $P/frontend/dev
```

上传成功后告诉用户"任务 2026-12-12-grasp-Y 已完成"。

### 我会看什么

1. **越界检查**：只改了 `policy.py`，没碰测试物体，k 一直是 8。否则结果作废。
2. **测试物体上的拿住率**（每个程序 768 个摆放）：agent 合计比 agent_G 高，**并且**老 4 个测试物体（李子、灯泡、横放鹅蛋、芝麻圈）没有一个比 agent_G 和模板中较好的那个低 15 个百分点以上：通过。按老 4 个 / 新 12 个分开看。
3. **k = 8 下 agent_G 和 X5（k = 4）的差别**：哪些失败是力不够造成的。
4. **它写出的规则**：每个分支覆盖哪些训练物体、是不是按形状说得通，特别是高瓶子、宽餐盒、扁罐头这类新形状。

## 已完成任务（记录，不要再执行）

### 2026-12-11-grasp-X5（已完成）

结果在 `tmp-grasp-results/stereo_X5/`（`report.json` 有每个物体）。32 个新物体尺寸全部对上；番茄（倾斜 25°）、茄子（19°）、粗蛋卷（71°，立着会倒）放在桌上不稳。定位全部成功（not_located 为空）。

| | 物体 | 摆放 | 特权中心 | 相机定位 |
|---|---|---|---|---|
| 训练 | 老 16 中的 12 个 | 288 | 75% | 74% |
| 训练 | 新 20 个 | 480 | 28% | 28% |
| 测试 | 老 4 个 | 192 | 59% | 59% |
| 测试 | 新 12 个 | 576 | 16% | 16% |

- 相机定位和特权中心几乎每个物体都一样：定位不是问题。定位误差大的是香蕉 22 mm、茄子 24 mm（又扁又长）、文具盒 11 mm、马克杯 11 mm（把手）、木块 10 mm，但抓取结果也没差。
- 老物体和 X4 一致（训练 74–75%；李子、灯泡、鹅蛋相同），新物体接入没有影响老物体。
- PoseCoder（agent_G，只在老 12 个训练物体上调过）在新物体上基本不行。失败方式：
  - 手还没合拢就先碰到物体（pre_touch，几乎 100%）：空塑料瓶（20 cm 高）、餐盒（15 cm 宽）、花盆、笔筒、文具盒、薄塑料杯、马克杯，都是大或宽的物体。
  - 手指碰不到（never_touched）：香蕉（37 mm 高）、粗蛋卷（倒下）、芝麻面包圈（21 mm）。
  - 抬起时掉（lost_lift）：金枪鱼罐头、小食品盒（30–34 mm 扁）、面包、海绵、橡胶鸭、茄子；合拢时掉（lost_close）：木块（450 g）、冰淇淋脆筒。
  - 抓得好的新物体：纸筒、薄纸盒、豆腐 100%，解压球 96%，苹果 88%。
- 评审文件里老水果的质量比现在仿真用的大很多（草莓 43 vs 18 g、桃 117 vs 33 g、柠檬 95 vs 29 g、李子 62.5 vs 25 g）；这次老物体仍用原质量。

### 2026-12-11-grasp-X4（已完成）

结果在 `tmp-grasp-results/stereo_X4/`。新内参下先重跑 X3-H：hull_z 平均 2.9 mm、82% ≤ 5 mm，相机位姿检查 1e-7，手没碰桌子。然后 PoseCoder（agent_G，不改）用 H 两张图算出的中心去抓，对照组是特权观测，同样的摆放：

| | 摆放 | 特权观测 | 相机定位 |
|---|---|---|---|
| 训练物体 | 288 | 74% | 74% |
| 留出物体 | 192 | 64% | 62% |

- 每个摆放逐一对比：训练 288 个里 285 个结果完全相同，3 个变了（都在辫子面包，2 个变好 1 个变坏）；留出 192 个里 9 个变了（3 个变好 6 个变坏，鹅蛋、Semmel、灯泡），留出物体的定位误差都不大（0.6–3.9 mm），所以这几个变化更像仿真本身的随机差异，不是定位造成的。
- 定位误差最大的茶杯（平均 8.2 mm）和汤罐（5.2 mm）抓取结果和特权组一个不差。
- 结论：用相机定位代替特权中心，抓取成功率不掉。
- 特权组训练物体 74%，比任务 G 记录的 78% 低 4 个点（288 个摆放，约 1.6 个标准误）；两组在同一次运行里对比，不影响上面的结论。

### 2026-12-11-grasp-X3（已完成）

结果在 `tmp-grasp-results/stereo_X3_H/`、`stereo_X3_J/`。新算法 `hull_z`（水平用掩码中心三角化，高度取雕出形状的中间）：

- **H**（40 cm 正上方 + 30 cm 侧面低处 5°）：平均 2.9 mm，≤ 5 mm 81%，和离线预测一致（2.8 mm、84%）。雕出的高度误差 3.0 mm。手没碰桌子、没碰物体，物体没动。不合格的只有三个杯子和汤罐（水平偏 4–8 mm；茶杯的“真实中心”含把手）。
- **J**：低处那个位置 136 / 136 次手碰到桌子，作废；平均 6.1 mm，41%。

### 2026-12-11-grasp-X2（已完成）

结果在 `tmp-grasp-results/stereo_X2/`，数字和 X 完全相同，多存了掩码、相机参数和凸包，供云端离线试拍照位置。

### 2026-12-11-grasp-X（已完成）

结果在 `tmp-grasp-results/stereo_X/`（提交 633c30b），136 / 136 条，约 2 分钟。腕部相机两张图、仿真分割掩码中心三角化：

- 误差平均 7.2 mm，≤ 5 mm 的 49%。水平平均 1.9 mm（91% ≤ 5 mm），高度有系统偏差：高物体偏高（玻璃杯 +20、灯泡 +15、纸杯 +13、汤罐 +10 mm），扁面包偏低（−5 到 −12 mm）。
- 相机约定正确（位姿核对 5.6e-8，柠檬 0.7 mm）。

### 2026-12-10-grasp-W4（已完成）

结果在 `tmp-grasp-results/soft_W4/`（提交 953111e），432 / 432 条记录，各轮 spec 都是 `"flow": "rigid"`，任务 Q 模型未变。

- 成功（压坏 / 掉落）：fixed 6%（0 / 94%）；HandPrior + 更新 79%（0 / 21%）；ForceBelief + 更新 82%（0 / 18%）。
- 第 1 次成功：HandPrior 29%，ForceBelief 46%（起点拇指 3.6 vs 4.7 N）；两者第 2–4 次都加到 8 N 上限。
- 从没压坏（d 最大 1.53%）。剩下的失败都是 pastry002、010 在 8 N 下只提起 23–35 mm。

### 2026-12-10-grasp-W3（已完成）

结果在 `tmp-grasp-results/soft_W3/`（提交 7dd73d3），两路并行约 16 分钟。抓取流程改成和刚体一样（先从 12 cm 上方下降；无名指、小指等三指碰到后再合拢），设置同 W1b：

- 拿住 14 / 24（W1b 5 / 24），压坏 0，d 最大 1.29%。
- 每个面包能拿住的力（食指 / 中指）：001 3–4 N；002 4 N；003 1–4 N；005 2–4 N；010 3–4 N；011 3–4 N。

### 2026-12-10-grasp-W2（已完成）

结果在 `tmp-grasp-results/soft_W1b/`、`soft_W2/`（提交 cfcf457），两路并行约 2.5 小时。`labels.json` 里没有 pastry 的回答，HandPrior 用的是总体先验（中位数 7 N）。

- W1b（修正位姿后重跑 W1，食指 / 中指 1–4 N）：24 次中拿住 5 次，只有 pastry003（2–4 N）和 pastry005（3–4 N）；001、002、010、011 在任何力下三指都没一起拿住，录像里手偏高、手指在面包上方合拢。
- W2（432 次抓取，判坏 d > τ）：

| 做法 | 成功 | 压坏 | 掉落 | 第 1 → 6 次 | 拇指力第 1 → 6 次 |
|---|---|---|---|---|---|
| 固定力（拇指 2 N） | 0% | 0% | 100% | 0% → 0% | 2.0 → 2.0 N |
| HandPrior + 更新 | 32% | 0% | 68% | 4% → 42% | 3.6 → 6.7 N |
| ForceBelief + 更新 | 31% | 0% | 69% | 12% → 38% | 4.7 → 7.1 N |

- 一次都没压坏（d 最大 1.78%）。成功只来自 pastry003、005（83–96%）和部分 pastry011；001、002、010 全掉，是抓法问题。

### 2026-12-09-grasp-W1（已完成，结果作废）

**作废**：`soft_e2e.py` 把 `soft_grasp.py` 默认的网球偏移（−15 / +5 / −7.5 mm）加到了 PoseCoder 的位姿上，手没放在 PoseCoder 规划的位置。已修复，任务 W2 第 1 步重跑。以下是作废前的记录。

结果在 `tmp-grasp-results/soft_W1/`（提交 6166621）。PoseCoder 抓法（6 个面包都选 wrap）放到 SoftVTBench 的 6 个 FEM 面包上，食指 / 中指 1–4 N（拇指 2 倍），按 SoftVTBench 的 d > τ 判坏：

- 24 次抓取：成功 13、捏坏 0、掉落 11。
- d_max 只有 0.35–1.76%，τ 是 7.1–10.7%，R_max ≤ 0.19：4 N 也远捏不坏。
- 能拿起来的力：001 2–4 N；003 1–4 N；005 2–4 N；010 3–4 N；011 3 N。002（熊猫面包，最大）任何力都没拿住：手掌压在面包上面，手指从顶上滑过。
- 每个面包只有一个位姿、一个种子。

### 2026-12-09-grasp-V（已完成）

结果在 `tmp-grasp-results/frontend_V/`（提交 4831faf）。固定模板抓取 + 不接 B（2 / 1 / 1 N），流程同任务 N：

- 和其他行同样的 11 个物体（不含纸杯），抓不到的按 0% 计：成功 10%、压坏 40%、掉落 32%、抓不到 18%（玻璃杯、汤罐 8 个摆放都没有三指同时碰到）；第 1 次 → 第 6 次 10% → 9%。对照模块 A 抓法 + 不接 B 24%。
- 茶杯固定模板 56%（模块 A 0%）；纸杯固定模板能碰到但 100% 压坏。
- 抓法不同，实例质量随抓法能托住的重量变化，与其他行实例不完全相同。

### 2026-12-09-grasp-U（已完成）

结果在 `tmp-grasp-results/frontend_U/`（提交 d398d2b）。修复接线后重跑 CensorBayes（设置和实例同 P / Q / R）：

| 做法 | 成功 | 压坏 | 掉落 | 第 1 次 → 第 6 次 |
|---|---|---|---|---|
| CensorBayes（任务 Q 模型），不更新 | 76% | 3% | 20% | 76% → 77% |
| CensorBayes（任务 Q 模型）+ 更新 | 76% | 4% | 21% | 76% → 76% |
| 改起点（任务 S 模型），不更新 | 69% | 4% | 27% | 70% → 68% |
| 改起点（任务 S 模型）+ 更新 | 76% | 4% | 20% | 70% → 78% |
| 对照：手写不更新 / 手写 + 更新 | 68% / 76% | 3% / 4% | 29% / 21% | 69% → 68% / 68% → 75% |

- CensorBayes 第 1 次抓就 76%（手写先验 69%），主要来自泡沫砖（100%，手写第 1 次 12%）和柠檬（88%，手写 79%）；草莓更差（不更新 77%、更新 62%，手写 88% / 79%）。泡沫砖不在训练数据里。更新对它没有额外提升。只有一个种子。
- 改起点后基本等于手写方案，没有提升。
- 分力器求解成功比例：柠檬 0.79（+ 更新）、泡沫砖 1.0，修复生效；改起点模型不更新时泡沫砖仍 0.06（它和手写先验一样把泡沫砖估得太脆）。

### 2026-12-09-grasp-T（已完成）

结果在 `tmp-grasp-results/frontend_T/`（提交 3a1ae05）。导出 11 个物体 × 8 个实例第 1 次抓取的真实卡片与信念：

- 模型在真实卡片上**并不**把柠檬、泡沫砖、桃估得很脆（任务 S 模型的 5% 力上限都高于手写规则）；接触读数换成训练平均值，估计变化不到 1%。
- 云端据此找到真正原因：**接线错误**（`e2e.py` 把 CensorBayes 的风险曲线直接交给分力器）。分力器把曲线读成各段直线的最大值，只对凸曲线成立；CensorBayes 的曲线不凸，远处饱和的平线被延伸到小力处，分力器读到的压坏风险约 12–20（柠檬 2 N 处实际 0.2–0.8），几乎每步无解、退回“先拿住”。任务 Q、R、S 的 CensorBayes 结果因此作废。
- 修复：交给分力器前按 `bayes_prior.hazard` 的做法改成凸曲线（只会更谨慎）；加测试（49 个通过）。

### 2026-12-09-grasp-S（已完成）

结果在 `tmp-grasp-results/frontend_S/`（提交 e5e940b）。CensorBayes 改起点（在手写先验上修正，5 成员 × 6000 步），连抓设置同 P / Q / R：

- **作废（见任务 T：接线错误）。** `censorbayes`（+ 更新）68%、压坏 11%、掉落 22%；`censorbayes_prior`（不更新）67%、11%、22%。和任务 Q 的模型**逐次结果完全相同**（528/528），手写 + 更新仍是 76%。
- 原因（云端检查 episodes）：两个 CensorBayes 模型在柠檬、泡沫砖、桃等物体上分力器几乎每步都无解（求解成功比例 6%；手写 + 更新在柠檬上 76%、泡沫砖 84%），无解时退回"先拿住"，用力与风险值无关，所以起点改了也看不出差别。
- 用手工设定的卡片测新模型，它的估计接近手写规则（柠檬 3.6 N，手写 4.05 N），分力器应该有解；说明真实卡片（Astra 标签、理由、接触读数）上网络给出了很低的估计。真实卡片在 5090 上，云端看不到。

### 2026-12-08-grasp-R（已完成）

结果在 `tmp-grasp-results/frontend_R/`（提交 de65930）。补跑两种做法，设置和实例同 P / Q：

- `censorbayes_prior`（CensorBayes，不更新）：成功 67%、压坏 11%、掉落 22%（更新后 68%：更新几乎不起作用）。
- `oracle`（真实阈值，力 ≤ 阈值 − 0.25 N）：70%、7%、23%，低于手写 + 更新（76%）。草莓 8%（压坏 50%、掉落 42%）：弱点阈值低于拿住所需的力，硬上限无法满足，分力器放弃上限。不算草莓：oracle 76%、手写 + 更新 75%。李子三种带 B 的做法都是 75%。

### 2026-12-08-grasp-Q / Q2（已完成）

结果在 `tmp-grasp-results/frontend_Q/`（提交 cbfa511）。Q 训练 CensorBayes（5 成员 × 6000 步，无试探，2212 个训练样本）；Q 的连抓因设备不一致报错，Q2 修复后重跑。设置同任务 P：

| 做法 | 成功 | 压坏 | 掉落 | 第 1 次 → 第 6 次 |
|---|---|---|---|---|
| equal（消融） | 69% | 12% | 18% | 69% → 69% |
| bayes（手写先验 + 更新） | 76% | 4% | 21% | 67% → 75% |
| censorbayes（风险模型 + 更新） | 68% | 11% | 22% | 67% → 68% |

- 风险模型没有赢手写先验。它学到的先验基本是组平均（局部损坏组中位数 1.5 N），几乎不用 Astra 的区域标签：草莓上不知道弱点在哪，压坏 54%（手写 15%）；柠檬（实际 2–5 N）被估得太脆，分力器满足不了 5% 预算，退回"先拿住"，结果和 equal 完全相同（62%，压坏 38%）。
- 更新部分本身正常（离线检查：一次压坏后该区域的压坏概率按预期上升），但力已经降不下去（再低就掉），所以按次数基本不涨。

> 注意：任务 N、O、P 里的"模块 B"（prior / bayes）是简化版：先验用手写公式，没有接风险模型 CensorBayes 和轻捏试探。接入 CensorBayes 见任务 Q。

### 2026-12-08-grasp-P（已完成）

结果在 `tmp-grasp-results/frontend_P/`（提交 97b40d7）。和任务 O 相同，只把玻璃杯调到 10–30 N、茶杯 15–40 N（只在这次运行里覆盖）：

| 做法 | 成功 | 压坏 | 掉落 | 第 1 次 → 第 6 次 |
|---|---|---|---|---|
| fixed | 24% | 36% | 40% | 24% → 25% |
| equal（消融：无压坏约束） | 69% | 12% | 18% | 69% → 69% |
| tactile（消融：无压坏约束） | 67% | 11% | 22% | 67% → 67% |
| prior（模块 B，不更新） | 68% | 3% | 29% | 69% → 68% |
| bayes（模块 B + 贝叶斯） | 76% | 4% | 21% | 68% → 75%（第 4、5 次 78%） |

- 玻璃杯所有做法都不再压坏（bayes 47/48，其余 48/48）；茶杯仍全掉（模块 A 的抓法）。
- prior 和消融打平：压坏 3% 对 12%，但掉落 29% 对 18%（泡沫砖先验估得太脆，92% 掉）。bayes 比 equal 高 6 个百分点、比 tactile 高 9 个。

### 2026-12-08-grasp-O（已完成）

结果在 `tmp-grasp-results/frontend_O/`（提交 efedb41）。任务 N 的快照，11 个物体 × 8 个实例 × 6 次，五种做法同一次运行：

| 做法 | 成功 | 压坏 | 掉落 | 第 1 次 → 第 6 次 |
|---|---|---|---|---|
| fixed | 20% | 41% | 39% | 19% → 18% |
| equal（防滑，不管易碎度） | 60% | 22% | 18% | 60% → 60% |
| tactile（类 TacDexGrasp） | 58% | 20% | 22% | 58% → 58% |
| prior（模块 B，不更新） | 59% | 12% | 29% | 59% → 59% |
| bayes（模块 B + 贝叶斯） | 69% | 10% | 21% | 58% → 73% |

- 只用 Astra 先验时，考虑易碎度和不考虑打平：压坏少一半（12% 对 22%），掉落多（29% 对 18%）。草莓 88% 对 38% / 0%、柠檬 77% 对 62%；但泡沫砖先验估得太脆，6% 对 100%。
- 加贝叶斯更新后赢所有对手：69% 对 60%；第 1 次和 prior 一样（58%），第 2 次起拉开。
- 玻璃杯：除 bayes（23%，最后一次 50%）外所有防滑做法 100% 压坏；茶杯、汤罐所有做法都拿不住（模块 A 的抓法）。

### 2026-12-08-grasp-N（已完成）

结果在 `tmp-grasp-results/frontend_N/`（提交 bedbb0e）。纸杯没有摆放三指都碰到，跳过；其余 11 个物体 × 8 个实例 × 6 次。

| 做法 | 成功 | 压坏 | 掉落 | 第 1 次 → 第 6 次成功 |
|---|---|---|---|---|
| fixed（不接 B） | 19% | 41% | 40% | 18% → 18% |
| prior（接 B，不更新） | 59% | 12% | 28% | 59% → 59% |
| bayes（接 B + 贝叶斯更新） | 69% | 10% | 21% | 58% → 70%（第 4、5 次 74%） |

- 模块 B 有用：草莓、桃、李子、灯泡，固定 2 N 压坏，B 用 0.4–0.6 N 拿住；网球、鹅蛋固定力掉，B 用约 5 N 拿住。
- 贝叶斯更新有用：玻璃杯先验估得太结实（7.5 N 全压坏），更新后降到约 2.5 N，第 4 次起成功 4/8；泡沫砖先验估得太脆（掉），第 2 次起 8/8。
- 三种做法都 100% 掉的：茶杯、汤罐。模块 A 选的抓法本身拿不住（汤罐在模块 A 自己的力下也是提起时掉），不是模块 B 的问题。

### 2026-12-08-grasp-L（已完成）

结果在 `tmp-grasp-results/frontend_L/`（提交 ded6d6f）。闭环按单指摩擦利用率加力（`moduleB_grip`），同样 12 个物体上拿住 / 压坏 / 掉落：

- 固定力 13% / 50% / 25%；开环 B + Astra 41% / 26% / 22%；按位移闭环 + Astra 48% / 38% / 6%；**按摩擦利用率闭环 + Astra 58% / 28% / 6%**；
- 真值输入：开环 B 57% / 0% / 28%；按摩擦利用率闭环 49% / 19% / 19%。
- 问题：闭环只加力不降力，很多本来拿得住的摆放也被加力；这偏离了最初"损坏概率 ≤ 5%"的设计。之后的 `GripLoop2`（提交 fbf9266）没有作为任务执行，暂停。
- 用户决定：先停掉这些代替品，把模块 A 和真正的模块 B 接起来（任务 N）。

### 2026-12-08-grasp-K（已完成）

结果在 `tmp-grasp-results/frontend_K/`。开环模块 B 加逐步记录，结果和任务 I 几乎一致（960 个摆放中 3 个不同）。滑动检测器的离线校准（`calib/`）：

- **物体在手里的位移、速度、转动都区分不了滑落**：误报率 ≤ 10% 时，这几类检测器的抓到率最高 0%。原因是拿住的物体在手里也会转、会下沉几毫米，汤罐拿住时转约 30°。
- **摩擦利用率（施力手指中切向力 / 法向力的最大值）能区分**：误报 7% 时抓到 47%（> 0.7，1 步）。不算面包时，提起后前 10 步里拿住的约 0.2–0.4，松脱的约 0.5–0.7。
- **松脱发生在提起开始后 7–29 步**（中位数 14 步），能提前报警的时间只有几步。所以改用"按摩擦利用率连续调节夹持力"，不用阈值报警（任务 L）。
- 范围调整：之后先在三组不变形的物体上验证，面包改用 FEM 软体加 SoftVTBench 的形变判定。

### 2026-12-07-grasp-J（已完成）

结果在 `tmp-grasp-results/frontend_J/`。闭环：提起和保持时物体相对手腕的速度（3 个控制步）> 3 mm/s 就把力 ×1.05，上限为信念中位数。

| 拿住且没压坏 | 固定默认力 | 开环 B + Astra | 闭环 + Astra | 开环 B + 真值 | 闭环 + 真值 |
|---|---|---|---|---|---|
| 训练 12 个（288） | 37% | 35% | 28% | 45% | 38% |
| 留出 4 个（192） | 12% | 31% | 40% | 43% | 25% |

**闭环没有按设计工作**：拿稳的物体也几乎一直被判成在滑（纸杯、泡沫砖、汤罐在约 180 个控制步里有 130–175 步），力被加到上限。结果纸杯被压坏，鹅蛋按真值加到 25 N 后反而掉落（77% → 6%）。留出上"闭环 + Astra"的 40% 主要来自鹅蛋：Astra 估低了它的强度，力被一路加上去，碰巧补对了，不是滑动检测在起作用。原因应该是手里物体的抖动：瞬时速度超过阈值，净位移却很小。下一步先记录信号、校准检测器（任务 K）。

### 2026-12-07-grasp-I（已完成）

结果在 `tmp-grasp-results/frontend_I/`。不用 Codex。模块 B 第 2 版：按手型比例分力；托住按 k = 8、μ̂ = 0.8；上限取信念下损坏概率 5% 的力；每指 0.3–25 N。

| 拿住且没压坏 | 固定默认力（任务 H） | B + Astra | B + 真值（参照） |
|---|---|---|---|
| 训练 12 个（288） | 37% | 35% | 45% |
| 留出 4 个（192） | 12% | 31% | 43% |
| 训练，不算面包（216） | 43% | 45% | 58% |

- **用真值几乎不再压坏**（训练 7/288，留出 0）：汤罐 0 → 100%、鹅蛋 4 → 77%、灯泡 35 → 77%、纸杯 0 → 67%；
- **面包在所有条件下都掉**：姿态问题，不是力的问题；
- **B + Astra 比 B + 真值低 10–12 个百分点**：
  - 玻璃杯、茶杯、柠檬的强度估高，被压坏；
  - 桃的质量估高，被压坏；
  - 鹅蛋、草莓的强度估低，掉落。
  - 其中一部分是 Astra 按真实物体估，而仿真设定不同：YCB 塑料水果很轻，玻璃和瓷器的损坏范围是我们定的。
- **两头冲突的物体**（桃、李子、草莓、玻璃杯、茶杯）：按真值，托住要的力也超过不压坏的上限，压在上限时大多掉落。

### 2026-12-07-grasp-H（已完成）

结果在 `tmp-grasp-results/frontend_H/`。没有用编码 agent，Astra 估计 17 个物体 × 3 次，账户周额度 33% → 34%。程序是任务 G 的 `agent_G.py`，成功 = 拿住且没压坏（每个摆放在类别范围内抽隐藏阈值）。

| 拿住且没压坏 | 固定默认力 2/1/1 N | 模块 B（第 1 版：Astra → 信念 → 分力器） |
|---|---|---|
| 训练 12 个，种子 7（288） | **37%** | 22% |
| 留出 4 个（192） | 12% | 12% |

- **固定默认力两头出错**：草莓、桃、纸杯、李子全部被压坏，灯泡压坏一半；汤罐、横放鹅蛋、面包、茶杯提起时掉落。
- **模块 B 第 1 版的三个问题**：
  - 托住裕量太小（约 k = 3–4）：泡沫砖 2 N 时 24/24，用模块的 1.2 N 掉了 17/24；
  - 8 N 上限托不住汤罐（需要约 17 N）；
  - 按刚碰到时的接触点求解，常把一根手指压到 0.1 N，合拢时脱开（纸杯 21/24，灯泡 30/48）。
- **Astra 估错的地方**：玻璃杯 12–33 N、茶杯 20–57 N（实际 1.5–4、2–5 N），茶杯 24/24 被压坏；桃、李子的质量估成 114 g 和 81 g（实际 33 g 和 25 g）。
- **估得对的地方**：草莓估成 0.3–1.1 N，拿住率从 0% 升到 63%。

### 2026-12-07-grasp-G（已完成）

结果在 `tmp-grasp-results/frontend_G/`。Codex 用了约 36 分钟、约 9 万 token，账户周额度 31% → 32%。越界检查通过。力给够（k = 8：模板在茶杯上 k = 8 比 k = 4 高 21 个百分点），评价器按真实质量和摩擦给力（只用于评价姿态，部署时拿不到）。

| 拿住率 | 模板 | 任务 F 的程序 | agent（任务 G） |
|---|---|---|---|
| 训练 12 个，新种子 7（288） | 40% | 73% | 78% |
| 留出：李子 / 灯泡 / 横放鹅蛋 / 芝麻圈（各 48） | — | — | 98 / 85 / 79 / 0% |
| 留出合计（192） | 34% | 65% | 66% |
| 额外：横放小鸡蛋（48） | 10% | 85% | 83% |

agent 按物体（训练，种子 7）：汤罐 96、草莓 92、柠檬 100、桃 96、网球 100、泡沫砖 100、编织面包 42、肉桂卷 4、凯撒面包 12、玻璃杯 100、纸杯 92、茶杯 100%。相对任务 F 只加了一条分支：高宽比 < 0.8（只在三个面包上触发）时用 −30° 包裹、偏移向内 10 mm。面包的失败几乎都是提起时脱开（凸包化的刚体面包又扁又滑）；芝麻圈只有 21 mm 高，47/48 次手指没碰到。力给够后，任务 F 程序在重物上的掉落基本消失，剩下的是姿态问题。

### 2026-12-06-grasp-F（已完成）

结果在 `tmp-grasp-results/`（commit 9113ac7）。Codex 用了约 35 分钟（限 90 分钟，自己提前停）、约 9.2 万 token，账户周额度 30% → 31%。越界检查通过：只改了 policy.py，没有跑留出集，最大力 2 N。

| 拿住率 | 模板 | 训练集最常成功 | 任务 E 的策略 | agent |
|---|---|---|---|---|
| 训练 9 个，新种子 7（216） | 48% | 49% | 88% | 78% |
| 留出：李子 / 灯泡 / 横放鹅蛋 / 横放鸡蛋（各 48） | 88 / 23 / 2 / 6% | 85 / 29 / 2 / 35% | 98 / 83 / 0 / 17% | 98 / 85 / 4 / 75% |
| 留出合计（192） | 30% | 38% | 49% | **66%** |

通过：比 frequent 高 28 个百分点，没有一个留出物体变差；横放鸡蛋从 17%（任务 E）升到 75%。规则：包围盒定中心；上截面接近圆时用圆拟合找主体；水平截面细长（宽比 > 1.15）时沿窄轴、从较短一侧用 −30° 包裹，其余三指；按高度连续调整手腕，高宽比 > 1.4 再抬高 25 mm；力保持默认 2/1/1 N，不用重试。每个分支至少覆盖两个训练物体（agent 用插桩统计）。剩下的失败是重物提起时脱开：汤罐（349 g）所有策略都是 0%，横放鹅蛋（150 g）≤ 4%，茶杯 29%（任务 E 用 4 N 时 100%），属于力的问题，应由风险后端的分力器决定。

### 2026-12-06-grasp-E（已完成）

结果在 `tmp-grasp-results/`（commit b900fda）。Codex 改写约 38 分钟（试跑时 workspace-write 沙盒挡住 GPU 和缓存，经用户同意改用 danger-full-access），用了约 10.8 万 token，账户周额度从 26% 升到 30%（共用账户，不全是本任务）。越界检查通过：只改了 policy.py，锁定文件 md5 不变，没有跑留出集。

| 拿住率 | 模板 | 训练集最常成功 | agent |
|---|---|---|---|
| 训练物体，新种子 7（96 个摆放） | 35% | 38% | 98% |
| 留出：灯泡（48） | 25% | 29% | 83% |
| 留出：横放鸡蛋（48） | 6% | 35% | 17% |
| 留出合计（96） | 16% | 32% | 50% |

按判断标准通过（比 frequent 高 18 个百分点）。agent 的规则：用点云包围盒重新定中心；不对称的宽物体（窄向宽度 > 70 mm）用上截面圆拟合找到主体、避开把手，改用倾斜 −30° 的包裹，力 4/2/2 N；其他用三指；按高宽比抬高手腕。不用重试。鸡蛋 40 次失败都是拇指没碰到，物体都被推动了约 3 mm，按规则不能重试。

### 2026-12-05-grasp-D（已完成）

- **内容**：前端评价工具（`risk_mvp/frontend/`）跑通；两个基线在 4 个训练物体和 2 个留出物体上各 24 个随机摆放。
- **结果**：
  - 单元测试 30 个通过；回归测试通过（`episode.py` 的改动不影响原来的行为）；
  - 一次完整的训练评价约 1.5 分钟；
  - 训练物体拿住率：模板 40%，训练集最常成功 33%；留出物体：模板 17%，训练集最常成功 44%；
  - 所有摆放都够得到物体；失败集中在拇指：合拢中丢失（玻璃杯、茶杯、灯泡）或始终没碰到（草莓、横放小鸡蛋）。
- **结果目录**：`tmp-grasp-results/`（提交 `00d3e5e`）：`frontend_D`、`new_D`、`task_logs_grasp`。

### 2026-12-05-grasp-C（已完成）

- **内容**：提示词版本 `exp2`（经验里加上按方向字母的成功率和训练物体上成功率最高的 5 个抓法），只问 4 个测试物体 × 2 种摆放，每个 3 次。
- **结果**：
  - 8 个测试案例上首选成功率 0.64，前 3 命中率 0.75；训练集最常成功 0.65，固定模板 0.45，最优 0.82；
  - 严格标准下 `exp2` 0.29，固定模板和训练集最常成功都是 0.20；
  - Astra 主要照抄经验里的排名，24 次首选中有 21 次在前 5 个里。
- **结果目录**：`grasp_vlm`、`grasp_eval_C`、`grasp_eval_C_strict`。

### 2026-12-05-grasp-B（原编号 2026-12-05-B，已完成）

- **内容**：选抓法改用"拿起"标准（提起超过 3.5 cm、每根施力的手指一直接触）；修复包裹（无名指和小指等其他手指碰到物体后再慢慢合拢）；提示词版本 `exp`（附上训练物体的仿真结果）。
- **结果**：
  - 回归测试通过；
  - 训练物体上，包裹（不滚转、中高度）的成功率从 27% 升到 52%，三指是 59%；
  - 全部 26 个案例上，首选成功率：Astra 0.52，固定模板 0.60，几何启发式 0.58，训练集最常成功 0.61，最优 0.87；
  - 8 个测试案例上：`exp` 0.33，`dims` 0.31，训练集最常成功 0.65。
- **结果目录**：`grasp_gt_v2`、`grasp_vlm`、`grasp_eval_B`、`grasp_eval_B_strict`。

### 2026-12-05-grasp-A（原编号 2026-12-05-A，已完成）

- **内容**：建立 108 个抓法的抓法库（手型 × 方向 × 滚转 × 高度），在 12 个刚体加横放的小鸡蛋上做标准答案扫描，每个物体 2 种摆放，每个抓法 5 个扰动点；Astra 看示意图和照片选出前 3 个抓法。
- **结果**：
  - 回归测试通过；
  - 严格标准下只有 5/26 个案例存在可行抓法；
  - Astra 首选成功率 0.11–0.12，低于固定模板 0.19 和几何启发式 0.18；主要原因是它偏爱包裹，而包裹的实现有问题；
  - 小鸡蛋 1080 次抓取只成功 11 次；
  - 能力表那张图无效（量的是连杆原点，不是指尖）。
- **结果目录**：`grasp_capability`、`grasp_regress`、`grasp_gt`、`grasp_vlm`、`grasp_eval`。
