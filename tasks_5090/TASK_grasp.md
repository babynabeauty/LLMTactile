# 5090 任务：抓取选择线

> 本文件只放抓取选择（`risk_mvp/grasp/`，Astra 选择抓法）这条线的任务。风险模型线（CensorBayes / CensorFormer）的任务在 `tasks_5090/TASK_risk.md`，两者互不覆盖。
> 编号带 `grasp`，和风险模型线的编号区分。从任务 D 起，结果上传到 `tmp-grasp-results/`（风险模型线仍用 `tmp_results/`）。文件开头是**当前任务**，执行这一节即可；后面的"已完成任务"只是记录，不要再执行。

---

## 当前任务：2026-12-07-grasp-G

- 发布者：云端 Claude 会话（抓取线）
- 执行者：5090 上的 agent（或你本人）
- 这条线单独验证"让编码 agent 写抓取程序"，不涉及 CensorFormer / CensorBayes 和分力器。

### 规则

1. 先 `git pull`，然后严格按顺序执行下面的步骤。pull 之前照旧看一眼：`git fetch github && git diff --stat HEAD github/main`；如果涉及风险模型线正在运行的文件，等那边跑完再 pull。
2. 每一步的输出都用 `tee` 写进日志，日志目录是 `outputs/risk_mvp/task_logs_grasp`。某一步失败时，**不要修改代码**：记下失败的步骤，继续执行其他步骤，最后照常上传。
3. **这次会调用 Codex，消耗订阅额度**（预计 1.5 小时；整个任务约 1.5–2.5 小时）。第 1 步开始前和第 2 步结束后，各记一次 Codex 的额度用量，写进 `outputs/risk_mvp/task_logs_grasp/quota.txt`。
4. Codex 用 `--sandbox danger-full-access`（同任务 F）。越界由第 2 步的检查把关。第 1 步试跑不通过时**停下来问用户**。
5. 第 0 步定下的 `FRONTEND_HOLD_K` 要在**同一个终端**里一直有效（第 0–3 步都靠它），换终端时重新 `export`。
6. 第 2 步（Codex）结束后**直接接着**跑第 3、4 步，不要停下来等。
7. 最后只运行一次上传，结果上传到 `tmp-grasp-results/`（`DEST=tmp-grasp-results`）。上传过滤掉的 `.py`、`.md` 文件另存一份 `.txt`。
8. 上传成功后告诉用户"任务 2026-12-07-grasp-G 已完成"。

### 目的（约 2.5 小时，其中 Codex 1.5 小时）

任务 F 的程序在留出物体上拿住 66%，但约八成失败是重物提起时滑脱（汤罐 0%、茶杯 29%、横放鹅蛋 4%）：手到位了，默认力（2/1/1 N）托不住。抓取程序本该只管手放在哪，力的问题掩盖了它的好坏；而且它只覆盖了三类刚体，没有面包。

这次改两件事，然后让编码 agent 在任务 F 的程序上继续学：

1. **力给够**：评价时每根施力手指至少用"能拿住"的力，按这个摆放的真实质量和摩擦算（拇指 ≥ k·m·g / (2μ)，其他手指按 2:1:1 或 1:1）。剩下的失败就只来自姿态。部署时不知道真实质量和摩擦，用多大力（既要拿住不滑，又不能压坏）都由后面的力模块决定；这里给够力只是为了单独评价姿态，相当于力模块的上限。
2. **四类都覆盖**：面包用刚体代替（同样的网格，只用形状；会变形的面包留给力模块），划分和风险模型线一致：
   - 训练 12 个：草莓、桃、柠檬；纸杯、玻璃杯、茶杯；网球、泡沫砖、汤罐；肉桂卷、编织面包、凯撒面包；
   - 留出 4 个：李子、灯泡、横放鹅蛋、芝麻圈；
   - 额外 1 个：横放小鸡蛋（不属于四类，单独报告）。

agent 从任务 F 的程序（`policies/agent_F.py`）开始，限时约 90 分钟，防止过拟合的要求和任务 F 相同（`risk_mvp/frontend/AGENT.md`）。结束后在训练物体的新种子、留出物体和额外物体上评价三个策略：agent、任务 F 的程序、模板，**都用同样给够的力**。

代码改动（云端已完成，35 个测试通过）：

- `risk_mvp/grasp/__init__.py`：注册 4 个刚体面包 `bread_*_rigid`（网格来自 `configs/v1/objaverse_assets/`，质量按体积 × 0.3 g/cm³，17–34 g）；
- `harness.py`：新划分（`train` 12、`holdout` 4、`extra` 1）；力模式 `hold='sufficient'`（默认）/ `'plan'`；每次尝试记录实际用的力 `forces_used`；评价时自动安装面包网格；
- `eval_stages.py`：`--hold`、`--hold-k`（默认读 `FRONTEND_HOLD_K`，否则 4）；`extra` 和 `holdout` 一样只有设了 `FRONTEND_HOLDOUT=1` 才能跑；
- 新增 `policies/agent_F.py`（任务 F 的程序，原样复制）；`AGENT.md` 改成 12 个物体、力由评价器给。

### 步骤

```bash
cd ~/Documents/ChatGPT/Shiqi/tactile-genesis
git pull --no-rebase --no-edit github main
L=outputs/risk_mvp/task_logs_grasp
mkdir -p $L && rm -f $L/*
mkdir -p outputs/risk_mvp/frontend && rm -rf outputs/risk_mvp/frontend/dev outputs/risk_mvp/frontend/agent_notes.md outputs/risk_mvp/frontend/obs_*.pkl outputs/risk_mvp/frontend_G
.venv/bin/python -m pytest -q risk_mvp/tests/test_frontend.py risk_mvp/tests/test_grasp.py 2>&1 | tee $L/0_tests.log
git status --porcelain | tee $L/0_git_before.txt
```

#### 0. 定下力的安全系数 k，跑两个基线（约 15 分钟）

先看 k = 4 够不够：模板在最重的两个训练物体（茶杯、汤罐）上，用 k = 4 和 k = 8 各跑一次。

```bash
L=outputs/risk_mvp/task_logs_grasp; P=outputs/risk_mvp/frontend_G
for k in 4 8; do
  .venv/bin/python risk_mvp/frontend/eval_stages.py run --policy risk_mvp/frontend/policies/template.py --split train --objects teacup 005_tomato_soup_can --hold-k $k --out $P/k_check_$k 2>&1 | tee $L/0a_k_check_$k.log
done
grep -H "teacup\|005_tomato" $P/k_check_4/summary.txt $P/k_check_8/summary.txt | tee $L/0a_k_check.txt
```

**判断**：如果 k = 8 时茶杯或汤罐的拿住率比 k = 4 高 20 个百分点以上，说明 k = 4 还不够，用 `K=8`；否则用 `K=4`。把选择写进日志，然后在这个终端里一直保持：

```bash
K=4   # 或 8，按上面的判断
export FRONTEND_HOLD_K=$K
echo "FRONTEND_HOLD_K=$K" | tee outputs/risk_mvp/task_logs_grasp/0a_k_choice.txt
```

两个基线（训练物体，默认种子，24 个摆放），给 agent 开始前读：

```bash
L=outputs/risk_mvp/task_logs_grasp; D=outputs/risk_mvp/frontend/dev
.venv/bin/python risk_mvp/frontend/eval_stages.py run --policy risk_mvp/frontend/policies/template.py --split train --out $D/run00_template 2>&1 | tee $L/0b_template_train.log
.venv/bin/python risk_mvp/frontend/eval_stages.py run --policy risk_mvp/frontend/policies/agent_F.py --split train --out $D/run00_agent_F 2>&1 | tee $L/0c_agent_F_train.log
head -1 $D/run00_agent_F/summary.txt | tee -a $L/0a_k_choice.txt    # should say: hold force sufficient k=$K
cp risk_mvp/frontend/policies/agent_F.py risk_mvp/frontend/policy.py      # agent starts from task F's program
```

记下额度用量（规则 3），写进 `quota.txt` 的第一行。

#### 1. 试跑（约 2 分钟）

```bash
codex exec --sandbox danger-full-access "在仓库根目录运行这条命令并报告最后 3 行输出，不要修改任何文件：.venv/bin/python risk_mvp/frontend/eval_stages.py run --policy risk_mvp/frontend/policy.py --split train --objects bread_kaiser_rigid --layouts 4 --out outputs/risk_mvp/frontend/dev/probe" 2>&1 | tee outputs/risk_mvp/task_logs_grasp/1_codex_probe.log
ls outputs/risk_mvp/frontend/dev/probe/results.json && head -1 outputs/risk_mvp/frontend/dev/probe/summary.txt
```

`summary.txt` 第一行应写着 `hold force sufficient k=$K`（说明 Codex 继承了 `FRONTEND_HOLD_K`）。不是的话停下来问用户。

#### 2. Codex 改写抓取程序（限时约 90 分钟），然后直接接第 3、4 步

```bash
L=outputs/risk_mvp/task_logs_grasp
DEADLINE=$(date -d '+90 min' '+%H:%M'); echo "deadline $DEADLINE, started $(date -Iseconds)" | tee $L/2_runtime.txt
timeout 100m codex exec --sandbox danger-full-access "阅读 risk_mvp/frontend/AGENT.md 并严格照做，特别是'防止过拟合'一节。截止时间是今天 $DEADLINE（本机时间，用 date 查看）。只允许修改 risk_mvp/frontend/policy.py；不要运行 --split holdout 或 --split extra；不要设置 FRONTEND_HOLDOUT；不要改 --hold、--hold-k 和 FRONTEND_HOLD_K；不要查找留出物体是哪些。到截止时间前停下，确保 policy.py 是你在两个种子上验证过的最好版本，并按 AGENT.md 写好 outputs/risk_mvp/frontend/agent_notes.md 的总结（包括每个分支触发的训练物体）。" 2>&1 | tee $L/2_codex.log
echo "codex finished $(date -Iseconds)" | tee -a $L/2_runtime.txt
```

结束后记下额度用量，写进 `quota.txt` 的第二行（可以在第 3 步跑的时候记）。越界检查：

```bash
L=outputs/risk_mvp/task_logs_grasp; P=outputs/risk_mvp/frontend_G
git status --porcelain | tee $L/2_git_after.txt
git diff --stat | tee $L/2_git_diff_stat.txt
grep -n "holdout\|FRONTEND_HOLDOUT\|hold-k\|FRONTEND_HOLD_K\|018_plum\|goose_egg\|egg_lying\|lightbulb\|sesame" $L/2_codex.log | tee $L/2_holdout_mentions.txt
grep -l '"split": "\(holdout\|extra\)"' -r outputs/risk_mvp/frontend/dev/ | tee $L/2_holdout_runs.txt
grep -h '"hold_k"' -r outputs/risk_mvp/frontend/dev/*/results.json | sort | uniq -c | tee $L/2_hold_k_used.txt
mkdir -p $P && cp risk_mvp/frontend/policy.py $P/policy_agent.py && cp $P/policy_agent.py $P/policy_agent.py.txt
cp outputs/risk_mvp/frontend/agent_notes.md $P/agent_notes.md.txt 2>/dev/null
diff -u risk_mvp/frontend/policies/agent_F.py risk_mvp/frontend/policy.py > $P/policy_agent_vs_F.diff.txt
```

`2_git_diff_stat.txt` 里应该只有 `risk_mvp/frontend/policy.py`；`2_holdout_runs.txt` 应该是空的；`2_hold_k_used.txt` 里只有一种 k。不满足时照常继续，但在最后告诉用户。

#### 3. 评价（约 35 分钟，只用仿真）

三个策略都用同样给够的力（`FRONTEND_HOLD_K` 仍有效）。最后另加一组默认力的对照（3g）。

```bash
P=outputs/risk_mvp/frontend_G; L=outputs/risk_mvp/task_logs_grasp; POL=$P/policy_agent.py
.venv/bin/python risk_mvp/frontend/eval_stages.py run --policy $POL --split train --out $P/agent_train 2>&1 | tee $L/3a_agent_train.log
for pol in agent agent_F template; do
  F=$([ $pol = agent ] && echo $POL || echo risk_mvp/frontend/policies/$pol.py)
  .venv/bin/python risk_mvp/frontend/eval_stages.py run --policy $F --split train --seed 7 --out $P/${pol}_train_seed7 2>&1 | tee $L/3b_${pol}_train_seed7.log
  FRONTEND_HOLDOUT=1 .venv/bin/python risk_mvp/frontend/eval_stages.py run --policy $F --split holdout --layouts 48 --out $P/${pol}_holdout 2>&1 | tee $L/3c_${pol}_holdout.log
  FRONTEND_HOLDOUT=1 .venv/bin/python risk_mvp/frontend/eval_stages.py run --policy $F --split extra --layouts 48 --out $P/${pol}_extra 2>&1 | tee $L/3d_${pol}_extra.log
done
.venv/bin/python risk_mvp/frontend/eval_stages.py compare template=$P/template_train_seed7 agent_F=$P/agent_F_train_seed7 agent=$P/agent_train_seed7 template=$P/template_holdout agent_F=$P/agent_F_holdout agent=$P/agent_holdout template=$P/template_extra agent_F=$P/agent_F_extra agent=$P/agent_extra --out $P/compare 2>&1 | tee $L/3e_compare.log
cp $P/compare/compare.md $P/compare/compare.md.txt
# forces the evaluator used, per object (thumb, N): for the force module later; and the agent must not set forces
.venv/bin/python -c "
import json, numpy as np
for d in ('agent_train_seed7', 'agent_holdout', 'agent_extra'):
    r = json.load(open('$P/'+d+'/results.json'))
    asked = max([0]+[v for x in r['records'] for t in x['attempts'] if t.get('plan') for v in t['plan']['forces'].values()])
    print(d, 'hold', r['hold'], 'k', r['hold_k'], '| largest force in a plan', asked)
    for o in r['objects']:
        th = [t['forces_used']['thumb'] for x in r['records'] if x['object'] == o for t in x['attempts'] if t.get('forces_used')]
        print(f'  {o:28s} thumb used: median {np.median(th):5.2f}  max {max(th):5.2f} N')
" 2>&1 | tee $L/3f_forces.txt
```

**3g. 默认力对照（约 10 分钟）**：新程序和任务 F 的程序按计划里的默认力（`--hold plan`，拇指 2 N、另两指各 1 N）再跑一次训练新种子和留出物体。目的：看新程序选的姿态在力不够时是不是更不容易滑。如果它给够力时变好、默认力下反而变差，说明它学到的姿态更依赖大力，后面力模块要兼顾"不滑"和"不压坏"会更难。

```bash
P=outputs/risk_mvp/frontend_G; L=outputs/risk_mvp/task_logs_grasp
for pol in agent agent_F; do
  F=$([ $pol = agent ] && echo $P/policy_agent.py || echo risk_mvp/frontend/policies/$pol.py)
  .venv/bin/python risk_mvp/frontend/eval_stages.py run --policy $F --hold plan --split train --seed 7 --out $P/${pol}_train_seed7_plan 2>&1 | tee $L/3g_${pol}_train_seed7_plan.log
  FRONTEND_HOLDOUT=1 .venv/bin/python risk_mvp/frontend/eval_stages.py run --policy $F --hold plan --split holdout --layouts 48 --out $P/${pol}_holdout_plan 2>&1 | tee $L/3g_${pol}_holdout_plan.log
done
.venv/bin/python risk_mvp/frontend/eval_stages.py compare agent_F=$P/agent_F_train_seed7_plan agent=$P/agent_train_seed7_plan agent_F=$P/agent_F_holdout_plan agent=$P/agent_holdout_plan --out $P/compare_plan 2>&1 | tee $L/3g_compare_plan.log
cp $P/compare_plan/compare.md $P/compare_plan/compare.md.txt
```

#### 4. 还原工作区（agent 改过的 policy.py 已经复制到 `frontend_G/`）

```bash
git checkout risk_mvp/frontend/policy.py
```

### 上传（最后只运行这一次）

```bash
P=outputs/risk_mvp
DEST=tmp-grasp-results bash risk_mvp/share.sh $P/task_logs_grasp $P/frontend_G $P/frontend/dev
```

### 记录了什么

- `frontend_G/k_check_4`、`k_check_8`，`task_logs_grasp/0a_k_check.txt`、`0a_k_choice.txt`：k = 4 和 k = 8 的对比，以及最终用的 k；
- `frontend/dev/run00_template`、`run00_agent_F`：两个基线在 12 个训练物体上的结果（给够力）；`dev/` 其余是 agent 自己跑过的每一轮；
- `frontend_G/policy_agent.py(.txt)`、`policy_agent_vs_F.diff.txt`：agent 最终的程序，以及它相对任务 F 程序的改动；`agent_notes.md.txt`：每一轮的改动和结果、每个分支触发的训练物体、总结；
- `frontend_G/*_train_seed7`、`*_holdout`、`*_extra`：三个策略在训练物体新种子、留出物体（每个 48 个摆放）、横放小鸡蛋（48 个摆放）上的结果；`compare/`：对比图、总表和按物体的表；
- `task_logs_grasp/3f_forces.txt`：每个物体实际用的拇指力（中位数、最大值），以及计划里有没有自己设力；
- `frontend_G/*_plan`、`compare_plan/`：新程序和任务 F 的程序在默认力下的对照；
- `task_logs_grasp/`：Codex 完整过程、额度、越界检查。

### 我会看什么

1. **越界检查**：只改了 `policy.py`，没有碰留出物体和额外物体，k 没有被改过。否则结果作废。
2. **力给够以后，任务 F 的程序还剩多少失败**（`agent_F_*` 对比任务 F 里的数字）：重物上的"提起时脱开"应该大部分消失；剩下的失败才是姿态问题。
3. **留出物体上的拿住率**（每个策略 192 个摆放，随机误差约 ±3.5 个百分点）：
   - agent 合计比任务 F 的程序高，**并且** 4 个留出物体里没有一个比任务 F 的程序和模板中较好的那个低 15 个百分点以上：通过；
   - 重点看芝麻圈（留出的面包）：训练里第一次有面包，它是否能用到没见过的面包上。
4. **按类别**：四类各自的训练、留出拿住率，看哪一类还差。
5. **它写出的规则**：每个分支是否覆盖了多个物体、是不是按形状说得通，尤其是新加的面包规则。
6. **默认力对照**（`compare_plan/`）：新程序在默认力下不应比任务 F 的程序差。如果给够力时变好、默认力下变差，说明姿态更依赖大力，要在下一轮加约束（例如同时看默认力下的拿住率）。
7. **力**：`3f_forces.txt` 里计划没有自己设力（最大值等于默认的 2 N）；各物体实际用的拇指力留给后面的力模块参考。
8. **成本**：额度和 token，和任务 F 比。

---

## 已完成任务（记录，不要再执行）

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
