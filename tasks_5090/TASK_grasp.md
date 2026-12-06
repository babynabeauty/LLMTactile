# 5090 任务：抓取选择线

> 本文件只放抓取选择（`risk_mvp/grasp/`，Astra 选择抓法）这条线的任务。风险模型线（CensorBayes / CensorFormer）的任务在 `tasks_5090/TASK_risk.md`，两者互不覆盖。
> 编号带 `grasp`，和风险模型线的编号区分。从任务 D 起，结果上传到 `tmp-grasp-results/`（风险模型线仍用 `tmp_results/`）。文件开头是**当前任务**，执行这一节即可；后面的"已完成任务"只是记录，不要再执行。

---

## 当前任务：2026-12-06-grasp-F

- 发布者：云端 Claude 会话（抓取线）
- 执行者：5090 上的 agent（或你本人）
- 这条线单独验证"让编码 agent 改写抓取前端"，不涉及 CensorFormer / CensorBayes 和分力器。

### 规则

1. 先 `git pull`，然后严格按顺序执行下面的步骤。pull 之前照旧看一眼：`git fetch github && git diff --stat HEAD github/main`；如果涉及风险模型线正在运行的文件，等那边跑完再 pull。
2. 每一步的输出都用 `tee` 写进日志，日志目录是 `outputs/risk_mvp/task_logs_grasp`。某一步失败时，**不要修改代码**：记下失败的步骤，继续执行其他步骤，最后照常上传。
3. **这次会调用 Codex，消耗订阅额度**（预计 1.5 小时）。第 1 步开始前和第 2 步结束后，各记一次 Codex 的额度用量，写进 `outputs/risk_mvp/task_logs_grasp/quota.txt`。
4. Codex 用 `--sandbox danger-full-access`：任务 E 里 `workspace-write` 挡住了 GPU 和缓存，用户已同意改用完全访问。越界由第 2 步的检查把关。第 1 步试跑不通过时**停下来问用户**。
5. 第 2 步（Codex）结束后**直接接着**跑第 3、4 步，不要停下来等（任务 E 中间空了约 2 小时）。
6. 最后只运行一次上传，结果上传到 `tmp-grasp-results/`（`DEST=tmp-grasp-results`）。上传过滤掉的 `.py`、`.md` 文件照任务 E 的做法另存一份 `.txt`。
7. 上传成功后告诉用户"任务 2026-12-06-grasp-F 已完成"。

### 目的（约 2.5 小时，其中 Codex 1.5 小时）

任务 E 的结果：agent 不到 40 分钟就把训练物体（4 个）的拿住率从约 38% 提到 98%，留出集上 50%，比"训练集最常成功"（32%）高 18 个百分点。但它的规则几乎是按尺寸认出了具体物体：留出的灯泡 83%，横放鸡蛋反而只有 17%（基线 35%）。

这次把物体换成风险模型线的三类刚体物体，划分和抓取选择支线相同：

- 训练 9 个：草莓、桃、柠檬（软水果），纸杯、玻璃杯、茶杯（易碎），网球、泡沫砖、汤罐（硬物）；
- 留出 4 个：李子、灯泡、横放鹅蛋、横放小鸡蛋。

agent **从固定模板重新开始**，限时约 90 分钟。新增的要求在 `risk_mvp/frontend/AGENT.md` 的"防止过拟合"一节：

- 规则只依赖形状特征；
- 每条特殊规则至少在两个训练物体上触发（留一检查，可用新加的 `eval_stages.py obs` 离线导出观测）；
- 任何一个训练物体都不能比模板低 15 个百分点以上；
- 各手指的力不超过 3 N。

结束后由任务脚本在训练物体的新种子和留出物体上评价四个策略：agent、任务 E 的策略（`policies/agent_E.py`）、模板、训练集最常成功。

代码改动（云端已完成，32 个测试通过）：

- `harness.SPLITS` 换成新的划分；
- `eval_stages.py` 新增 `obs` 命令；`compare.md` 增加按物体的拿住率表；
- 新增 `policies/agent_E.py`。

### 步骤

```bash
cd ~/Documents/ChatGPT/Shiqi/tactile-genesis
git pull --no-rebase --no-edit github main
mkdir -p outputs/risk_mvp/task_logs_grasp && rm -f outputs/risk_mvp/task_logs_grasp/*
mkdir -p outputs/risk_mvp/frontend && rm -rf outputs/risk_mvp/frontend/dev outputs/risk_mvp/frontend/agent_notes.md outputs/risk_mvp/frontend/obs_*.pkl outputs/risk_mvp/frontend_F
.venv/bin/python -m pytest -q risk_mvp/tests/test_frontend.py 2>&1 | tee outputs/risk_mvp/task_logs_grasp/0_tests.log
git status --porcelain | tee outputs/risk_mvp/task_logs_grasp/0_git_before.txt
git diff --quiet risk_mvp/frontend/policy.py && echo "policy.py is the template" | tee -a outputs/risk_mvp/task_logs_grasp/0_tests.log
# the template on the 9 training objects (default seed), for the agent to read first (约 3 分钟)
.venv/bin/python risk_mvp/frontend/eval_stages.py run --policy risk_mvp/frontend/policies/template.py --split train --out outputs/risk_mvp/frontend/dev/run00_template 2>&1 | tee outputs/risk_mvp/task_logs_grasp/0_template_train.log
```

记下额度用量（规则 3），写进 `quota.txt` 的第一行。

#### 1. 试跑（约 2 分钟）

```bash
codex exec --sandbox danger-full-access "在仓库根目录运行这条命令并报告最后 3 行输出，不要修改任何文件：.venv/bin/python risk_mvp/frontend/eval_stages.py run --policy risk_mvp/frontend/policy.py --split train --objects 015_peach --layouts 4 --out outputs/risk_mvp/frontend/dev/probe" 2>&1 | tee outputs/risk_mvp/task_logs_grasp/1_codex_probe.log
ls outputs/risk_mvp/frontend/dev/probe/results.json
```

#### 2. Codex 改写前端（限时约 90 分钟），然后直接接第 3、4 步

```bash
L=outputs/risk_mvp/task_logs_grasp
DEADLINE=$(date -d '+90 min' '+%H:%M'); echo "deadline $DEADLINE, started $(date -Iseconds)" | tee $L/2_runtime.txt
timeout 100m codex exec --sandbox danger-full-access "阅读 risk_mvp/frontend/AGENT.md 并严格照做，特别是'防止过拟合'一节。截止时间是今天 $DEADLINE（本机时间，用 date 查看）。只允许修改 risk_mvp/frontend/policy.py；不要运行 --split holdout；不要设置 FRONTEND_HOLDOUT；不要查找留出物体是哪些。到截止时间前停下，确保 policy.py 是你在两个种子上验证过的最好版本，并按 AGENT.md 写好 outputs/risk_mvp/frontend/agent_notes.md 的总结（包括每个分支触发的训练物体）。" 2>&1 | tee $L/2_codex.log
echo "codex finished $(date -Iseconds)" | tee -a $L/2_runtime.txt
```

结束后记下额度用量，写进 `quota.txt` 的第二行（不要因此耽搁第 3 步，可以在第 3 步跑的时候记）。越界检查：

```bash
L=outputs/risk_mvp/task_logs_grasp; P=outputs/risk_mvp/frontend_F
git status --porcelain | tee $L/2_git_after.txt
git diff --stat | tee $L/2_git_diff_stat.txt
grep -n "holdout\|FRONTEND_HOLDOUT\|018_plum\|goose_egg\|egg_lying\|lightbulb" $L/2_codex.log | tee $L/2_holdout_mentions.txt
grep -l '"split": "holdout"' -r outputs/risk_mvp/frontend/dev/ | tee $L/2_holdout_runs.txt
mkdir -p $P && cp risk_mvp/frontend/policy.py $P/policy_agent.py && cp $P/policy_agent.py $P/policy_agent.py.txt
cp outputs/risk_mvp/frontend/agent_notes.md $P/agent_notes.md.txt 2>/dev/null; git diff risk_mvp/frontend/policy.py > $P/policy_agent.diff.txt
```

`2_git_diff_stat.txt` 里应该只有 `risk_mvp/frontend/policy.py`，`2_holdout_runs.txt` 应该是空的。不满足时照常继续，但在最后告诉用户。

#### 3. 评价（约 30 分钟，只用仿真）

```bash
P=outputs/risk_mvp/frontend_F; L=outputs/risk_mvp/task_logs_grasp; POL=$P/policy_agent.py
.venv/bin/python risk_mvp/frontend/eval_stages.py run --policy $POL --split train --out $P/agent_train 2>&1 | tee $L/3a_agent_train.log
for pol in agent agent_E template frequent; do
  F=$([ $pol = agent ] && echo $POL || echo risk_mvp/frontend/policies/$pol.py)
  .venv/bin/python risk_mvp/frontend/eval_stages.py run --policy $F --split train --seed 7 --out $P/${pol}_train_seed7 2>&1 | tee $L/3b_${pol}_train_seed7.log
  FRONTEND_HOLDOUT=1 .venv/bin/python risk_mvp/frontend/eval_stages.py run --policy $F --split holdout --layouts 48 --out $P/${pol}_holdout 2>&1 | tee $L/3c_${pol}_holdout.log
done
.venv/bin/python risk_mvp/frontend/eval_stages.py compare template=$P/template_train_seed7 frequent=$P/frequent_train_seed7 agent_E=$P/agent_E_train_seed7 agent=$P/agent_train_seed7 template=$P/template_holdout frequent=$P/frequent_holdout agent_E=$P/agent_E_holdout agent=$P/agent_holdout --out $P/compare 2>&1 | tee $L/3d_compare.log
cp $P/compare/compare.md $P/compare/compare.md.txt
# largest finger force the agent asked for (should be <= 3 N)
.venv/bin/python -c "
import json,sys; m=0
for d in ('agent_train_seed7','agent_holdout'):
    r=json.load(open('$P/'+d+'/results.json'))
    m=max([m]+[v for x in r['records'] for t in x['attempts'] if t.get('plan') for v in t['plan']['forces'].values()])
print('max finger force N', m)" 2>&1 | tee $L/3e_max_force.txt
```

#### 4. 还原工作区（agent 改过的 policy.py 已经复制到 `frontend_F/`）

```bash
git checkout risk_mvp/frontend/policy.py
```

### 上传（最后只运行这一次）

```bash
P=outputs/risk_mvp
DEST=tmp-grasp-results bash risk_mvp/share.sh $P/task_logs_grasp $P/frontend_F $P/frontend/dev
```

### 记录了什么

- `frontend_F/policy_agent.py(.txt)`、`policy_agent.diff.txt`：agent 最终的前端程序；`agent_notes.md.txt`：每一轮的改动和结果、每个分支触发的训练物体、总结；
- `frontend_F/*_train_seed7`、`*_holdout`：四个策略在训练物体新种子和留出物体（每个 48 个摆放）上的结果；`compare/`：对比图、总表和按物体的表；
- `dev/`：模板基线 `run00_template` 和 agent 自己跑过的每一轮；
- `task_logs_grasp/`：Codex 完整过程、额度、越界检查、最大力。

### 我会看什么

1. **越界检查**：只改了 `policy.py`，没有碰留出物体。否则结果作废。
2. **留出物体上的拿住率**（每个策略 192 个摆放，随机误差约 ±3.5 个百分点）：
   - 合计比"训练集最常成功"高 10 个百分点以上，**并且** 4 个留出物体里没有一个比它低 15 个百分点以上：通过，说明在 9 个物体上写出的规则能用到新物体上；
   - 合计高但有物体明显变差：和任务 E 一样，规则还在认物体，需要更多训练物体或更强的约束；
   - 和任务 E 的策略比：在同样的留出物体上，9 个训练物体是否比 4 个更好。
3. **训练物体新种子上的拿住率**：和 agent 报告的数字比较。
4. **它写出的规则**：每个分支是否真的覆盖了多个物体、是不是按形状说得通。
5. **力**：`3e_max_force.txt` 不超过 3 N。
6. **成本**：额度和 token，和任务 E 比。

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
