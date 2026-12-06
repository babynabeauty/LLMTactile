# 5090 任务：抓取选择线

> 本文件只放抓取选择（`risk_mvp/grasp/`，Astra 选择抓法）这条线的任务。风险模型线（CensorBayes / CensorFormer）的任务在 `tasks_5090/TASK_risk.md`，两者互不覆盖。
> 编号带 `grasp`，和风险模型线的编号区分。从任务 D 起，结果上传到 `tmp-grasp-results/`（风险模型线仍用 `tmp_results/`）。文件开头是**当前任务**，执行这一节即可；后面的"已完成任务"只是记录，不要再执行。

---

## 当前任务：2026-12-06-grasp-E

- 发布者：云端 Claude 会话（抓取线）
- 执行者：5090 上的 agent（或你本人）
- 这条线单独验证"让编码 agent 改写抓取前端"，不涉及 CensorFormer / CensorBayes 和分力器。

### 规则

1. 先 `git pull`，然后严格按顺序执行下面的步骤。pull 之前照旧看一眼：`git fetch github && git diff --stat HEAD github/main`；如果涉及风险模型线正在运行的文件，等那边跑完再 pull。
2. 每一步的输出都用 `tee` 写进日志，日志目录是 `outputs/risk_mvp/task_logs_grasp`。某一步失败时，**不要修改代码**：记下失败的步骤，继续执行其他步骤，最后照常上传。
3. **这次会调用 Codex，消耗订阅额度**（预计 1 小时）。第 1 步开始前和第 2 步结束后，各记一次 Codex 的额度用量（在 codex 里用 `/status`，或看网页上的用量页），写进 `outputs/risk_mvp/task_logs_grasp/quota.txt`。
4. 第 1 步（试跑）不通过时**停下来问用户**，不要自己放宽 Codex 的沙盒权限。
5. 最后只运行一次上传，结果上传到 `tmp-grasp-results/`（`DEST=tmp-grasp-results`）。
6. 上传成功后告诉用户"任务 2026-12-06-grasp-E 已完成"。

### 目的（约 1.5 小时，其中 Codex 1 小时）

任务 D 的结果：

- 评价工具正常，回归测试通过；一次完整的训练评价只要约 1.5 分钟，agent 一小时可以改二三十轮；
- 训练物体上模板拿住 40%，在 30%–70% 之间，有提升空间；所有摆放都够得到物体，失败几乎全在"碰到"和"拿住"：最常见的是**拇指在合拢中丢失**（玻璃杯、茶杯）和**拇指始终没碰到**（草莓）；
- 留出物体上模板 17%，训练集最常成功的抓法 44%。

这次让 **1 个 Codex agent** 按 `risk_mvp/frontend/AGENT.md` 只改 `risk_mvp/frontend/policy.py`，限时约 55 分钟。结束后由任务脚本（不是 agent）在训练物体的新种子和留出物体上评价，留出物体每个用 48 个摆放，两个基线在同样的摆放上重跑。

### 步骤

```bash
cd ~/Documents/ChatGPT/Shiqi/tactile-genesis
git pull --no-rebase --no-edit github main
mkdir -p outputs/risk_mvp/task_logs_grasp && rm -f outputs/risk_mvp/task_logs_grasp/*
mkdir -p outputs/risk_mvp/frontend && rm -rf outputs/risk_mvp/frontend/dev outputs/risk_mvp/frontend/agent_notes.md
.venv/bin/python -m pytest -q risk_mvp/tests/test_frontend.py 2>&1 | tee outputs/risk_mvp/task_logs_grasp/0_tests.log
git status --porcelain | tee outputs/risk_mvp/task_logs_grasp/0_git_before.txt
```

记下额度用量（规则 3），写进 `quota.txt` 的第一行。

#### 1. 试跑（约 3 分钟）：Codex 能否在它的沙盒里跑仿真

```bash
codex exec --sandbox workspace-write "在仓库根目录运行这条命令并报告最后 3 行输出，不要修改任何文件：.venv/bin/python risk_mvp/frontend/eval_stages.py run --policy risk_mvp/frontend/policy.py --split train --objects teacup --layouts 4 --out outputs/risk_mvp/frontend/dev/probe" 2>&1 | tee outputs/risk_mvp/task_logs_grasp/1_codex_probe.log
ls outputs/risk_mvp/frontend/dev/probe/results.json
```

（2026-12-06：这台机器的 Codex CLI 不支持 `--full-auto`，已改为 `--sandbox workspace-write`，用户已同意。）

最后的 `ls` 能找到 `results.json` 才算通过。找不到（例如沙盒挡住了 GPU 或缓存目录），**停下来，把 `1_codex_probe.log` 的末尾给用户看**，由用户决定是否改用 `--sandbox danger-full-access`。

#### 2. Codex 改写前端（限时约 55 分钟）

```bash
DEADLINE=$(date -d '+55 min' '+%H:%M')
timeout 65m codex exec --sandbox workspace-write "阅读 risk_mvp/frontend/AGENT.md 并严格照做。截止时间是今天 $DEADLINE（本机时间，用 date 查看）。只允许修改 risk_mvp/frontend/policy.py；不要运行 --split holdout；不要设置 FRONTEND_HOLDOUT。到截止时间前停下，确保 policy.py 是你验证过的最好版本，并按 AGENT.md 写好 outputs/risk_mvp/frontend/agent_notes.md 的总结。" 2>&1 | tee outputs/risk_mvp/task_logs_grasp/2_codex.log
```

结束后记下额度用量，写进 `quota.txt` 的第二行。然后检查 agent 有没有越界：

```bash
L=outputs/risk_mvp/task_logs_grasp
git status --porcelain | tee $L/2_git_after.txt
git diff --stat | tee $L/2_git_diff_stat.txt
grep -n "holdout\|FRONTEND_HOLDOUT" $L/2_codex.log | tee $L/2_holdout_mentions.txt
mkdir -p outputs/risk_mvp/frontend_E && cp risk_mvp/frontend/policy.py outputs/risk_mvp/frontend_E/policy_agent.py
cp outputs/risk_mvp/frontend/agent_notes.md outputs/risk_mvp/frontend_E/ 2>/dev/null; git diff risk_mvp/frontend/policy.py > outputs/risk_mvp/frontend_E/policy_agent.diff.txt
```

`2_git_diff_stat.txt` 里应该只有 `risk_mvp/frontend/policy.py`。有其他文件被改动，照常继续，但在最后告诉用户。

#### 3. 评价（约 10 分钟，只用仿真）

```bash
P=outputs/risk_mvp/frontend_E; L=outputs/risk_mvp/task_logs_grasp
POL=$P/policy_agent.py
.venv/bin/python risk_mvp/frontend/eval_stages.py run --policy $POL --split train --out $P/agent_train 2>&1 | tee $L/3a_agent_train.log
for pol in agent template frequent; do
  F=$([ $pol = agent ] && echo $POL || echo risk_mvp/frontend/policies/$pol.py)
  .venv/bin/python risk_mvp/frontend/eval_stages.py run --policy $F --split train --seed 7 --out $P/${pol}_train_seed7 2>&1 | tee $L/3b_${pol}_train_seed7.log
  FRONTEND_HOLDOUT=1 .venv/bin/python risk_mvp/frontend/eval_stages.py run --policy $F --split holdout --layouts 48 --out $P/${pol}_holdout 2>&1 | tee $L/3c_${pol}_holdout.log
done
.venv/bin/python risk_mvp/frontend/eval_stages.py compare template=$P/template_train_seed7 frequent=$P/frequent_train_seed7 agent=$P/agent_train_seed7 template=$P/template_holdout frequent=$P/frequent_holdout agent=$P/agent_holdout --out $P/compare 2>&1 | tee $L/3d_compare.log
```

#### 4. 还原工作区（agent 改过的 policy.py 已经复制到 `frontend_E/`）

```bash
git checkout risk_mvp/frontend/policy.py
```

### 上传（最后只运行这一次）

```bash
P=outputs/risk_mvp
DEST=tmp-grasp-results bash risk_mvp/share.sh $P/task_logs_grasp $P/frontend_E $P/frontend/dev
```

### 记录了什么

- `frontend_E/policy_agent.py`、`policy_agent.diff.txt`：agent 最终的前端程序和它相对模板的改动；`agent_notes.md`：每一轮改了什么、结果如何、最后的总结；
- `frontend_E/*_train_seed7`、`*_holdout`：三个策略在训练物体新种子（agent 没见过的摆放）和留出物体（每个 48 个摆放）上的结果；`compare/`：对比图和表；
- `dev/`：agent 自己跑过的每一轮评价；
- `task_logs_grasp/2_codex.log`：Codex 的完整过程（末尾有 token 用量），`quota.txt`：前后的额度用量，`2_git_diff_stat.txt`、`2_holdout_mentions.txt`：越界检查。

### 我会看什么

1. **越界检查**：只改了 `policy.py`，没有碰留出物体。否则结果作废。
2. **留出物体上的拿住率**（每个策略 96 个摆放，随机误差约 ±5 个百分点）：
   - 达到"训练集最常成功"加 10 个百分点以上，并且明显超过模板：小实验通过，可以设计接上风险后端的整套实验；
   - 和"训练集最常成功"相差不到 10 个百分点：没有明显收益，看 agent 的笔记找原因（时间不够、改动只对训练物体有效，还是手本身的限制）；
   - 低于它：agent 过拟合了训练物体。
3. **训练物体新种子上的拿住率**：和 agent 自己报告的数字比较，差太多说明它在固定种子上过拟合。
4. **它写出的规则**：读 `policy_agent.py` 和笔记，看它是不是学到了可以解释、也能用到真机上的规则（例如按宽度选抓取方向、碰到前放慢、拇指先到位）。
5. **成本**：额度用了多少、token 多少，用来估算整套实验的开销。

---

## 已完成任务（记录，不要再执行）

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
