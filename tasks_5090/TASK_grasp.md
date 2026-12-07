# 5090 任务：抓取选择线

> 本文件只放抓取选择（`risk_mvp/grasp/`，Astra 选择抓法）这条线的任务。风险模型线（CensorBayes / CensorFormer）的任务在 `tasks_5090/TASK_risk.md`，两者互不覆盖。
> 编号带 `grasp`，和风险模型线的编号区分。从任务 D 起，结果上传到 `tmp-grasp-results/`（风险模型线仍用 `tmp_results/`）。文件开头是**当前任务**，执行这一节即可；后面的"已完成任务"只是记录，不要再执行。

---

## 当前任务：2026-12-07-grasp-H

- 发布者：云端 Claude 会话（抓取线）
- 执行者：5090 上的 agent（或你本人）
- 这条线单独验证"抓取程序 + 力模块"端到端，不涉及 CensorFormer / CensorBayes。力模块只读用风险模型线的 `allocator.py`、`prior.py`、`damage.py`，不改它们，也不改 `TASK_risk.md`。

### 规则

1. 先 `git pull`，然后严格按顺序执行下面的步骤。pull 之前照旧看一眼：`git fetch github && git diff --stat HEAD github/main`；如果涉及风险模型线正在运行的文件，等那边跑完再 pull。
2. 每一步的输出都用 `tee` 写进日志，日志目录是 `outputs/risk_mvp/task_logs_grasp`。某一步失败时，**不要修改代码**：记下失败的步骤，继续执行其他步骤，最后照常上传。第 1 步试跑不通过时**停下来问用户**。
3. 第 2 步会调用 Codex 问 Astra（17 个物体 × 3 次，只看图回答，不写代码），消耗少量订阅额度。前后各记一次额度，写进 `outputs/risk_mvp/task_logs_grasp/quota.txt`。
4. 最后只运行一次上传，结果上传到 `tmp-grasp-results/`（`DEST=tmp-grasp-results`）。上传过滤掉的 `.py`、`.md` 文件另存一份 `.txt`。
5. 上传成功后告诉用户"任务 2026-12-07-grasp-H 已完成"。

### 目的（约 1 小时）

任务 G 在"力给够"（评价器按真实质量和摩擦给力，部署时拿不到）的条件下学出了抓取程序 `policies/agent_G.py`。这次第一次跑**端到端**：同一个抓取程序，力换成部署时真能得到的，成功 = **拿住并且没压坏**。比较两种力：

1. **固定默认力**（`--hold plan`）：抓取程序自己的力，拇指 / 食指 / 中指 2 / 1 / 1 N（包裹按其设定），对所有物体一样；
2. **模块 B**（`--hold moduleB`）：Astra 看照片和测得的尺寸，估计物体质量和指尖能承受的力范围 → 信念（每根手指处的损坏阈值为对数正态，中位数 = 范围的几何平均，σ = 0.5）→ 分力器（风险线的 `allocator.Allocator`，`risk` 模式）。所有施力手指都碰到物体后，用指尖测到的接触点和法向建立问题，每 4 个控制步按物体当前姿态重新求解：在 μ̂ = 0.5、滑动裕量 ×2 下托住"估计质量 × 1.1"的重力，损坏概率 ≤ 5%，每指 ≤ 8 N，总力最小。**不用真实质量、摩擦和阈值。**

压坏的判断（两种条件都一样）：每个摆放抽一个隐藏阈值（在物体类别的范围内按对数均匀抽，例如软水果 0.5–2 N、纸杯 0.4–1.5 N、面包 3–15 N），任何一根手指的法向力连续 3 个控制步超过它就算压坏（结果 `broke`，不算拿住）。

物体：训练 12 个（新种子 7，每个 24 个摆放）；留出 4 个（每个 48 个摆放），**芝麻圈换成 semmel**（31.6 mm 高，和训练面包相近；芝麻圈只有 21 mm，任务 G 里 47/48 次手指没碰到，是姿态问题，不是力的问题）。面包仍是刚体（只用形状，会变形的面包以后再接）。

预期：固定默认力两头出错：重物（汤罐 349 g、玻璃杯、茶杯、横放鹅蛋）提起时滑脱；脆弱物体（纸杯、草莓、桃、李子、灯泡）被 2 N 压坏。模块 B 应该在两头都更好。

代码改动（云端已完成，39 个测试通过；Genesis 里还没跑过，所以第 1 步先试跑）：

- `risk_mvp/frontend/moduleb.py`（新）：力模块；
- `risk_mvp/frontend/astra_props.py`（新）：渲染照片、问 Astra 质量和安全力，写 `outputs/risk_mvp/frontend/astra_props.json`；
- `risk_mvp/grasp/episode.py`：可选的 `on_tick` 回调（每个控制步，读完接触之后），不传时和原来完全一样；
- `harness.py`：留出面包换成 `bread_semmel_rigid`；`hold='moduleB'`；`damage=True` 时按每个摆放的隐藏阈值判压坏，结果 `broke`；每次尝试记录 `threshold_N`、`max_finger_N`、`damage_event`、`force_module`；
- `eval_stages.py`：`--damage`、`--astra`；
- `risk_mvp/grasp/__init__.py`：注册 `bread_semmel_rigid`；新增 `policies/agent_G.py`（任务 G 的程序，原样复制）。

### 步骤

```bash
cd ~/Documents/ChatGPT/Shiqi/tactile-genesis
git pull --no-rebase --no-edit github main
L=outputs/risk_mvp/task_logs_grasp
mkdir -p $L && rm -f $L/*
rm -rf outputs/risk_mvp/frontend_H outputs/risk_mvp/frontend/astra outputs/risk_mvp/frontend/astra_props.json
.venv/bin/python -c "import cvxpy, clarabel; print('cvxpy', cvxpy.__version__)" 2>&1 | tee $L/0_cvxpy.log
.venv/bin/python -m pytest -q risk_mvp/tests/test_frontend.py risk_mvp/tests/test_grasp.py 2>&1 | tee $L/0_tests.log
```

#### 1. 试跑（约 3 分钟）

先用一个手写的估计（不是 Astra 的）在两个物体、各 4 个摆放上跑通两种力，确认力模块在 Genesis 里能跑、会分出力。

```bash
L=outputs/risk_mvp/task_logs_grasp; P=outputs/risk_mvp/frontend_H; POL=risk_mvp/frontend/policies/agent_G.py
mkdir -p $P
echo '{"015_peach": {"mass_kg": 0.04, "safe_force_N": [0.5, 2]}, "005_tomato_soup_can": {"mass_kg": 0.35, "safe_force_N": [30, 80]}}' > $P/smoke_astra.json
for h in plan moduleB; do
  .venv/bin/python risk_mvp/frontend/eval_stages.py run --policy $POL --split train --objects 015_peach 005_tomato_soup_can --layouts 4 --hold $h --damage --astra $P/smoke_astra.json --out $P/smoke_$h 2>&1 | tee $L/1_smoke_$h.log
done
.venv/bin/python -c "
import json
r = json.load(open('$P/smoke_moduleB/results.json'))
for x in r['records']:
    t = x['attempts'][-1]
    print(x['object'], t['outcome'], 'thr', round(t.get('threshold_N', -1), 2), 'max', t.get('max_finger_N'), t.get('force_module'))
" 2>&1 | tee $L/1_smoke_check.txt
```

**通过**：两次都跑完；`1_smoke_check.txt` 里每个摆放都有 `force_module`，而且至少大多数是 `allocated: True`，桃的力明显小于汤罐的力。不通过就停下来，把日志给用户。

#### 2. Astra 估计质量和安全力（约 15 分钟）

```bash
L=outputs/risk_mvp/task_logs_grasp
.venv/bin/python risk_mvp/frontend/astra_props.py render 2>&1 | tee $L/2a_render.log
.venv/bin/python risk_mvp/frontend/astra_props.py ask --repeats 3 2>&1 | tee $L/2b_ask.log
cp outputs/risk_mvp/frontend/astra_props.json outputs/risk_mvp/frontend_H/astra_props.json
# Astra's estimate next to the truth (only printed here, the force module never reads the truth)
.venv/bin/python -c "
import json, sys; sys.path.insert(0, '.')
import risk_mvp.grasp
from risk_mvp import objects as O
a = json.load(open('outputs/risk_mvp/frontend/astra_props.json'))
for o, v in a.items():
    c = O.CATALOG[o]; lo, hi = O.CATEGORIES[c['category']]
    print(f'{o:28s} mass Astra {v[\"mass_kg\"]*1000:6.0f} g  true {c[\"mass_kg\"]*1000:5.0f} g | safe force Astra {v[\"safe_force_N\"][0]:5.1f}-{v[\"safe_force_N\"][1]:5.1f} N  true range {lo:5.1f}-{hi:5.1f} N  ({v[\"name\"]})')
" 2>&1 | tee $L/2c_astra_vs_truth.txt
```

#### 3. 端到端评价（约 30 分钟，只用仿真）

```bash
L=outputs/risk_mvp/task_logs_grasp; P=outputs/risk_mvp/frontend_H; POL=risk_mvp/frontend/policies/agent_G.py; A=$P/astra_props.json
for h in plan moduleB; do
  .venv/bin/python risk_mvp/frontend/eval_stages.py run --policy $POL --split train --seed 7 --hold $h --damage --astra $A --out $P/${h}_train_seed7 2>&1 | tee $L/3a_${h}_train_seed7.log
  FRONTEND_HOLDOUT=1 .venv/bin/python risk_mvp/frontend/eval_stages.py run --policy $POL --split holdout --layouts 48 --hold $h --damage --astra $A --out $P/${h}_holdout 2>&1 | tee $L/3b_${h}_holdout.log
done
.venv/bin/python risk_mvp/frontend/eval_stages.py compare plan=$P/plan_train_seed7 moduleB=$P/moduleB_train_seed7 plan=$P/plan_holdout moduleB=$P/moduleB_holdout --out $P/compare 2>&1 | tee $L/3c_compare.log
cp $P/compare/compare.md $P/compare/compare.md.txt
# per object: held (and not broken) / broken / dropped, the forces used
.venv/bin/python -c "
import json, numpy as np
for sp in ('train_seed7', 'holdout'):
    for h in ('plan', 'moduleB'):
        r = json.load(open('$P/'+h+'_'+sp+'/results.json'))
        print(f'== {h} {sp}')
        for o in r['objects']:
            last = [x['attempts'][-1] for x in r['records'] if x['object'] == o]
            oc = [t['outcome'] for t in last]; n = len(oc)
            drop = sum(c in ('lost_lift', 'lost_hold', 'no_lift') for c in oc)
            mx = [t['max_finger_N'] for t in last if t.get('max_finger_N') is not None]
            th = [t['forces_used']['thumb'] for t in last if t.get('forces_used')]
            print(f'  {o:28s} held {oc.count(\"held\")/n:4.0%}  broke {oc.count(\"broke\")/n:4.0%}  dropped {drop/n:4.0%}  other {(n-oc.count(\"held\")-oc.count(\"broke\")-drop)/n:4.0%} | thumb target median {np.median(th) if th else float(\"nan\"):5.2f} N  max finger force median {np.median(mx) if mx else float(\"nan\"):5.2f} N')
" 2>&1 | tee $L/3d_per_object.txt
```

### 上传（最后只运行这一次）

```bash
P=outputs/risk_mvp
DEST=tmp-grasp-results bash risk_mvp/share.sh $P/task_logs_grasp $P/frontend_H $P/frontend/astra
```

### 记录了什么

- `frontend_H/smoke_*`、`task_logs_grasp/1_smoke_check.txt`：试跑；
- `frontend_H/astra_props.json`、`frontend/astra/`（照片、每次回答、日志）、`task_logs_grasp/2c_astra_vs_truth.txt`：Astra 的估计和真实值对照；
- `frontend_H/{plan,moduleB}_{train_seed7,holdout}`：两种力在训练物体（新种子 7，各 24 个摆放）和留出物体（各 48 个摆放）上的结果，每次尝试有隐藏阈值、最大指力、是否压坏、力模块每次求解的力；
- `compare/`：对比图和按物体的表；`task_logs_grasp/3d_per_object.txt`：每个物体拿住 / 压坏 / 掉落的比例和用的力。

### 我会看什么

1. **主结果**：成功（拿住且没压坏）率，模块 B 对比固定默认力，训练物体和留出物体分开看（留出 192 个摆放，随机误差约 ±3.5 个百分点）。
2. **两头**：固定默认力的失败是不是分成"重物掉落"和"脆弱物体压坏"两类；模块 B 是否两类都减少，还是用一类换另一类。
3. **Astra 估计的作用**：成功率低的物体，是 Astra 估错了（质量或安全力，看 `2c`），还是分力器 / 接触本身的问题（估计对了仍然失败）。
4. **semmel**：力对不对，以及姿态是否像训练面包一样能抓到。

---

## 已完成任务（记录，不要再执行）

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
