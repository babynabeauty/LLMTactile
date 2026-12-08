# 5090 任务：抓取选择线

> 本文件只放抓取选择（`risk_mvp/grasp/`，Astra 选择抓法）这条线的任务。风险模型线（CensorBayes / CensorFormer）的任务在 `tasks_5090/TASK_risk.md`，两者互不覆盖。
> 编号带 `grasp`，和风险模型线的编号区分。从任务 D 起，结果上传到 `tmp-grasp-results/`（风险模型线仍用 `tmp_results/`）。文件开头是**当前任务**，执行这一节即可；后面的"已完成任务"只是记录，不要再执行。

---

## 当前任务：2026-12-08-grasp-L

- 发布者：云端 Claude 会话（抓取线）
- 执行者：5090 上的 agent（或你本人）
- 这条线单独验证"抓取程序 + 力模块"端到端，不涉及 CensorFormer / CensorBayes，不改风险模型线的文件和 `TASK_risk.md`。

### 规则

1. 先 `git pull`，然后严格按顺序执行下面的步骤。pull 之前照旧看一眼：`git fetch github && git diff --stat HEAD github/main`；如果涉及风险模型线正在运行的文件，等那边跑完再 pull。
2. 每一步的输出都用 `tee` 写进日志，日志目录是 `outputs/risk_mvp/task_logs_grasp`。某一步失败时，**不要修改代码**：记下失败的步骤，继续执行其他步骤，最后照常上传。第 1 步的第一个评价就报错时，停下来把日志给用户。
3. **不调用 Codex**。输入用任务 I 的 `outputs/risk_mvp/frontend_I/astra_props.json` 和 `truth_props.json`。
4. 最后只运行一次上传，结果上传到 `tmp-grasp-results/`（`DEST=tmp-grasp-results`），包括 `traces/*.pkl`（合计约 15 MB）。
5. 上传成功后告诉用户"任务 2026-12-08-grasp-L 已完成"。

### 目的（约 15 分钟）

**范围**：从这次起，先在**三组不变形的物体**上验证。面包（会变形的一组）之后用 FEM 软体单独做，按 SoftVTBench 的形变标准判定（峰值形变 / 容限 ≤ 1）。

- 训练 9 个：草莓、桃、柠檬；纸杯、玻璃杯、茶杯；网球、泡沫砖、汤罐；
- 留出 3 个：李子、灯泡、横放鹅蛋。

**任务 K 的发现**（开环模块 B 的逐步记录，不算面包）：

1. **物体在手里的移动区分不了滑落**。拿住的物体也会转、会下沉几毫米：汤罐拿住时在手里转约 30°，泡沫砖移动 20 mm 以上。按位移或速度报警，误报都接近 100%。任务 J 的闭环就是因此一路加力。
2. **指尖的摩擦利用率能区分**：施力手指中，切向力 / 法向力的最大值。提起后前 10 步里，拿住的摆放约 0.2–0.4，后来松脱的约 0.5–0.7。
3. **松脱来得很快**：提起开始后 7–29 步（中位数 14 步，约 0.23 秒）。所以只能一看到摩擦利用率高就立即加力，不能等确认在滑。

**这次的闭环**（`moduleb.GripLoop`，力模式 `moduleB_grip`）：

- **起点**：任务 I 的力；
- **加力规则**：提起和保持时，每个控制步，摩擦利用率高于 0.45 就把所有手指的力乘以"利用率 / 0.45"，每步最多 ×1.3，比例不变。
- 这相当于让夹持力跟着手指感到的负载走，人手抓东西也是这样。利用率不高时不加力，力不往回降。
- **上限**：和任务 J 相同，信念中位数（重物以起点为准），每指 ≤ 25 N。

**跑什么**：闭环分别用 Astra、真值两种输入，训练 9 个和留出 3 个，一共 4 次评价，都带逐步记录。对照组都用已有结果，按同样 12 个物体重新统计，不重跑：

- 任务 H：固定默认力；
- 任务 I：开环 B + Astra、开环 B + 真值；
- 任务 J：按位移的闭环。

代码改动（云端已完成，42 个测试通过）：`moduleb.py` 加 `GripLoop`；`harness.py`、`eval_stages.py` 加 `--hold moduleB_grip`。

### 步骤

```bash
cd ~/Documents/ChatGPT/Shiqi/tactile-genesis
git pull --no-rebase --no-edit github main
L=outputs/risk_mvp/task_logs_grasp
mkdir -p $L && rm -f $L/*
rm -rf outputs/risk_mvp/frontend_L && mkdir -p outputs/risk_mvp/frontend_L
ls outputs/risk_mvp/frontend_I/*_props.json outputs/risk_mvp/frontend_I/B_*/results.json outputs/risk_mvp/frontend_H/plan_*/results.json outputs/risk_mvp/frontend_J/loop_*/results.json 2>&1 | tee $L/0_inputs.txt
.venv/bin/python -m pytest -q risk_mvp/tests/test_frontend.py risk_mvp/tests/test_grasp.py 2>&1 | tee $L/0_tests.log
```

#### 1. 闭环 × 两种输入 × 训练 / 留出（约 12 分钟，只用仿真）

```bash
L=outputs/risk_mvp/task_logs_grasp; P=outputs/risk_mvp/frontend_L; I=outputs/risk_mvp/frontend_I
POL=risk_mvp/frontend/policies/agent_G.py
TRAIN="012_strawberry 015_peach 014_lemon paper_cup glass_cup teacup 056_tennis_ball 061_foam_brick 005_tomato_soup_can"
HOLD="018_plum lightbulb goose_egg_lying"
for src in astra truth; do
  .venv/bin/python risk_mvp/frontend/eval_stages.py run --policy $POL --split train --objects $TRAIN --seed 7 --hold moduleB_grip --damage --trace --astra $I/${src}_props.json --out $P/grip_${src}_train_seed7 2>&1 | tee $L/1a_grip_${src}_train_seed7.log
  FRONTEND_HOLDOUT=1 .venv/bin/python risk_mvp/frontend/eval_stages.py run --policy $POL --split holdout --objects $HOLD --layouts 48 --hold moduleB_grip --damage --trace --astra $I/${src}_props.json --out $P/grip_${src}_holdout 2>&1 | tee $L/1b_grip_${src}_holdout.log
done
```

#### 2. 对比（1 分钟）：同样 12 个物体上的七种条件

```bash
L=outputs/risk_mvp/task_logs_grasp; P=outputs/risk_mvp/frontend_L; I=outputs/risk_mvp/frontend_I; H=outputs/risk_mvp/frontend_H; J=outputs/risk_mvp/frontend_J
.venv/bin/python -c "
import json, numpy as np
runs = dict(plan='$H/plan_', B_astra='$I/B_astra_', loopJ_astra='$J/loop_astra_', grip_astra='$P/grip_astra_',
            B_truth='$I/B_truth_', loopJ_truth='$J/loop_truth_', grip_truth='$P/grip_truth_')
for sp in ('train_seed7', 'holdout'):
    R = {k: json.load(open(v+sp+'/results.json')) for k, v in runs.items()}
    objs = R['grip_astra']['objects']
    tot = {k: [0, 0, 0, 0] for k in R}
    print(f'== {sp}: held-and-not-broken / broke / dropped / other; final thumb force; grip loop: share that raised the force, share at the limit')
    for o in objs:
        print(o)
        for k, r in R.items():
            last = [x['attempts'][-1] for x in r['records'] if x['object'] == o]
            oc = [t['outcome'] for t in last]; n = len(oc)
            drop = sum(c in ('lost_lift', 'lost_hold', 'no_lift') for c in oc)
            held, broke = oc.count('held'), oc.count('broke')
            tot[k][0] += held; tot[k][1] += n; tot[k][2] += broke; tot[k][3] += drop
            fm = [t.get('force_module') or {} for t in last]
            th = np.median([f['final_forces']['thumb'] if 'final_forces' in f else t['forces_used']['thumb'] for f, t in zip(fm, last) if t.get('forces_used')])
            extra = ''
            if any('grows' in f for f in fm):
                extra = f'  raised {np.mean([f.get(\"grows\", 0) > 0 for f in fm]):4.0%}  at limit {np.mean([f.get(\"at_limit\", False) for f in fm]):4.0%}  limit {fm[0].get(\"loop_limit_thumb_N\")}'
            print(f'   {k:12s} held {held/n:4.0%}  broke {broke/n:4.0%}  dropped {drop/n:4.0%}  other {(n-held-broke-drop)/n:4.0%}  thumb {th:5.2f}{extra}')
    print('ALL held / broke / dropped:', {k: f'{h}/{n} = {h/n:.0%} | {b/n:.0%} | {d/n:.0%}' for k, (h, n, b, d) in tot.items()})
" 2>&1 | tee $L/2_per_object.txt
git status --porcelain | tee $L/2_git_after.txt
```

### 上传（最后只运行这一次）

```bash
P=outputs/risk_mvp
DEST=tmp-grasp-results bash risk_mvp/share.sh $P/task_logs_grasp $P/frontend_L
```

### 记录了什么

- `frontend_L/grip_{astra,truth}_{train_seed7,holdout}`：闭环在 9 个训练物体（种子 7，各 24 个摆放）和 3 个留出物体（各 48 个摆放）上的结果和逐步记录。每次尝试有起点力、闭环上限、加力次数、是否加到上限、最后的力；
- `task_logs_grasp/2_per_object.txt`：同样 12 个物体上七种条件的拿住 / 压坏 / 掉落比例。

### 我会看什么

1. **闭环（按摩擦利用率）对开环 B**，同一种输入、同样 12 个物体：
   - 松脱是否明显减少；
   - 压坏有没有因此增多；
   - 本来就拿得住的物体（汤罐、网球、灯泡）有没有变差。
2. **两头冲突的物体**（桃、李子、草莓、玻璃杯、茶杯）：加到信念中位数够不够，加到上限还掉的比例。
3. **闭环 + Astra 对 闭环 + 真值**：Astra 估低时，闭环能不能补回来；估高时补不了。

## 已完成任务（记录，不要再执行）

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
