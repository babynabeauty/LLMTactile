# v1 全流程命令

新增场景入口：试管插入 `tube_insert`、USB 插入 `usb_insert`，预览与启动方式见
[场景说明](SCENES.zh-CN.md)。下列 V1 流程仍针对原有抓取任务。

在仿真机的仓库根目录执行。方案见 `PLAN_v1.md`。

三路策略相机统一使用 `sources/cameras/rgb_intrinsics_20261208.json` 中的 RGB 内参；真机深度流应保留自身内参；真机入口需单独部署和验证。范围及验证见 [相机参数说明](../docs/camera_calibration_20261211.md)。

## 0. 准备

```bash
uv pip install --python .venv/bin/python --no-deps -r ur7e_xhand_sim/residual_rl/requirements.txt
```

```bash
.venv/bin/python -m pytest -q ur7e_xhand_sim/residual_rl
```

示范位置改到了 (−0.50, −0.133) m。先渲染一次，在 `outputs/platform_preview/contact_sheet.png` 里确认三个相机都拍得到物体：

```bash
.venv/bin/python ur7e_xhand_sim/preview_environment.py --output outputs/platform_preview
```

## 1. 示范：每个物体（1×）× 手型一条

参数文件命名为 `物体_手型.json`，如 `configs/v1/demos/cuboid_pinch.json`：

```json
{
  "object_id": "cuboid",
  "object_spec": {"shape": "cuboid", "size_m": [0.045, 0.06, 0.045]},
  "hand_shape": "pinch",
  "palm_offset_m": [0.0, 0.0, 0.0],
  "palm_quaternion_wxyz": [1.0, 0.0, 0.0, 0.0],
  "open_hand_rad": [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
  "closed_hand_rad": [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
  "grip_gain": 1.0
}
```

四种物体：

| `object_id` | `object_spec` |
|---|---|
| `cuboid` | `{"shape": "cuboid", "size_m": [0.045, 0.06, 0.045]}` |
| `hex_prism` | `{"shape": "hex_prism", "across_flats_m": 0.045, "height_m": 0.045}` |
| `cylinder` | `{"shape": "cylinder", "radius_m": 0.0225, "height_m": 0.09}` |
| `sphere` | `{"shape": "sphere", "radius_m": 0.0225}` |

`hand_shape`：`pinch` / `tripod` / `wrap`。`palm_offset_m`：对准时手掌相对物体中心的偏移（世界系）。手部 12 个关节按 `build_assets.HAND_JOINTS` 的顺序。调参数直到退出码为 0；输出目录须不存在，每个组合只留一个成功目录。每种手型至少要有 2 种物体成功。

```bash
.venv/bin/python ur7e_xhand_sim/v1_demo.py --spec configs/v1/demos/cuboid_pinch.json --output outputs/v1/demos/cuboid_pinch


采集方块的成功示范，三种手型
for s in pinch tripod wrap; do .venv/bin/python ur7e_xhand_sim/v1_demo.py --spec configs/v1/demos/cuboid_$s.json --output outputs/v1/demos_v3/cuboid_$s; done

```


```bash
for f in configs/v1/demos/*.json; do b=$(basename $f .json); for s in 0.85 1.15; do
  .venv/bin/python ur7e_xhand_sim/v1_demo.py --spec $f --scale $s --output outputs/v1/size_check/${b%_*}_x${s/./}_${b##*_}
done; done
```

```bash
grep -l 'before close' outputs/v1/size_check/*/score.json
```

列出的目录名（如 `cuboid_x115_wrap`）写进第 3 步配置的 `skip`；其他失败不用管。

## 2. 冒烟测试：用示范本身当 base

```bash
.venv/bin/python -m ur7e_xhand_sim.residual_rl.v1_bases --libraries outputs/v1/demos/*/bases.json --output outputs/v1/smoke/experiment.json
```

示范验收（零残差、50 g、摩擦 0.8 重放，每条都应成功）：

```bash
.venv/bin/python -m ur7e_xhand_sim.residual_rl.v1_eval --experiment-json outputs/v1/smoke/experiment.json --output outputs/v1/smoke/replay --split train --base-only --materials '[[0.05, 0.8]]' --levels 4
```

```bash
.venv/bin/python -m ur7e_xhand_sim.residual_rl.v1_train --experiment-json outputs/v1/smoke/experiment.json --output outputs/v1/smoke/train --smoke
```

## 3. 采集 base：BasePolicyV1 + Astra

`configs/v1/collect.json`：

```json
{
  "demos": ["outputs/v1/demos/cuboid_pinch/demo.json", "outputs/v1/demos/cuboid_tripod/demo.json"],
  "scales": [0.85, 1.15],
  "skip": [],
  "unseen": [
    {"object_id": "cube45", "near": "cuboid", "object_spec": {"shape": "cube", "side_m": 0.045}},
    {"object_id": "cylinder35", "near": "cylinder", "object_spec": {"shape": "cylinder", "radius_m": 0.0175, "height_m": 0.07}},
    {"object_id": "cuboid120", "near": "cuboid", "object_spec": {"shape": "cuboid", "size_m": [0.054, 0.072, 0.054]}}
  ],
  "train_placements": 10, "test_placements": 4, "edge_placements": 3, "unseen_placements": 10,
  "xy_range_m": 0.10, "edge_range_m": 0.15, "yaw_range_deg": 10, "seed": 1
}
```

- `demos`：列出所有成功示范。
- `scales`：每个示范物体缩放后也采训练、测试位置，不采边缘位置。
- `skip`：第 1 步尺寸检查中 close 前已接触的组合；其他抓取失败不跳过。
- `unseen`：`near` 填最接近的见过物体，该物体的每种手型都会测。

物体离桌边不到 2 cm 时，规划会直接报错。

先试跑 5 次（耗时见输出的 `wall_s`），再并行跑完。同一输出目录会跳过已完成的任务，加 `--retry-errors` 重跑出错的。

```bash
.venv/bin/python ur7e_xhand_sim/v1_collect.py --config configs/v1/collect.json --output outputs/v1/collect --limit 5
```

```bash
.venv/bin/python ur7e_xhand_sim/v1_collect.py --config configs/v1/collect.json --output outputs/v1/collect --workers 4
```

## 4. 标注 S/R/U

```bash
.venv/bin/python -m ur7e_xhand_sim.residual_rl.v1_label --collection outputs/v1/collect --output outputs/v1/labels
```

输出 `label_counts.json`（含回放与采集不一致而剔除的数目）、每个物体 × 手型的 base 库、`experiment_train.json`、`experiment_test.json`。

## 5. 训练：3 种子 × 3 方法 × 2 阶段

```bash
.venv/bin/python -m ur7e_xhand_sim.residual_rl.v1_train --experiment-json outputs/v1/labels/experiment_train.json --dry-run
```

先测 60 Hz 的开销：单跑几次 rollout 和更新（12 个 lane 时 30720 步是 5 次）。

```bash
.venv/bin/python -m ur7e_xhand_sim.residual_rl.v1_train --experiment-json outputs/v1/labels/experiment_train.json --output outputs/v1/cost_check --stage stage1 --total-timesteps 30720
```

看 `outputs/v1/cost_check/status.json`：`wall_s` 是四项耗时（秒）——`physics` 物理步和接触读取、`env_other` 环境里的其余计算、`policy_and_buffer` 策略推理和 rollout 存储、`update` PPO 更新；`peak_rss_gb` 是峰值内存。怎么据此决定见方案 §11。

```bash
.venv/bin/python -m ur7e_xhand_sim.residual_rl.v1_train --experiment-json outputs/v1/labels/experiment_train.json --output outputs/v1/train --suite
```

已完成的阶段会跳过；中断后先删掉没跑完的 `seed*_*_stage*` 目录，再跑同一命令。

## 6. 评估：测试 base（含没见过的物体）

```bash
.venv/bin/python -m ur7e_xhand_sim.residual_rl.v1_eval --experiment-json outputs/v1/labels/experiment_test.json --output outputs/v1/eval/base_only --base-only
```

```bash
.venv/bin/python -m ur7e_xhand_sim.residual_rl.v1_eval --experiment-json outputs/v1/labels/experiment_test.json --output outputs/v1/eval/fixed_gains --fixed-gains 1 2 3
```

```bash
for s in 1 2 3; do for m in tactile no_tactile tactile_no_level; do
  .venv/bin/python -m ur7e_xhand_sim.residual_rl.v1_eval --experiment-json outputs/v1/labels/experiment_test.json \
    --output outputs/v1/eval/seed${s}_${m} --method $m \
    --checkpoint outputs/v1/train/seed${s}_${m}_stage2/final_model.zip
done; done
```

结果在各输出目录的 `summary.json`。

## 协调接近的两指示范（2026-11-03）

按更新后的用户要求，`v1_demo.py` 不再先在原地完成手型：从初始张开姿态出发，
接近路径上逐步插值到轻微闭合的 `open_hand_rad`，到预抓取位置后才进入 `close`。
`close_translation_m` 可指定正式闭合时的手掌位移（世界坐标系，最长 0.1 m）；
缺省为零。`palm_offset_m` 指的是 **close 开始前的预抓取位置**。
BasePolicyV1 同步读取此位移；小模型仍从 close 开始接管手指残差。

**合拢改为先下降、再原地合拢（2026-11-03）：** 原参数在 close 时让手掌下降 0.05 m，手指碰到物体后手臂还在下压，第 1–3 档全部在合拢时捏碎。重新生成示范前，把 `configs/v1/demos/cuboid_*.json` 里 `palm_offset_m` 的第三个值减 0.05，`close_translation_m` 设为 `[0, 0, 0]`，最终抓取位置不变。如果预抓取手型下降时碰到物体或桌面，就把 `open_hand_rad` 调得更张开。先跑一个示范并按第 2 步做零残差回放，成功后再重采 base、重新标注。合拢时手指刚碰到物体会有 20–60 N 的短暂冲击，离桌后回落到 5–11 N；这一下留给小模型，不调慢 base 的合拢。

```bash
.venv/bin/python ur7e_xhand_sim/v1_demo.py \
  --spec configs/v1/demos/cuboid_pinch.json \
  --output outputs/v1/demos/cuboid_pinch
.venv/bin/python ur7e_xhand_sim/replay_demo_video.py \
  --demo outputs/v1/demos/cuboid_pinch \
  --output outputs/v1/demos/cuboid_pinch/video
```

输出目录必须不存在。视频由独立的关节指令回放生成，不重新运行 IK，也不移动物体。
示范按 V1 成功判据验收：物体离桌 ≥2 cm 后在手里静止满 2 s（相对手掌平移 ≤2 mm、转动 ≤10°，有对握支撑），此前没掉落（位移 ≤3 cm）。`score.json` 的 `v1_outcome` 给出结果或失败原因，`longest_stable_s` 是最长静止时长。

**base 执行器与示范对齐（2026-11-04）：** BasePolicyV1 原来每个技能都从实际（下垂的）手腕位姿重新规划，合拢一开始手腕就下沉，拇指碰桌。现在每段移动都从上一段的指令位姿出发；align 后张开的手在预抓取位置停 1.5 s，用示范的积分增益消除下垂，之后修正量不变。示范导出的 `object_center_in_palm_m` 改用指令手掌姿态，此前导出的示范要用同一参数重跑一次（动作不变，`control.jsonl` 应与原来相同），再重新采集 base。

## 已采集 base 的零残差回放视频

使用实际 `V1VecEnv` 评估并录制单条 base，原始数据的训练/测试划分不变：

```bash
.venv/bin/python -m ur7e_xhand_sim.residual_rl.v1_replay_video \
  --collection outputs/v1/BASE_cuboid_v1_batch01 \
  --run-id cuboid_pinch_train_000 \
  --output outputs/v1/BASE_cuboid_v1_batch01/zero_residual_replay/cuboid_pinch_train_000
```

每条使用一个独立进程，输出目录必须不存在。按原始物体姿态重放接近前缀，随后采用
V1 标准的闭合前状态恢复（速度清零），以 60 Hz 控制、300 Hz 物理步执行零残差。
质量固定 50 g、摩擦 0.8、不可碎，保留轨迹记录的增益。视频含三相机及手部近景，
15 fps、原速播放，在自动重置前记录终止画面；评估失败会按标准提前终止。

输出 `replay.mp4`、`validation.json`、`frames.jsonl`、来源哈希和关键截图。
`validation.json` 中的 `episode_metrics` 是同一次回放的 V1 指标；成功率不能与仅检查
抬起保持的采集评分混用。此命令不执行残差修复搜索，也不写入正式 S/R/U 库。
