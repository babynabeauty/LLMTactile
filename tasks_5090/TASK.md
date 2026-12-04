# 5090 当前任务（每次覆盖，只保留最新一份）

- 任务编号：2026-12-04-L
- 发布者：云端 Claude 会话（读取 `tmp_results/` 的结果）
- 执行者：5090 上的 agent（或你本人）

## 规则

1. 先 `git pull`，然后严格按顺序执行下面的步骤。
2. 每一步的输出都用 `tee` 写进日志。某一步失败时，**不要修改代码**：记下失败的步骤，继续执行其他步骤，最后照常上传。
3. 最后只运行一次"上传"那一步的命令（`share.sh` 每次都会覆盖 `tmp_results/`）。
4. 上传成功后告诉用户"任务 2026-12-04-L 已完成"。

## 目的

任务 K 里，软物体的渲染图已经生成好了（`outputs/risk_mvp/soft_appearance`，不用重做），但 Astra 那一步失败了：codex 连不上 OpenAI 的服务器，返回"Please try again later. If you are using a VPN, try turning it off"的错误页（日志里有 Cloudflare 的 Ray ID）。所以训练用的还是总体分布先验。

**开始前需要用户先确认 codex 能联网**，比如检查 VPN 或代理设置。下面第 0 步会先测一次。

## 步骤

```bash
cd ~/Documents/ChatGPT/Shiqi/tactile-genesis
git pull --no-rebase --no-edit github main
mkdir -p outputs/risk_mvp/task_logs && rm -f outputs/risk_mvp/task_logs/*
```

### 0. 测试 codex 能否联网（几秒到 1 分钟）

```bash
codex exec --skip-git-repo-check "Reply with the single word: ok" 2>&1 | tail -5 | tee outputs/risk_mvp/task_logs/0_codex_check.log
```

如果输出里没有 `ok`，而是网络错误：**停下**，把日志上传（见最后的上传命令），并告诉用户 codex 仍然连不上。

### 1. Astra 标注软物体（带"软物体"提示，约 10–20 分钟）

```bash
.venv/bin/python risk_mvp/vlm_query.py --images outputs/risk_mvp/soft_appearance --out outputs/risk_mvp/vlm_soft --hints configs/v1/softvt_vlm_hints.json 2>&1 | tee outputs/risk_mvp/task_logs/1_vlm_soft.log
```

### 2. 重新训练（软物体用 Astra 的判断）

```bash
for SEED in 0 1 2; do .venv/bin/python risk_mvp/train_risk.py --data multi --no-geometry --steps 4000 --seed $SEED --out outputs/risk_mvp/risk_multi_nogeo_vlm_seed$SEED 2>&1 | tee outputs/risk_mvp/task_logs/2_multi_nogeo_seed$SEED.log; done
```

## 上传（最后只运行这一次）

```bash
P=outputs/risk_mvp
bash risk_mvp/share.sh $P/task_logs $(ls $P/vlm_soft/labels.json $P/vlm_soft/vlm_labels.png 2>/dev/null)
```

## 我会看什么

- Astra 对每个软物体判断的材料、强弱和力范围。
- 有了 Astra 先验后，可形变类上 CensorFormer 和贝叶斯分别如何变化。
