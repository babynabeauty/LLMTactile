# 5090 任务索引

现在有三条线，各自的任务放在专门的文件里，互不覆盖。**执行哪一个，以用户的指示为准**；用户说"执行任务 X"，就打开编号所在的文件，执行其中"当前任务"那一节。

| 文件 | 内容 | 编号格式 | 日志目录 | 结果上传到 |
|---|---|---|---|---|
| `tasks_5090/TASK_risk.md` | 风险模型线（CensorBayes / CensorFormer） | `2026-12-05-C` 这类 | `outputs/risk_mvp/task_logs` | `tmp_results/` |
| `tasks_5090/TASK_grasp.md` | 抓取选择线（`risk_mvp/grasp/`，Astra 选择抓法） | `2026-12-05-grasp-C` 这类 | `outputs/risk_mvp/task_logs_grasp` | `tmp-grasp-results/`（`DEST=tmp-grasp-results bash risk_mvp/share.sh ...`） |
| `tasks_5090/TASK_censor.md` | ForceBelief 线（48 个物体：Astra 评估、CensorBayes、端到端） | `2026-12-11-censor-A1` 这类 | `outputs/risk_mvp/task_logs_censor` | `tmp-censor-results/`（`DEST=tmp-censor-results bash risk_mvp/share.sh ...`） |

各条线的共同规则：先 `git pull`；某一步失败时不要修改代码，记下来继续执行；最后只运行一次上传。上传都用 `bash risk_mvp/share.sh`，它会整体替换目标目录（风险模型线是 `tmp_results/`，抓取线是 `tmp-grasp-results/`），以前上传的结果仍然保存在 git 历史里。不同线的任务一般不要同时跑：会抢 GPU（任务里写明可以同时跑的除外）。
