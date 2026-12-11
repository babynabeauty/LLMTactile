# 5090 任务：ForceBelief 线（新物体）

> 本文件放 ForceBelief（CensorBayes + 分配器）在 48 个物体上的任务。老的风险模型线任务在 `tasks_5090/TASK_risk.md`（不改），抓取线在 `tasks_5090/TASK_grasp.md`。
> 编号带 `censor`。结果上传到 `tmp-censor-results/`（`DEST=tmp-censor-results bash risk_mvp/share.sh ...`），日志放 `outputs/risk_mvp/task_logs_censor`。文件开头是**当前任务**，执行这一节即可；后面的"已完成任务"只是记录，不要再执行。

---

## 当前任务

无（等用户确认下一步）

---

## 已完成任务（记录，不要再执行）

### 2026-12-11-censor-A1（已完成）

结果在 `tmp-censor-results/`（`sheets/`、`vlm/labels.json`、`task_logs_censor/`）。运行在 commit 8d1e861 的独立 worktree 里。

- **模型**：命令没指定 `--model`，codex 用了本机默认的 gpt-6.1-terra（reasoning effort xhigh），不是 Astra；`vlm_labels.png` 标题里的 "Astra" 是脚本写死的。用户确认这批结果照样用。
- 出图检查全部通过（包围盒最大差 2.1 mm），32 个物体都正立、有纹理。96 次回答全部解析成功。梨（new_05）的 4 号区域四个方向都看不到，没有标签。
- 整体判断：普通 14、易碎 11、结实 7。区域标签大多是"普通"。
- 和我们的分类对不上、之后要留意的：纸筒判成木头、结实（5–15 N，渲染出来像木头）；小食品盒判成薄纸盒、易碎（我们归在坚固物体）；厨房海绵判成结实（5–10 N）、毛绒兔结实（2–8 N）；水果除番茄外都是"普通 2–4 N"。果冻、豆腐、解压球的模型是纯色几何体，外观信息很少。
- 力范围是模型看图给的先验，不是测出来的损伤阈值。

