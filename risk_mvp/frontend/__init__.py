"""Frontend experiment (task 2026-12-05-grasp-D/E): a coding agent writes the part of the grasp that brings the hand
to the object (risk_mvp/frontend/policy.py), tested by staged scores in simulation, then frozen.

Small validation first: the backend is the existing close -> lift -> hold of risk_mvp/grasp/episode.py, judged by the
"held" criterion. Standalone on purpose: nothing here imports the risk model, CensorBayes / CensorFormer or the
force allocator (they are validated on their own line).

  api.py           what a policy sees (noisy measurement) and returns (a plan); the limits a plan must keep
  harness.py       layouts, attempts with retries, staged outcome per layout
  eval_stages.py   command line: run a policy on a split, compare runs (figure)
  policies/        fixed baselines (template, train-frequent)
  policy.py        THE file the agent edits (starts as the template)
  AGENT.md         the agent's instructions
"""
