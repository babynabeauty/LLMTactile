"""THE frontend policy the agent edits (risk_mvp/frontend/AGENT.md). It starts as the fixed template
(policies/template.py). Only this file may change; see api.py for what obs, the plan and the retry report hold."""
from risk_mvp.frontend.api import library_pose


def plan(obs):
    return library_pose(obs, 'tripod', 0, 0, 'M')


def retry(obs, report):
    return None
