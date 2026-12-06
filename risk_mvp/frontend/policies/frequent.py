"""Baseline: the primitive with the highest mean held rate on the training objects of the grasp-selection sweep
(task 2026-12-05-grasp-B, grasp_gt_v2: tripod, yaw 0, tilt -20, middle height, 68 %). No retries."""
from risk_mvp.frontend.api import library_pose


def plan(obs):
    return library_pose(obs, 'tripod', 0, -20, 'M')


def retry(obs, report):
    return None
