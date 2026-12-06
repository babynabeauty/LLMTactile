"""Baseline: the risk pipeline's fixed template (cuboid_tripod.json, the pose pregrasp_search uses), placed from the
measured points: tripod, yaw 0, no tilt, middle height. No retries."""
from risk_mvp.frontend.api import library_pose


def plan(obs):
    return library_pose(obs, 'tripod', 0, 0, 'M')


def retry(obs, report):
    return None
