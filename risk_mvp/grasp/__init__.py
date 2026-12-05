"""Grasp selection (opt-in side path): a parametric grasp library built on the three v1 hand templates, a
ground-truth sweep of every grasp in simulation, Astra choosing grasps, and the evaluation.

Nothing here changes the default risk pipeline (cuboid_tripod.json -> pregrasp_search -> snapshot -> collect):
the old files are only imported, never edited. Outputs go to outputs/risk_mvp/grasp_*.
"""


def _register_extra_objects():
    """Objects only this package uses, added to risk_mvp.objects.CATALOG at import (objects.py is not edited, so
    the default object lists of the old scripts stay as they are).
      egg_lying  the hen egg (41 mm high, the 'egg' model) lying on the bare table: the case no tripod pose held."""
    from risk_mvp import objects as O
    O.CATALOG.setdefault('egg_lying', dict(category='egg', mass_kg=.057, cue='crease', group='hard',
                                           conditions=('plain',), mass_mode='catalog',
                                           source='repo:objaverse_assets/egg'))


_register_extra_objects()
