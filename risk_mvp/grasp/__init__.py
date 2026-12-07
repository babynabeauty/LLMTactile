"""Grasp selection (opt-in side path): a parametric grasp library built on the three v1 hand templates, a
ground-truth sweep of every grasp in simulation, Astra choosing grasps, and the evaluation.

Nothing here changes the default risk pipeline (cuboid_tripod.json -> pregrasp_search -> snapshot -> collect):
the old files are only imported, never edited. Outputs go to outputs/risk_mvp/grasp_*.
"""


def _register_extra_objects():
    """Objects only this package uses, added to risk_mvp.objects.CATALOG at import (objects.py is not edited, so
    the default object lists of the old scripts stay as they are).
      egg_lying  the hen egg (41 mm high, the 'egg' model) lying on the bare table: the case no tripod pose held.
      bread_*_rigid  the four breads as rigid bodies (frontend splits)."""
    from risk_mvp import objects as O
    O.CATALOG.setdefault('egg_lying', dict(category='egg', mass_kg=.057, cue='crease', group='hard',
                                           conditions=('plain',), mass_mode='catalog',
                                           source='repo:objaverse_assets/egg'))
    # Rigid stand-ins for the deformable group's breads (the risk line simulates them with FEM in
    # soft_collect.py): the grasp program only places the hand, so their shape is what matters here. Mass: convex
    # hull volume x 0.3 g/cm^3 (bread crumb), rounded. Ids end in _rigid so they never mix with the FEM objects.
    O.CATEGORIES.setdefault('bread', (3., 15.))    # unused by the grasp line; ~ soft_collect's F_thr (median 7 N)
    for name, mass in (('bread_cinnamon_roll', .034), ('bread_braid', .025), ('bread_kaiser', .028),
                       ('bread_sesame_ring', .019), ('bread_semmel', .026)):
        O.CATALOG.setdefault(name+'_rigid', dict(category='bread', mass_kg=mass, cue='crease', group='deformable',
                                                 conditions=('plain',), mass_mode='catalog',
                                                 source='repo:objaverse_assets/'+name))


_register_extra_objects()
