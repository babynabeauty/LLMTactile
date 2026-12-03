"""SoftVTBench's ten deformable objects as surface meshes for Genesis, from the released demonstrations.

The Hugging Face release has no asset files (eval-assets/ and soft-assets/ are not uploaded), but every demo of
object-soft/ stores the object's FEM nodes at the start (initial_state/deformable_object/<asset>/nodal_pos_w, the
nodes of PhysX's hexahedral simulation mesh, 115-343 per object). The surface is rebuilt as the convex hull of those
nodes (exact for the cube, cuboid, cylinder and sphere; an envelope of the pastries, which fills their dents),
centred, turned about z so the narrow horizontal side lies along the grasp (x), and written to
configs/v1/softvt_shapes/<asset>.obj with shapes.json (size, the grasp statistics of their Franka demos).

  python risk_mvp/softvt_shapes.py --demos <dir with object-soft/**/*.hdf5>
Download (about 1 GB, the ten object-soft task files; the 4000 mp4 files are not needed):
  HF_HUB_DISABLE_XET=1 python -c "from huggingface_hub import HfApi, hf_hub_download as d; [d('Arthur12137/SoftVTBench',
      s, repo_type='dataset', local_dir='softvt_demos') for s in HfApi().list_repo_files('Arthur12137/SoftVTBench',
      repo_type='dataset') if s.startswith('object-soft/') and s.endswith('.hdf5')]"
"""
import argparse
import glob
import json
from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parents[1]/'configs/v1/softvt_shapes'
# SoftVTBench paper Table 9: per-object tolerance tau (% of the bbox diagonal, 90th percentile of stable grasps).
# Their released demos peak at 2.2-6.7 %, all below these, as the paper states; the values in their repository's
# configs/safety_thresholds.json (0.33-1.79 %) would fail every demo, so the paper values are the ones in use.
TAU_PAPER_PCT = dict(soft_pastry001=7.6, soft_pastry002=9.3, soft_pastry003=8.6, soft_pastry005=10.7,
                     soft_pastry010=8.3, soft_pastry011=7.1, soft_stw_cube_hq=11.2, soft_stw_cuboid_hq=9.8,
                     soft_stw_cylinder_hq=9.8, soft_stw_sphere_hq=9.7)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--demos', type=Path, required=True)
    ap.add_argument('--out', type=Path, default=OUT)
    a = ap.parse_args()
    import h5py
    import trimesh
    a.out.mkdir(parents=True, exist_ok=True)
    info = {}
    for p in sorted(glob.glob(str(a.demos/'**/object-soft/**/*.hdf5'), recursive=True)):
        f = h5py.File(p, 'r')['data']
        d0 = f[sorted(f.keys())[0]]
        for name in d0['initial_state/deformable_object']:
            n = d0[f'initial_state/deformable_object/{name}/nodal_pos_w'][0].astype(float)
            n -= (n.min(0)+n.max(0))/2
            ext = n.max(0)-n.min(0)
            if ext[0] > ext[1]:                                   # narrow horizontal side along the grasp x
                n = n[:, [1, 0, 2]]*np.array([1, -1, 1])
            m = trimesh.convex.convex_hull(n)
            m.export(a.out/f'{name}.obj')
            demos = [f[k]['obs'] for k in f]
            info[name] = dict(task=Path(p).stem.split('_pick_up_the_')[-1].split('_and_place')[0].replace('_', ' '),
                              extent_mm=np.round((m.bounds[1]-m.bounds[0])*1000, 1).tolist(),
                              volume_cm3=round(m.volume*1e6, 1), n_nodes=int(n.shape[0]), n_demos=len(demos),
                              tau_paper_pct=TAU_PAPER_PCT.get(name),
                              demo_finger_force_N_median=round(float(np.median(
                                  [np.abs(o['finger_force'][:]).max() for o in demos])), 1),
                              demo_min_gripper_width_mm=round(float(np.median([o['gripper_width'][:].min() for o in demos]))*1000, 1),
                              demo_d_peak_pct_median=round(float(np.median([o['fem_kabsch_rms_pct'][:].max() for o in demos])), 3),
                              demo_d_peak_pct_p95=round(float(np.percentile([o['fem_kabsch_rms_pct'][:].max() for o in demos], 95)), 3))
            print(f"{name:22s} {info[name]['task']:34s} extent mm {info[name]['extent_mm']}  "
                  f"vol {info[name]['volume_cm3']:6.1f} cm3  demo force {info[name]['demo_finger_force_N_median']} N  "
                  f"d_peak {info[name]['demo_d_peak_pct_median']} % (tau {info[name]['tau_paper_pct']} %)")
    (a.out/'shapes.json').write_text(json.dumps(dict(
        source='SoftVTBench (arXiv 2608.18701), Hugging Face Arthur12137/SoftVTBench object-soft demos, initial FEM nodes; '
               'surface = convex hull of the nodes', objects=info), indent=1)+'\n')
    print('WROTE', a.out)


if __name__ == '__main__':
    main()
