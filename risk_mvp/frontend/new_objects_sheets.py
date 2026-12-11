"""Region-numbered 4-view sheets of the 32 new objects (docs/dataset_48_readiness.json, kind "new") for Astra
(task 2026-12-11-censor-A1), in the format vlm_query.py reads, so the new objects get Astra's strength labels the
same way the old ones did.

Per object: its visual model (geometry_path, the prepared textured GLB) stands on a grey table as the file has it
(bottom at z = 0, z up), fixed, and is rendered from four sides (azimuth 0/90/180/270, 35 deg elevation, 640x480,
fov 30, as objects_check.py / appearance.py).
  rigid groups (局部易损, 薄壁与脆弱结构, 坚固物体): 5 regions, the default partition the risk line uses for an object
               without a grasp snapshot (appearance.canonical_partition: convex hull, partition(k=5, seed=0)); a
               region number is drawn where the region is visible (render.visible_labels).
  柔软可压缩:  the whole object is one region (number 0 at the image centre), as soft_appearance.py; Astra is told it
               is soft and deformable (hints.json, the same sentence as the old breads' "_default").
Checks: the mesh's size against dimensions_mm, and Genesis's box of the loaded entity against the file's box
(wrong up-axis or a moved origin shows here); `ok` false in summary.json when either is off by more than 3 mm.

  python risk_mvp/frontend/new_objects_sheets.py --out outputs/risk_mvp/new32_sheets
  python risk_mvp/vlm_query.py --images outputs/risk_mvp/new32_sheets --out outputs/risk_mvp/vlm_new32 \\
      --hints outputs/risk_mvp/new32_sheets/hints.json
Writes <id>_plain.png, summary.json, hints.json and sheet.png (all objects, small).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

READINESS = ROOT/'docs/dataset_48_readiness.json'
SOFT_GROUP = '柔软可压缩'
K_REGIONS, PARTITION_SEED = 5, 0
TOL_MM = 3.
RES, FOV = (640, 480), 30.
SOFT_HINT_FILE = ROOT/'configs/v1/softvt_vlm_hints.json'


def new_objects(ids=None, readiness: Path = READINESS) -> list:
    objs = [o for o in json.loads(Path(readiness).read_text())['objects'] if o['kind'] == 'new']
    if ids:
        objs = [o for o in objs if o['id'] in set(ids)]
        missing = set(ids)-{o['id'] for o in objs}
        if missing:
            raise SystemExit(f'not new objects of {readiness}: {sorted(missing)}')
    return objs


def load_mesh(path: Path):
    import trimesh
    return trimesh.load(str(path), force='mesh')


def regions_of(obj: dict, mesh):
    """(hull in the object frame or None, Partition or None, partition info) for one object."""
    if obj['group'] == SOFT_GROUP:
        return None, None, dict(source='one region (deformable)', k=1)
    from risk_mvp.appearance import fingerprint
    from risk_mvp.regions import partition
    m = mesh.copy()
    m.apply_translation(-m.bounds.mean(0))
    hull = _hull(m)
    part = partition(hull, K_REGIONS, seed=PARTITION_SEED)
    return hull, part, dict(source='default (no snapshot)', k=K_REGIONS, seed=PARTITION_SEED,
                            fingerprint=fingerprint(part))


def _hull(m_centred, max_edge_m: float = .004):
    """regions.object_mesh for an already centred mesh: its convex hull, subdivided (the same steps)."""
    import trimesh
    h = m_centred.convex_hull
    v, f = trimesh.remesh.subdivide_to_size(h.vertices, h.faces, max_edge=max_edge_m)
    return trimesh.Trimesh(v, f, process=True)


def summary_entry(obj: dict, part, seen: list, size_err_mm: float, box_err_mm, image: str) -> dict:
    regions = part.to_json() if part is not None else dict(centroid=[[0., 0., 0.]])
    ok = size_err_mm <= TOL_MM and (box_err_mm is None or box_err_mm <= TOL_MM)
    return dict(name=obj['name'], group=obj['group'], category=obj['group'], regions=regions,
                views=dict(plain=dict(image=image, regions_seen=sorted(int(r) for r in seen), cue_region=None)),
                size_err_mm=round(float(size_err_mm), 2),
                box_err_mm=None if box_err_mm is None else round(float(box_err_mm), 2), ok=bool(ok))


def soft_hints(objs) -> dict:
    """{id: sentence} for the deformable objects only (no "_default": vlm_query would give it to every object)."""
    sentence = json.loads(SOFT_HINT_FILE.read_text())['_default']
    return {o['id']: sentence for o in objs if o['group'] == SOFT_GROUP}


def _aabb(ent):
    try:
        b = ent.get_AABB()
    except Exception:                                   # noqa: BLE001
        return None
    b = np.asarray(b.cpu() if hasattr(b, 'cpu') else b, float).reshape(-1, 2, 3)[0]
    return b


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--out', type=Path, default=ROOT/'outputs/risk_mvp/new32_sheets')
    ap.add_argument('--objects', nargs='*', default=None)
    ap.add_argument('--readiness', type=Path, default=READINESS)
    ap.add_argument('--backend', default='gpu')
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    from PIL import Image, ImageDraw
    from risk_mvp import render as RD
    objs = new_objects(a.objects, a.readiness)
    import genesis as gs
    gs.init(backend=getattr(gs, a.backend), precision='32', logging_level='warning')
    summary, tiles = {}, []
    lift = .002
    for obj in objs:
        oid, path = obj['id'], ROOT/obj['geometry_path']
        if not path.exists():
            raise SystemExit(f'{oid}: no model at {path}')
        mesh = load_mesh(path)
        ext = mesh.extents
        size_err = float(np.max(np.abs(np.sort(ext*1000)-np.sort(np.asarray(obj['dimensions_mm'], float)))))
        hull, part, pinfo = regions_of(obj, mesh)
        pos = np.array([0., 0., lift])
        centre = pos+mesh.bounds.mean(0)                # world centre of the object as the file places it
        scene = gs.Scene(show_viewer=False, vis_options=gs.options.VisOptions(background_color=(.9, .9, .9),
                                                                                ambient_light=(.5, .5, .5)))
        scene.add_entity(gs.morphs.Plane(), surface=gs.surfaces.Default(color=(.55, .55, .58, 1)))
        ent = scene.add_entity(gs.morphs.Mesh(file=str(path), pos=tuple(pos), fixed=True, file_meshes_are_zup=True))
        cam_pos = RD.orbit(centre, dist=RD.fit_distance(list(ext), FOV))
        cams = [scene.add_camera(res=RES, pos=tuple(p), lookat=tuple(centre), fov=FOV, GUI=False) for p in cam_pos]
        scene.build()
        box = _aabb(ent)
        box_err = None if box is None else float(np.max(np.abs(box-(pos+mesh.bounds)))*1000)
        ims, seen = [], set()
        for cam, p in zip(cams, cam_pos):
            rgb = cam.render(rgb=True)[0]
            rgb = np.asarray(rgb.cpu() if hasattr(rgb, 'cpu') else rgb)
            if part is None:
                im = Image.fromarray(rgb[..., :3].astype(np.uint8))
                dr = ImageDraw.Draw(im)
                dr.ellipse((RES[0]/2-13, RES[1]/2-13, RES[0]/2+13, RES[1]/2+13), fill=(255, 255, 255), outline=(0, 0, 0))
                dr.text((RES[0]/2-4, RES[1]/2-7), '0', fill=(0, 0, 0))
                seen.add(0)
            else:
                labels = RD.visible_labels(hull, part, np.eye(3), centre, p)
                seen |= set(labels)
                im = RD.draw_labels(rgb, labels, p, RD.look_at(p, centre), RES, FOV)
            ims.append(im)
        sheet = RD.montage(ims)
        sheet.save(a.out/f'{oid}_plain.png')
        tiles.append(sheet)
        rec = summary_entry(obj, part, seen, size_err, box_err, f'{oid}_plain.png')
        rec['partition'] = pinfo
        summary[oid] = rec
        print(f"{oid} {obj['name']}: regions seen {rec['views']['plain']['regions_seen']}  size err {size_err:.1f} mm  "
              f"box err {'n/a' if box_err is None else f'{box_err:.1f} mm'}  {'ok' if rec['ok'] else 'CHECK FAILED'}",
              flush=True)
        try:
            scene.destroy()
        except Exception:                               # noqa: BLE001
            pass
    (a.out/'summary.json').write_text(json.dumps(summary, indent=1, ensure_ascii=False)+'\n')
    (a.out/'hints.json').write_text(json.dumps(soft_hints(objs), indent=1, ensure_ascii=False)+'\n')
    if tiles:
        RD.montage(tiles, cols=4, size=(400, 300)).save(a.out/'sheet.png')
    bad = [o for o, r in summary.items() if not r['ok']]
    print(f'{len(summary)} objects, checks failed: {bad or "none"}')
    print('WROTE', a.out)


if __name__ == '__main__':
    main()
