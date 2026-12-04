"""Objaverse models for the fragile / hard groups, converted into the YCB layout and kept in the repository
(configs/v1/objaverse_assets/<id>/textured.obj + mtl + png, credits.json), so objects.py can install them without
network access.

Conversion: the glTF (y-up) is turned z-up, an optional extra rotation applied (the egg lies on its side), scaled
to the given height, all parts merged into one mesh with one texture (packed by trimesh; a part without a texture gets
its base colour), and centred on its bounding box. Transparency is not kept in the OBJ: see-through objects get
objects.CATALOG[...]['render_opacity'].

Models (all CC-BY 4.0 on Sketchfab, via Objaverse; credits.json names author and link, cite them):
  paper_cup  'Coffe Cup'                     printed paper coffee cup
  glass_cup  'Glass from Poly by Google'     clear glass tumbler
  teacup     'Mycup'                         white porcelain cup with a handle
  lightbulb  'Light Bulb'                    clear bulb with filament and screw base
  egg        'egg'                           speckled hen egg (lying)

  python risk_mvp/objaverse_assets.py            (needs pip objaverse and Hugging Face access; run once, commit the output)
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/'configs/v1/objaverse_assets'
# id: (Objaverse uid, size in m after conversion, extra rotation about x in degrees[, 'height' | 'width' | 'length'])
# size is the z extent ('height', default), the larger horizontal extent ('width') or the largest extent ('length')
SPECS = {
    'paper_cup': ('2bd6b3c75bd7460896c0accb02300b93', .082, 0),   # ~68 mm wide (75 mm at 90 mm tall)
    'glass_cup': ('f03145e303cf4f2b9c0a585564b44292', .100, 0),
    'teacup': ('566ecb1412f44137ba6dd7a3c8f5a34e', .065, 0),
    'lightbulb': ('9ef4c782e9074e79b433ae55458bc2af', .110, 0),
    'egg': ('29e7d63b8b0d4e31836ece7090c9b1f6', .057, 90, 'length'),   # upright in the file; lying, 57 mm long
    # NB the committed egg was then turned 90 deg about z (long axis along x, across the grasp: 41 mm was too narrow
    # for the thumb to reach); re-converting must repeat that turn
    # deformable group (FEM, soft_collect.py): breads standing in for SoftVTBench's pastries
    'bread_cinnamon_roll': ('5dcf9300148243b1b95f3d1c3769f307', .070, 0, 'width'),   # 'PB142 Roll Low' ~ white swirl
    'bread_braid': ('5211e2f509a747e9a2a3acda5780b544', .090, 0, 'length'),          # 'Mohnzopf' ~ knotted pastry
    'bread_kaiser': ('ddfbadbed0db451c84185fa37c1d5e97', .070, 0, 'width'),          # 'Kaiserbroodje' ~ golden pastry
    'bread_semmel': ('3f2814ac08c348b3bfe15262c8ec6b05', .070, 0, 'width'),          # 'Semmel', crusty roll
    'bread_sesame_ring': ('80eddf91ba0e490099a56a7da413d034', .075, 0, 'width'),     # 'Sweet Bread Roll' ~ sesame bun
}


def convert(oid, glb, height, rot_x_deg, out: Path, by='height'):
    import trimesh
    from PIL import Image
    from trimesh.visual import TextureVisuals
    from trimesh.visual.material import SimpleMaterial
    m = trimesh.load(glb, force='mesh')
    T = trimesh.transformations.rotation_matrix(np.pi/2, [1, 0, 0])                         # y-up -> z-up
    if rot_x_deg:
        T = trimesh.transformations.rotation_matrix(np.radians(rot_x_deg), [1, 0, 0])@T
    m.apply_transform(T)
    lo, hi = m.bounds
    C = trimesh.transformations.translation_matrix(-(lo+hi)/2)
    ext = m.extents
    ref = dict(height=ext[2], width=ext[:2].max(), length=ext.max())[by]
    S = trimesh.transformations.scale_matrix(height/ref)
    m.apply_transform(S@C)
    # the images for Astra load this GLB (every part keeps its own material: glass alpha, metal), the physics the OBJ
    sc = trimesh.load(glb)
    sc.apply_transform(S@C@T)
    out.mkdir(parents=True, exist_ok=True)
    sc.export(out/'render.glb')
    mat = m.visual.material
    img = getattr(mat, 'baseColorTexture', None) or getattr(mat, 'image', None)
    if img is None:                                     # untextured: a texture of its base colour
        c = getattr(mat, 'baseColorFactor', None)
        c = (255, 255, 255) if c is None else tuple(int(x) for x in np.asarray(c)[:3])
        img = Image.new('RGB', (64, 64), c)
    uv = m.visual.uv if getattr(m.visual, 'uv', None) is not None else np.zeros((len(m.vertices), 2))
    m.visual = TextureVisuals(uv=uv, material=SimpleMaterial(image=img.convert('RGB')))
    out.mkdir(parents=True, exist_ok=True)
    text, files = trimesh.exchange.obj.export_obj(m, include_texture=True, mtl_name='textured.mtl', return_texture=True)
    (out/'textured.obj').write_text(text)
    for name, data in files.items():
        if name.endswith('.mtl'):
            data = b'\n'.join(l for l in data.split(b'\n') if not l.startswith((b'Ka', b'Kd', b'Ks')))
            data = data.replace(b'newmtl material_0', b'newmtl material_0\nKa 1 1 1\nKd 1 1 1\nKs 0 0 0')
        (out/name).write_bytes(data)
    return m.extents


def main():
    sys.path.insert(0, str(ROOT))
    import objaverse
    cache = ROOT/'outputs/objaverse'
    objaverse.BASE_PATH = str(cache)
    objaverse._VERSIONED_PATH = str(cache/'hf-objaverse-v1')
    uids = [s[0] for s in SPECS.values()]
    ann = objaverse.load_annotations(uids)
    paths = objaverse.load_objects(uids, download_processes=1)
    credits = {}
    for oid, spec in SPECS.items():
        uid, h, rx = spec[:3]
        ext = convert(oid, paths[uid], h, rx, OUT/oid, *spec[3:])
        a = ann[uid]
        credits[oid] = dict(name=a.get('name'), uid=uid, license=a.get('license'), url=a.get('viewerUrl'),
                            author=(a.get('user') or {}).get('displayName') or (a.get('user') or {}).get('username'),
                            author_url=(a.get('user') or {}).get('profileUrl'), extent_mm=np.round(ext*1000, 1).tolist())
        print(f"{oid:10s} {credits[oid]['name'][:30]:30s} {credits[oid]['license']:5s} by {credits[oid]['author']}  "
              f"extent mm {credits[oid]['extent_mm']}")
    (OUT/'credits.json').write_text(json.dumps(credits, indent=1)+'\n')
    print('WROTE', OUT)


if __name__ == '__main__':
    main()
