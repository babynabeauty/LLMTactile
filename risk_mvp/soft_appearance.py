"""Appearance of the ten deformable objects for Astra: textured meshes, a 4-view sheet each, and the summary.json that
vlm_query.py reads, so the deformable group gets a VLM prior like the rigid groups.

The simulation renders the FEM objects untextured (white). Here each object gets a procedural texture after its
SoftVTBench description (soft red ball, cream cube, golden pastry, panda-face pastry, ...), on the same geometry as in
the simulation (soft_grasp.object_mesh), mapped by a spherical projection about its centre. The whole object is one
region (number 0, drawn at the object's centre in every view): the deformable group has one damage threshold.
Astra is also told that the object is soft and deformable (configs/v1/softvt_vlm_hints.json; vlm_query --hints).

  python risk_mvp/soft_appearance.py --out outputs/risk_mvp/soft_appearance
  python risk_mvp/vlm_query.py --images outputs/risk_mvp/soft_appearance --out outputs/risk_mvp/vlm_soft \\
      --hints configs/v1/softvt_vlm_hints.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

# object -> (base RGB, pattern), after SoftVTBench's task names
LOOK = {
    'stw_sphere': ((196, 40, 38), 'rubber'),           # soft red ball
    'stw_cube': ((236, 222, 190), 'foam'),             # soft cream coloured cube
    'stw_cylinder': ((204, 170, 120), 'foam'),         # soft tan cylinder
    'stw_cuboid': ((214, 160, 72), 'crust'),           # golden knotted pastry (a cuboid)
    'pastry001': ((242, 238, 228), 'swirl'),           # white swirled pastry
    'pastry002': ((246, 244, 238), 'panda'),           # panda face pastry
    'pastry003': ((92, 58, 36), 'crumb'),              # small chocolate rectangular pastry
    'pastry005': ((238, 204, 92), 'layers'),           # yellow square layered pastry
    'pastry010': ((228, 128, 44), 'ridges'),           # orange pumpkin shaped pastry
    'pastry011': ((206, 150, 62), 'crust'),            # golden pastry
}


def texture(base, pattern, size=512, seed=0):
    from PIL import Image, ImageFilter
    rng = np.random.default_rng(seed)
    n = lambda s: np.asarray(Image.fromarray((rng.random((size, size))*255).astype(np.uint8)).filter(
        ImageFilter.GaussianBlur(s)), np.float32)/255.
    v, u = np.mgrid[:size, :size]/size                      # u: azimuth, v: 0 bottom ... 1 top (image rows flipped)
    v = 1-v
    img = np.ones((size, size, 3))*np.array(base, float)
    if pattern == 'rubber':
        img += ((n(6)-.5)*18)[..., None]+(np.clip(1-abs(v-.75)*6, 0, 1)*40)[..., None]   # sheen band
    elif pattern == 'foam':
        img += ((n(.7) > .72)*-28+(n(3)-.5)*14)[..., None]                                 # open pores
    elif pattern == 'crust':
        img = img*(.75+.35*v[..., None])+((n(2.5)-.5)*30)[..., None]                       # browner at the base
    elif pattern == 'crumb':
        img += ((n(.8)-.5)*36)[..., None]
    elif pattern == 'swirl':
        sw = np.sin(10*np.pi*(u+.6*v))*.5+.5
        img -= (sw**6*40)[..., None]
    elif pattern == 'panda':
        eyes = ((np.minimum(abs(u-.22), abs(u-.32)) < .035) & (abs(v-.66) < .05)) | \
               ((np.minimum(abs(u-.17), abs(u-.37)) < .04) & (abs(v-.86) < .05))
        img[eyes] = (35, 32, 30)
        img += ((n(2)-.5)*10)[..., None]
    elif pattern == 'layers':
        img[(np.sin(v*np.pi*14) > .7)] *= .78                                             # cream layers
        img += ((n(2)-.5)*14)[..., None]
    elif pattern == 'ridges':
        img *= (.82+.18*np.abs(np.sin(u*np.pi*8)))[..., None]                              # pumpkin ribs
        img += ((n(2)-.5)*12)[..., None]
    return Image.fromarray(np.clip(img, 0, 255).astype(np.uint8))


def textured_mesh(name, out_dir: Path):
    """The simulation's surface mesh of `name` with a spherical UV map and its texture; returns the OBJ path.
    Objaverse breads: their own model with its textures (render.glb, risk_mvp/objaverse_assets.py)."""
    import trimesh
    from risk_mvp.soft_collect import OBJECTS as _OBJ
    shape = _OBJ[name][0][1]
    if shape.startswith('objaverse:'):
        d = ROOT/'configs/v1/objaverse_assets'/shape.split(':', 1)[1]
        return d/'render.glb', trimesh.load(d/'textured.obj', force='mesh').extents
    from trimesh.visual import TextureVisuals
    from risk_mvp.soft_collect import OBJECTS
    from risk_mvp.soft_grasp import object_mesh
    args = OBJECTS[name][0]
    kw = dict(shape='sphere', radius=.0335, flat_mm=3., shape_scale=1.)
    for k in range(0, len(args), 2):
        kw[args[k].lstrip('-').replace('-', '_')] = args[k+1] if args[k] == '--shape' else float(args[k+1])
    m, _ = object_mesh(argparse.Namespace(**kw))
    m = trimesh.Trimesh(m.vertices, m.faces, process=True)
    c = m.vertices-m.vertices.mean(0)
    r = c/np.maximum(np.linalg.norm(c, axis=1, keepdims=True), 1e-9)
    uv = np.c_[np.arctan2(r[:, 1], r[:, 0])/(2*np.pi)+.5, (r[:, 2]+1)/2]
    base, pattern = LOOK[name]
    tex_file = ROOT/'configs/v1/softvt_textures'/f'{name}.png'
    from PIL import Image
    # SoftVTBench's own look (cropped from their demo videos) when available, else the procedural texture
    image = Image.open(tex_file).convert('RGB') if tex_file.exists() else texture(base, pattern)
    m.visual = TextureVisuals(uv=uv, image=image)
    d = out_dir/'meshes'/name
    d.mkdir(parents=True, exist_ok=True)
    text, files = trimesh.exchange.obj.export_obj(m, include_texture=True, mtl_name='textured.mtl', return_texture=True)
    (d/'textured.obj').write_text(text)
    for fname, data in files.items():
        if fname.endswith('.mtl'):
            data = b'\n'.join(l for l in data.split(b'\n') if not l.startswith((b'Ka', b'Kd', b'Ks')))
            data = data.replace(b'newmtl material_0', b'newmtl material_0\nKa 1 1 1\nKd 1 1 1\nKs 0 0 0')
        (d/fname).write_bytes(data)
    return d/'textured.obj', m.extents


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--out', type=Path, default=ROOT/'outputs/risk_mvp/soft_appearance')
    ap.add_argument('--objects', nargs='*', default=None)
    ap.add_argument('--backend', default='gpu')
    ap.add_argument('--no-render', action='store_true', help='meshes and textures only')
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    from PIL import Image, ImageDraw
    from risk_mvp import render as RD
    names = a.objects or list(LOOK)
    meshes = {n: textured_mesh(n, a.out) for n in names}
    summary = {}
    if not a.no_render:
        import genesis as gs
        gs.init(backend=getattr(gs, a.backend), precision='32', logging_level='warning')
        res, fov = (640, 480), 30.
        for n, (path, ext) in meshes.items():
            scene = gs.Scene(show_viewer=False, vis_options=gs.options.VisOptions(background_color=(.9, .9, .9),
                                                                                    ambient_light=(.5, .5, .5)))
            scene.add_entity(gs.morphs.Plane(), surface=gs.surfaces.Default(color=(.55, .55, .58, 1)))
            center = np.array([0., 0., ext[2]/2+.002])
            scene.add_entity(gs.morphs.Mesh(file=str(path), pos=tuple(center), fixed=True,
                                            **({'file_meshes_are_zup': True} if str(path).endswith('.glb') else {})))
            cams = [scene.add_camera(res=res, pos=tuple(p), lookat=tuple(center), fov=fov, GUI=False)
                    for p in RD.orbit(center, dist=RD.fit_distance(list(ext), fov, fill=.85))]
            scene.build()
            ims = []
            for cam in cams:
                rgb = cam.render(rgb=True)[0]
                im = Image.fromarray(np.asarray(rgb.cpu() if hasattr(rgb, 'cpu') else rgb).astype(np.uint8))
                dr = ImageDraw.Draw(im)                       # the one region: number 0 at the image centre
                dr.ellipse((res[0]/2-13, res[1]/2-13, res[0]/2+13, res[1]/2+13), fill=(255, 255, 255), outline=(0, 0, 0))
                dr.text((res[0]/2-4, res[1]/2-7), '0', fill=(0, 0, 0))
                ims.append(im)
            RD.montage(ims).save(a.out/f'{n}_plain.png')
            print('rendered', n, flush=True)
    for n, (path, ext) in meshes.items():
        summary[n] = dict(category='deformable', regions=dict(centroid=[[0., 0., 0.]]),
                          views=dict(plain=dict(regions_seen=[0], cue_region=None)), mesh=str(path),
                          extent_m=[float(x) for x in ext])
    (a.out/'summary.json').write_text(json.dumps(summary, indent=1)+'\n')
    if not a.no_render:
        tiles = [Image.open(a.out/f'{n}_plain.png') for n in names if (a.out/f'{n}_plain.png').exists()]
        if tiles:
            RD.montage(tiles, cols=5, size=(400, 300)).save(a.out/'sheet.png')
    print('WROTE', a.out)


if __name__ == '__main__':
    main()
