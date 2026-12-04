"""Real objects for the MVP: a YCB subset with textures, and their visual-cue variants.

Why: virtual thresholds drawn independently of appearance give the VLM nothing to read. Here the
object identity carries the overall strength (a category prior), and a hidden weak region can be made
visible by painting a decal (bruise on fruit, crease/dent mark on cups and other objects) onto the
texture inside that region ("cue" condition), or left unmarked ("no cue" condition).

Download (5090, needs internet; ~6-10 MB per object):
  python risk_mvp/objects.py download            # -> risk_mvp/assets/ycb/<id>/google_16k/
  python risk_mvp/objects.py summary             # sizes, masses, categories

The category table below is the one hand-set input of the threshold generator: it fixes the range the
object-level strength is drawn from (log-uniform), never a per-region value. Region coefficients and the
weak spot stay random (regions.sample_instance). Edit CATEGORIES/CATALOG to change the object set.
"""
from __future__ import annotations

import json
import sys
import tarfile
import urllib.error
import urllib.request
from pathlib import Path
from typing import Optional

import numpy as np
import trimesh

ASSETS = Path(__file__).resolve().parent/'assets'/'ycb'
URL = 'https://ycb-benchmarks.s3.amazonaws.com/data/google/{}_google_16k.tgz'

# Object-level strength range (N) per category, log-uniform within the range.
CATEGORIES = {
    'soft_fruit': (.5, 2.),     # strawberry, plum, peach: bruise easily
    'firm_fruit': (2., 5.),     # lemon
    'thin_cup': (1., 4.),       # thin plastic cups: the wall buckles
    'sturdy': (15., 40.),       # tennis ball, foam brick: not damaged by a hand's squeeze (5-10 N broke them in
                                # ~60 % of the collected grasps, so they did not behave as the hard group)
    'paper_cup': (.4, 1.5),     # paper cups: the wall folds under a light pinch
    'glass': (1.5, 4.),         # thin-walled glass cup: the wall cracks under a fingertip point load
    'tofu': (.5, 2.),           # a block of soft tofu: crumbles under a light pinch
    'porcelain': (2., 5.),      # thin porcelain cup wall chipping under a fingertip point load
    'bulb': (1., 3.),           # thin glass bulb
    'egg': (20., 45.),          # hen egg: quasi-static breaking force roughly 30-45 N between plates (shell
                                # strength literature); a fingertip point load cracks it somewhat earlier
    'goose_egg': (40., 90.),    # goose egg: thicker shell (~0.6 mm vs 0.35), roughly 2x a hen egg's breaking force
    'heavy_rigid': (30., 80.),  # iron block, food can: never damaged by the hand; the risk is dropping them
}
# The four object groups of the evaluation (CensorFormer tested per group):
#   local      objects with a local weak spot (bruise): plain / visible / hidden / decoy instances
#   fragile    weak everywhere (uniform, plain instances only)
#   hard       strong everywhere, some heavy (uniform, plain instances only)
#   deformable SoftVTBench's soft objects (FEM, risk_mvp/soft_collect.py; not in this catalogue)
# Optional catalogue fields: group, conditions (instance conditions allowed; default all four),
# mass_mode 'catalog' (instance mass = mass_kg x U(0.9, 1.1) instead of the holdable fraction),
# source (how the asset is made instead of a YCB download: 'retexture:<ycb id>', 'box', 'egg'), size_m, texture.
# id -> category, mass (kg, YCB reference masses rounded), cue style for the visible weak spot
UNIFORM = ('plain',)
CATALOG = {
    '012_strawberry': dict(category='soft_fruit', mass_kg=.018, cue='bruise', group='local'),
    '018_plum': dict(category='soft_fruit', mass_kg=.025, cue='bruise', group='local'),
    '015_peach': dict(category='soft_fruit', mass_kg=.033, cue='bruise', group='local'),
    '014_lemon': dict(category='firm_fruit', mass_kg=.029, cue='bruise', group='local'),
    # the plastic YCB cups do not look fragile; the fragile group uses paper re-textured copies of them
    '065-a_cups': dict(category='thin_cup', mass_kg=.013, cue='crease', group='legacy'),
    '065-d_cups': dict(category='thin_cup', mass_kg=.015, cue='crease', group='legacy'),
    # the re-textured YCB stacking cup looked like a clay flower pot: a paper cup is made from its profile instead
    'paper_cup_a': dict(category='paper_cup', mass_kg=.008, cue='crease', group='legacy', conditions=UNIFORM,
                        source='retexture:065-a_cups', texture='paper'),
    # Objaverse models (risk_mvp/objaverse_assets.py; CC-BY, configs/v1/objaverse_assets/credits.json)
    'paper_cup': dict(category='paper_cup', mass_kg=.010, cue='crease', group='fragile', conditions=UNIFORM,
                      mass_mode='catalog', source='repo:objaverse_assets/paper_cup'),
    'teacup': dict(category='porcelain', mass_kg=.12, cue='crease', group='fragile', conditions=UNIFORM,
                   mass_mode='catalog', source='repo:objaverse_assets/teacup'),
    'lightbulb': dict(category='bulb', mass_kg=.03, cue='crease', group='fragile', conditions=UNIFORM,
                      mass_mode='catalog', source='repo:objaverse_assets/lightbulb'),
    'paper_cup_revolve': dict(category='paper_cup', mass_kg=.008, cue='crease', group='legacy', conditions=UNIFORM,
                              source='revolve', texture='paper_cup_print',
                      profile=[(0, 0), (.024, 0), (.034, .078), (.0356, .0790), (.0356, .0805), (.0335, .0812),
                               (.0322, .0796), (.0228, .004), (0, .004)]),
    'tofu': dict(category='tofu', mass_kg=.09, cue='crease', group='legacy', conditions=UNIFORM, mass_mode='catalog',
                 source='box', size_m=(.055, .052, .035), texture='tofu'),
    # paper_cup_d (71 mm, from 065-d) held poorly (3/45 search poses, 83 % dropped in collection): replaced by c
    'paper_cup_d': dict(category='paper_cup', mass_kg=.010, cue='crease', group='legacy', conditions=UNIFORM,
                        source='retexture:065-d_cups', texture='paper_white'),
    # replaced by the tofu block as the fragile group's held-out object
    'paper_cup_c': dict(category='paper_cup', mass_kg=.009, cue='crease', group='legacy', conditions=UNIFORM,
                        source='retexture:065-c_cups', texture='paper_white'),
    # a solid glass block is strong (Astra rightly called it strong); the fragile glass object is a thin-walled cup
    'glass_cube': dict(category='glass', mass_kg=.15, cue='crease', group='legacy', conditions=UNIFORM,
                       mass_mode='catalog', source='box', size_m=(.045, .045, .045), texture='glass'),
    'glass_cup_ycb': dict(category='glass', mass_kg=.09, cue='crease', group='legacy', conditions=UNIFORM,
                          mass_mode='catalog', source='retexture:065-b_cups', texture='glass'),
    # a plain glass tumbler (thick base, thin wall), rendered semi-transparent (the texture's alpha)
    'glass_cup': dict(category='glass', mass_kg=.15, cue='crease', group='fragile', conditions=UNIFORM,
                      mass_mode='catalog', source='repo:objaverse_assets/glass_cup'),
    'glass_cup_revolve': dict(category='glass', mass_kg=.12, cue='crease', group='legacy', conditions=UNIFORM,
                              mass_mode='catalog', source='revolve', texture='glass_clear', render_opacity=.25,
                      profile=[(0, 0), (.029, 0), (.0305, .003), (.0325, .088), (.0318, .0895), (.0303, .088),
                               (.0283, .013), (0, .012)]),
    # an egg looks fragile but takes far more than the hand presses: it tests over-caution (group hard)
    # stand: fixed posts under / around the object, dict(lift = height of the support it rests on, posts = [(dx, dy,
    # height, radius)] about its xy). The lying egg rests on four thin posts (an egg holder), so the XHand's fingers
    # can reach below its equator (on the bare table no pose was found: the 41 mm high egg is below the fingertips'
    # reach; on one post it rolled off)
    'egg': dict(category='egg', mass_kg=.057, cue='crease', group='hard', conditions=UNIFORM,
                mass_mode='catalog', source='repo:objaverse_assets/egg', stand=dict(lift=.025, posts=[(dx, dy, .025, .003) for dx in (-.012, .012)
                                                          for dy in (-.008, .008)])),
    # the same egg standing upright in an egg cup: a centre post under it and a ring of 8 posts around its lower
    # third (on four short posts it fell over); a candidate to replace 'egg'
    'egg_upright': dict(category='egg', mass_kg=.057, cue='crease', group='hard', conditions=UNIFORM,
                        mass_mode='catalog', source='repo:objaverse_assets/egg_upright',
                        stand=dict(lift=.025, posts=[(0., 0., .025, .006)]+[
                            (.025*np.cos(t), .025*np.sin(t), .045, .003) for t in np.arange(8)*np.pi/4])),
    # goose-egg size (77 x 55 mm) in a matching egg cup: the hen egg (41 mm wide) is too small for the XHand's
    # three-finger grasp (the thumb never reached it, upright or lying); the hard group's test object
    'goose_egg': dict(category='goose_egg', mass_kg=.15, cue='crease', group='hard', conditions=UNIFORM,
                      mass_mode='catalog', source='repo:objaverse_assets/goose_egg',
                      # egg cup: a centre post under it and a close ring of 8 posts up to just below its widest part
                      # (sitting on a ring's tops, or a looser ring, let it tip over)
                      stand=dict(lift=.025, posts=[(0., 0., .025, .006)]+[
                          (.031*np.cos(t), .031*np.sin(t), .055, .003) for t in np.arange(8)*np.pi/4])),
    # the goose egg lying on the table (long axis along y, 56 mm across the grasp like a tennis ball): in its egg cup
    # the cup's posts sat at fingertip height and no pose was found
    'goose_egg_lying': dict(category='goose_egg', mass_kg=.15, cue='crease', group='hard', conditions=UNIFORM,
                            mass_mode='catalog', source='repo:objaverse_assets/goose_egg_lying'),
    'egg_procedural': dict(category='egg', mass_kg=.057, cue='crease', group='legacy', conditions=UNIFORM,
                           mass_mode='catalog', source='egg', size_m=(.044, .057, .044), texture='eggshell'),
    '061_foam_brick': dict(category='sturdy', mass_kg=.028, cue='crease', group='hard', conditions=UNIFORM),
    '056_tennis_ball': dict(category='sturdy', mass_kg=.058, cue='crease', group='hard', conditions=UNIFORM),
    # 330 g slipped out at every searched pose, even with 12/6/6 N targets: 200 g (still the heaviest but the can)
    'iron_cube': dict(category='heavy_rigid', mass_kg=.20, cue='crease', group='legacy', conditions=UNIFORM,
                      mass_mode='catalog', source='box', size_m=(.045, .045, .045), texture='iron'),
    '005_tomato_soup_can': dict(category='heavy_rigid', mass_kg=.349, cue='crease', group='hard', conditions=UNIFORM,
                                mass_mode='catalog'),
}


def fetch(url: str, dst: Path, tries: int = 8, chunk: int = 1 << 16):
    """Download with resume (HTTP Range) and retries; checks the final size against Content-Length."""
    import time
    part = dst.with_suffix(dst.suffix+'.part')
    total = None
    for attempt in range(tries):
        have = part.stat().st_size if part.exists() else 0
        req = urllib.request.Request(url, headers={'Range': f'bytes={have}-'} if have else {})
        try:
            with urllib.request.urlopen(req, timeout=60) as r:
                if r.status == 200 and have:      # server ignored the range: start over
                    have = 0
                    part.unlink()
                length = int(r.headers.get('Content-Length', 0))
                total = have+length if length else total
                with part.open('ab') as f:
                    while True:
                        buf = r.read(chunk)
                        if not buf:
                            break
                        f.write(buf)
            if total is None or part.stat().st_size >= total:
                part.rename(dst)
                return
        except (OSError, urllib.error.URLError) as exc:
            print(f'  retry {attempt+1}/{tries} after {type(exc).__name__}: {exc}', flush=True)
        time.sleep(min(2**attempt, 30))
    raise RuntimeError(f'download failed after {tries} tries: {url}')


def download(ids=None, root: Path = ASSETS):
    root.mkdir(parents=True, exist_ok=True)
    ids = list(ids or CATALOG)
    for src in {CATALOG[o]['source'].split(':', 1)[1] for o in ids if CATALOG[o].get('source', '').startswith('retexture:')}:
        if src not in ids:
            ids.insert(0, src)                     # the YCB mesh a re-textured object is made from
    for oid in ids:
        if CATALOG.get(oid, {}).get('source'):
            make(oid, root)
            continue
        target = root/oid/'google_16k'/'textured.obj'
        if target.exists():
            continue
        tgz = root/f'{oid}.tgz'
        print('downloading', oid, flush=True)
        fetch(URL.format(oid), tgz)
        with tarfile.open(tgz) as t:
            members = [m for m in t.getmembers() if m.name.startswith(f'{oid}/google_16k/')
                       and '..' not in Path(m.name).parts and (m.isfile() or m.isdir())]
            t.extractall(root, members=members)
        tgz.unlink()


# ---------------------------------------------------------------- generated objects
def texture(kind: str, size=512, seed=0):
    """Procedural material textures (PIL image) for the generated objects."""
    from PIL import Image, ImageFilter
    rng = np.random.default_rng(seed)
    n = lambda s: np.asarray(Image.fromarray((rng.random((size, size))*255).astype(np.uint8)).filter(
        ImageFilter.GaussianBlur(s)), np.float32)/255.
    y, x = np.mgrid[:size, :size]/size
    if kind in ('paper', 'paper_white'):              # kraft / white paper: fibres, a printed band
        base = np.array([176., 132., 86.]) if kind == 'paper' else np.array([236., 232., 224.])
        fib = (n(.6)-.5)*28+(n(3)-.5)*18
        img = base+fib[..., None]
        band = (np.abs(y-.62) < .06)
        img[band] = img[band]*.35+np.array([150., 40., 35.])*.65 if kind == 'paper' else img[band]*.4+np.array([40., 90., 160.])*.6
    elif kind == 'glass':                            # pale green-blue, bright streaks, darker rim
        base = np.array([175., 215., 215.])
        streak = np.clip(np.sin((x+y)*40+n(8)*6)*.5+.5, 0, 1)**8*90
        rim = (np.minimum(np.minimum(x, 1-x), np.minimum(y, 1-y)) < .05)*-55
        img = base+(streak+rim+(n(2)-.5)*10)[..., None]
    elif kind == 'paper_cup_print':                  # white paperboard, a printed coffee band, the side seam
        img = np.array([244., 242., 236.])+((n(.6)-.5)*10)[..., None]
        band = (y > .30) & (y < .62)
        img[band] = np.array([120., 72., 48.])+((n(1.5)-.5)*12)[band][..., None]
        beans = band & (((x*8) % 1-.5)**2/.03+((y-.46)*8)**2/.6 < .35)
        img[beans] = (236, 224, 200)
        img[(np.abs(x-.02) < .006)] *= .9                                    # glued seam
        img[y > .955] = (250, 250, 248)                                       # rolled rim
    elif kind == 'glass_clear':                      # clear glass (rendered at render_opacity): faint green-grey tint,
        img = np.array([228., 238., 236.])+((n(6)-.5)*6)[..., None]          # a brighter rim and thick base
        img[(y > .965) | (y < .14)] *= 1.05
    elif kind == 'tofu':                             # soft tofu: creamy white, fine pores, a little moist sheen
        base = np.array([238., 234., 216.])
        img = base+((n(.5) > .8)*-12+(n(4)-.5)*10)[..., None]
    elif kind == 'eggshell':                         # off-white with brown speckles
        base = np.array([226., 205., 178.])
        speck = (n(.7) > .78)*-55
        img = base+((n(4)-.5)*16+speck)[..., None]
    elif kind == 'iron':                             # dark brushed steel, scratches, rust spots
        base = np.array([92., 94., 98.])
        brush = (np.asarray(Image.fromarray((rng.random((size, 1))*255).astype(np.uint8).repeat(size, 1)), np.float32)/255.-.5)*30
        rust = (n(6) > .7)*1.
        img = base+(brush+(n(.8)-.5)*12)[..., None]
        img = img*(1-.5*rust[..., None])+np.array([130., 70., 40.])*.5*rust[..., None]
    else:
        raise ValueError(kind)
    return Image.fromarray(np.clip(img, 0, 255).astype(np.uint8))


def _box_mesh(size, n=8):
    """Box whose six faces are n x n grids, each face on its own tile of a 3 x 2 UV atlas (a painted mark stays on
    its face)."""
    V, F, UV = [], [], []
    h = np.asarray(size)/2
    faces = [(0, 1, 2, 1), (0, 1, 2, -1), (1, 2, 0, 1), (1, 2, 0, -1), (2, 0, 1, 1), (2, 0, 1, -1)]
    g = np.linspace(-1, 1, n+1)
    for k, (a, b, c, sgn) in enumerate(faces):
        base = len(V)
        for i in g:
            for j in g:
                p = np.zeros(3)
                p[a], p[b], p[c] = i*h[a], j*h[b]*sgn, sgn*h[c]
                V.append(p)
                tu, tv = k % 3, k//3
                UV.append([(tu+.03+.94*(i+1)/2)/3, (tv+.03+.94*(j+1)/2)/2])
        for i in range(n):
            for j in range(n):
                q = base+i*(n+1)+j
                F += [[q, q+n+1, q+1], [q+1, q+n+1, q+n+2]]
    import trimesh
    V, F = np.array(V), np.array(F)
    # outward winding on every face (the box is convex and centred: the normal must point away from the centre;
    # fix_normals cannot orient faces that share no vertices, so half the box rendered and collided inside out)
    t = V[F]
    n = np.cross(t[:, 1]-t[:, 0], t[:, 2]-t[:, 0])
    flip = (n*t.mean(1)).sum(1) < 0
    F[flip] = F[flip][:, ::-1]
    return trimesh.Trimesh(V, F, process=False), np.array(UV)


def _egg_mesh(size):
    """Egg lying on its side (an upright egg falls over): long axis along y (the grasp closes along x), pointed end
    towards +y. size = extents (x, y, z)."""
    import trimesh
    s = trimesh.creation.icosphere(subdivisions=4, radius=1.)
    v = s.vertices.copy()
    r = v/np.linalg.norm(v, axis=1, keepdims=True)
    uv = np.c_[np.arctan2(r[:, 2], r[:, 0])/(2*np.pi)+.5, 1-np.arccos(np.clip(r[:, 1], -1, 1))/np.pi]
    v[:, 1] = np.where(v[:, 1] > 0, v[:, 1]*1.12, v[:, 1]*.88)       # pointed end, blunt end
    v *= np.asarray(size)/(v.max(0)-v.min(0))
    v -= (v.max(0)+v.min(0))/2
    return trimesh.Trimesh(v, s.faces, process=False), uv


def make(oid: str, root: Path = ASSETS):
    """Write a generated object in the YCB layout (<id>/google_16k/textured.obj + mtl + texture png)."""
    import trimesh
    from trimesh.visual import TextureVisuals
    info = CATALOG[oid]
    out = root/oid/'google_16k'
    if (out/'textured.obj').exists():
        return
    src = info['source']
    if src.startswith('repo:'):                    # converted model kept in the repository (configs/v1/...)
        import shutil
        src_dir = Path(__file__).resolve().parents[1]/'configs/v1'/src.split(':', 1)[1]
        if not (src_dir/'textured.obj').exists():
            raise FileNotFoundError(f'{src_dir}/textured.obj missing (git pull; *.obj is git-ignored, add with -f)')
        out.mkdir(parents=True, exist_ok=True)
        for f in src_dir.iterdir():
            shutil.copy(f, out/f.name)
        print('installed', oid, '->', out, flush=True)
        return
    if src.startswith('retexture:'):
        m = trimesh.load(mesh_path(src.split(':', 1)[1], root), force='mesh', process=False)
        img = m.visual.material.image
        m.visual = TextureVisuals(uv=m.visual.uv, image=texture(info['texture'], size=max(img.size)))
    elif src == 'revolve':                         # solid of revolution of an (r, z) profile; cylindrical UV
        m = trimesh.creation.revolve(np.asarray(info['profile'], float), sections=64)
        m.merge_vertices()
        v = m.vertices
        uv = np.c_[np.arctan2(v[:, 1], v[:, 0])/(2*np.pi)+.5, v[:, 2]/v[:, 2].max()]
        m.visual = TextureVisuals(uv=uv, image=texture(info['texture']))
    else:
        m, uv = _box_mesh(info['size_m']) if src == 'box' else _egg_mesh(info['size_m'])
        m.visual = TextureVisuals(uv=uv, image=texture(info['texture']))
    out.mkdir(parents=True, exist_ok=True)
    obj = trimesh.exchange.obj.export_obj(m, include_texture=True, mtl_name='textured.mtl', return_texture=True)
    text, files = obj
    (out/'textured.obj').write_text(text)
    for name, data in files.items():
        if name.endswith('.mtl'):                      # full-strength texture (trimesh writes Kd 0.4)
            data = b'\n'.join(l for l in data.split(b'\n') if not l.startswith((b'Ka', b'Kd', b'Ks')))
            data = data.replace(b'newmtl material_0', b'newmtl material_0\nKa 1 1 1\nKd 1 1 1\nKs 0 0 0')
        (out/name).write_bytes(data)
    print('made', oid, '->', out, flush=True)


def mesh_path(oid: str, root: Path = ASSETS) -> Path:
    return root/oid/'google_16k'/'textured.obj'


def load(oid: str, root: Path = ASSETS) -> dict:
    """Textured mesh and the object frame used everywhere in risk_mvp: origin at the bounding-box centre,
    z up as in the YCB google_16k files. `offset` is the translation from the file frame to that frame
    (place the Genesis morph at pos + offset_world so the object frame lands at pos)."""
    path = mesh_path(oid, root)
    m = trimesh.load(path, force='mesh', process=False)
    center = m.bounds.mean(0)
    m.apply_translation(-center)
    info = dict(CATALOG[oid])
    info.update(id=oid, path=str(path), mesh=m, offset=(-center).tolist(),
                extent_m=(m.bounds[1]-m.bounds[0]).tolist(), strength_range_N=CATEGORIES[info['category']])
    return info


def region_spec(oid: str, root: Path = ASSETS) -> dict:
    """regions.object_mesh spec for this object (geometry only, object frame)."""
    return dict(mesh_path=str(mesh_path(oid, root)))


def paint_cue(oid: str, part, region: int, out_dir: Path, root: Path = ASSETS, style: Optional[str] = None,
              strength: float = .9, seed: int = 0) -> Path:
    """Copy of the textured OBJ whose texture is marked inside `region` (regions.Partition computed on
    regions.object_mesh(region_spec(oid)), i.e. the same object frame). Returns the new OBJ path.

    The mark is drawn in UV space over the faces of the region nearest the region centre (about half the
    region's area), so it is visible on the rendered surface and stays inside the region."""
    from PIL import Image, ImageDraw, ImageFilter
    style = style or CATALOG[oid]['cue']
    info = load(oid, root)
    m = info['mesh']
    uv = np.asarray(m.visual.uv)
    tex = m.visual.material.image.convert('RGB')
    W, H = tex.size
    fc = m.triangles_center
    lab = part.region_of(fc)
    sel = np.flatnonzero(lab == region)
    d = np.linalg.norm(fc[sel]-part.centroid[region], axis=1)
    sel = sel[d <= np.quantile(d, .5)]
    mask = Image.new('L', (W, H), 0)
    draw = ImageDraw.Draw(mask)
    for f in sel:
        pts = [(float(u*W), float((1-v)*H)) for u, v in uv[m.faces[f]]]
        draw.polygon(pts, fill=255)
    mask = mask.filter(ImageFilter.GaussianBlur(2))
    rng = np.random.default_rng(seed)
    arr = np.asarray(tex).astype(np.float32)
    m01 = np.asarray(mask).astype(np.float32)/255.
    a = m01[..., None]*strength
    inside = m01 > .5
    base = arr[inside].mean(0) if inside.any() else arr.reshape(-1, 3).mean(0)
    lum = float(base@[.299, .587, .114])/255.
    # The mark must stand out from this object's own colour: dark mark on light surfaces,
    # pale mark (mould / scuff) on dark ones (plum, brick, deep red).
    if style == 'bruise':
        colour = (np.array([75., 45., 20.]) if lum > .35 else np.array([205., 195., 160.]))+rng.normal(0, 5, 3)
        noise = rng.normal(1., .08, arr.shape[:2])[..., None]
        arr = arr*(1-a)+colour*noise*a
    else:   # crease: streaked mark, darker on light surfaces, lighter on dark ones
        streak = (np.sin(np.arange(W)[None, :]/3.+rng.uniform(0, 6))*.5+.5)[..., None]
        target = np.array([40., 35., 30.]) if lum > .35 else np.array([215., 210., 200.])
        k = a*(.65+.3*streak)
        arr = arr*(1-k)+target*k
    after = arr[inside].mean(0) if inside.any() else base
    paint_cue.last_contrast = dict(base_rgb=base.round(1).tolist(), mark_rgb=after.round(1).tolist(),
                                   delta_luma=round(float((after-base)@[.299, .587, .114])/255., 3))
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = f'{oid}_cue_r{region}'
    Image.fromarray(arr.clip(0, 255).astype(np.uint8)).save(out_dir/f'{stem}.png')
    (out_dir/f'{stem}.mtl').write_text(f'newmtl material_0\nmap_Kd {stem}.png\n')
    src = Path(info['path']).read_text().splitlines()
    lines = [f'mtllib {stem}.mtl' if l.startswith('mtllib') else l for l in src]
    (out_dir/f'{stem}.obj').write_text('\n'.join(lines)+'\n')
    return out_dir/f'{stem}.obj'


if __name__ == '__main__':
    cmd = sys.argv[1] if len(sys.argv) > 1 else 'summary'
    if cmd == 'download':
        download()
    for oid in CATALOG:
        if mesh_path(oid).exists():
            i = load(oid)
            print(oid.ljust(18), i['category'].ljust(11), 'extent mm', np.round(np.array(i['extent_m'])*1000),
                  'mass g', i['mass_kg']*1000, 'strength N', i['strength_range_N'])
        else:
            print(oid, 'not downloaded')
