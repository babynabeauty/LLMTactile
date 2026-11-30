"""Framework figure (SVG, editable; PNG rendered with Playwright if available).

  python docs_figs/framework.py            -> docs_figs/framework.svg, docs_figs/framework.png

Drawn from what the code does (risk_mvp/): VLM gives semantic labels only, labels -> log-normal prior,
belief updated in context from censored records (Bayes backbone + optional learned correction), SOCP
allocation with hold > slip floor > damage budget > margin, execution with a fast loop inside a grasp and a
slow loop that appends censored records after it.
"""
from __future__ import annotations

import math
from html import escape
from pathlib import Path

W, H = 1900, 1010
OUT = Path(__file__).resolve().parent
parts: list[str] = []

C = dict(ink='#1f2933', sub='#52606d', faint='#9aa5b1', line='#7b8794',
         blue='#1c64b5', blue_bg='#e8f1fb', red='#c0392b', red_bg='#fdecea',
         a='#5f6b7a', a_bg='#f5f7fa', b='#6741d9', b_bg='#f3f0ff', c='#c92a2a', c_bg='#fff5f5',
         d='#2b8a3e', d_bg='#ebfbee', e='#1971c2', e_bg='#e7f5ff', slow='#e8590c', slow_bg='#fff4e6',
         weak='#e03131', fr='#e03131', no='#f08c00', st='#2f9e44')


def add(s):
    parts.append(s)


def rect(x, y, w, h, fill, stroke, sw=2, rx=14, dash=None, op=1):
    d = f' stroke-dasharray="{dash}"' if dash else ''
    add(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{rx}" fill="{fill}" stroke="{stroke}" '
        f'stroke-width="{sw}"{d} fill-opacity="{op}"/>')


def text(x, y, s, size=14, color=None, weight='normal', anchor='start', style='normal', family=None):
    f = f' font-family="{family}"' if family else ''
    add(f'<text x="{x}" y="{y}" font-size="{size}" fill="{color or C["ink"]}" font-weight="{weight}" '
        f'text-anchor="{anchor}" font-style="{style}"{f}>{escape(s)}</text>')


def lines(x, y, rows, size=14, lh=1.35, color=None, weight='normal'):
    """rows: list of str or (str, dict(color=, weight=, size=, indent=))."""
    yy = y
    for r in rows:
        if isinstance(r, tuple):
            s, o = r
        else:
            s, o = r, {}
        sz = o.get('size', size)
        text(x+o.get('indent', 0), yy, s, sz, o.get('color', color), o.get('weight', weight), style=o.get('style', 'normal'))
        yy += sz*lh
    return yy


def arrow(x1, y1, x2, y2, color=C['line'], sw=2.2, dash=None, head=10):
    d = f' stroke-dasharray="{dash}"' if dash else ''
    add(f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="{color}" stroke-width="{sw}"{d}/>')
    a = math.atan2(y2-y1, x2-x1)
    p1 = (x2-head*math.cos(a-.4), y2-head*math.sin(a-.4))
    p2 = (x2-head*math.cos(a+.4), y2-head*math.sin(a+.4))
    add(f'<polygon points="{x2},{y2} {p1[0]:.1f},{p1[1]:.1f} {p2[0]:.1f},{p2[1]:.1f}" fill="{color}"/>')


def polyarrow(pts, color=C['line'], sw=2.4, dash=None):
    d = f' stroke-dasharray="{dash}"' if dash else ''
    add(f'<polyline points="{" ".join(f"{x},{y}" for x, y in pts[:-1])} {pts[-1][0]},{pts[-1][1]}" fill="none" '
        f'stroke="{color}" stroke-width="{sw}"{d}/>')
    arrow(*pts[-2], *pts[-1], color=color, sw=sw)


def panel(x, y, w, h, key, title, subtitle, col, bg):
    rect(x, y, w, h, bg, col, 2.4)
    add(f'<circle cx="{x+22}" cy="{y+26}" r="14" fill="{col}"/>')
    text(x+22, y+31, key, 15, '#fff', 'bold', 'middle')
    text(x+44, y+32, title, 19, col, 'bold')
    text(x+16, y+56, subtitle, 13.5, C['sub'], style='italic')


def chip(x, y, w, h, s, col, bg='#fff', size=12.5, weight='normal'):
    rect(x, y, w, h, bg, col, 1.6, rx=7)
    text(x+w/2, y+h/2+size*.36, s, size, col, weight, 'middle')


def curve(x0, y0, w, h, xs, ys, col, sw=2.4, dash=None, xmax=None, ymax=None):
    xmax = xmax or max(xs)
    ymax = ymax or max(ys)
    pts = ' '.join(f'{x0+w*x/xmax:.1f},{y0+h-h*y/ymax:.1f}' for x, y in zip(xs, ys))
    d = f' stroke-dasharray="{dash}"' if dash else ''
    add(f'<polyline points="{pts}" fill="none" stroke="{col}" stroke-width="{sw}"{d}/>')


def axes(x0, y0, w, h, xlabel, ylabel):
    add(f'<line x1="{x0}" y1="{y0+h}" x2="{x0+w}" y2="{y0+h}" stroke="{C["line"]}" stroke-width="1.4"/>')
    add(f'<line x1="{x0}" y1="{y0}" x2="{x0}" y2="{y0+h}" stroke="{C["line"]}" stroke-width="1.4"/>')
    text(x0+w/2, y0+h+17, xlabel, 11.5, C['sub'], anchor='middle')
    add(f'<text x="{x0-9}" y="{y0+h/2}" font-size="11.5" fill="{C["sub"]}" text-anchor="middle" '
        f'transform="rotate(-90 {x0-9} {y0+h/2})">{escape(ylabel)}</text>')


def lognormal_pdf(f, med, s):
    return 0 if f <= 0 else math.exp(-.5*((math.log(f)-math.log(med))/s)**2)/(f*s*math.sqrt(2*math.pi))


def lognormal_cdf(f, med, s):
    return 0 if f <= 0 else .5*(1+math.erf((math.log(f)-math.log(med))/(s*math.sqrt(2))))


# ------------------------------------------------------------------ canvas
add(f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" '
    f'font-family="Helvetica, Arial, DejaVu Sans, sans-serif">')
add(f'<rect width="{W}" height="{H}" fill="#ffffff"/>')

# ------------------------------------------------------------------ top: the asymmetry
rect(40, 18, 905, 74, C['blue_bg'], C['blue'], 2)
text(60, 47, 'Too little force  →  slip: observable, recoverable', 18, C['blue'], 'bold')
text(60, 74, 'kept as a slip margin (soft, maximised) above a hard friction floor μ̂ / 1.3', 14.5, C['sub'])
rect(965, 18, 895, 74, C['red_bg'], C['red'], 2)
text(985, 47, 'Too much force  →  damage: irreversible, seen only as censored outcomes', 18, C['red'], 'bold')
text(985, 74, '"did not break at F" says only θ > F  →  keep a belief over each region\'s threshold θ, bound P(damage) ≤ ε',
     14.5, C['sub'])

PY, PH = 112, 712
# ------------------------------------------------------------------ (a) object, regions, grasp
ax_, aw = 30, 300
panel(ax_, PY, aw, PH, 'a', 'Object, regions, grasp', 'unknown local fragility', C['a'], C['a_bg'])
cx, cy, R = ax_+150, PY+215, 95
cols = ['#ffd8a8', '#ffc9c9', '#d0ebff', '#d3f9d8', '#e5dbff']
for i in range(5):
    a0, a1 = 2*math.pi*i/5-math.pi/2, 2*math.pi*(i+1)/5-math.pi/2
    x0, y0 = cx+R*math.cos(a0), cy+R*math.sin(a0)
    x1, y1 = cx+R*math.cos(a1), cy+R*math.sin(a1)
    add(f'<path d="M{cx},{cy} L{x0:.1f},{y0:.1f} A{R},{R} 0 0,1 {x1:.1f},{y1:.1f} Z" fill="{cols[i]}" '
        f'stroke="#fff" stroke-width="2.5"/>')
    am = (a0+a1)/2
    text(cx+.62*R*math.cos(am), cy+.62*R*math.sin(am)+5, f'R{i+1}', 14, C['ink'], 'bold', 'middle')
add(f'<ellipse cx="{cx-45}" cy="{cy+40}" rx="20" ry="13" fill="#8c5a2b" fill-opacity=".55"/>')
text(cx-30, cy+R+24, 'hidden weak spot?', 12, C['weak'], anchor='middle', style='italic')
for (fx, fy, lab, col) in ((cx+R+26, cy, 'T', '#1c64b5'), (cx-R-26, cy-28, 'I', '#e8590c'), (cx-R-26, cy+28, 'M', '#2b8a3e')):
    add(f'<circle cx="{fx}" cy="{fy}" r="15" fill="{col}"/>')
    text(fx, fy+5, lab, 14, '#fff', 'bold', 'middle')
    arrow(fx+(-10 if lab == 'T' else 10), fy, fx+(-22 if lab == 'T' else 22), fy, col, 2.2, head=7)
lines(ax_+16, PY+365, [
    ('Tripod grasp from a snapshot:', dict(weight='bold')),
    'thumb (T) opposes index (I) + middle (M);',
    'I and M touch different regions',
    ('Surface → K regions (FPS on the hull)', dict(weight='bold')),
    'each finger loads one region',
    ('Unknown to the robot', dict(weight='bold', color=C['red'])),
    ('• threshold θ_r of every region', dict(color=C['red'])),
    ('• mass m (estimated on hardware;', dict(color=C['red'])),
    ('   given in simulation)', dict(color=C['red'])),
    ('• true friction μ ≥ lower bound μ̂', dict(color=C['red'])),
    ('Seen: 4 views, regions numbered', dict(weight='bold')),
    'a weak spot may or may not be visible',
], 13.5)

# ------------------------------------------------------------------ (b) VLM semantic prior
bx, bw = 345, 330
panel(bx, PY, bw, PH, 'b', 'VLM semantic prior', 'judgements, not newtons', C['b'], C['b_bg'])
for i in range(4):
    rect(bx+18+i*76, PY+72, 66, 52, '#fff', C['b'], 1.4, rx=6)
    add(f'<circle cx="{bx+51+i*76}" cy="{PY+98}" r="16" fill="#ffc9c9"/>')
    text(bx+51+i*76, PY+138, f'view {i+1}', 11, C['sub'], anchor='middle')
arrow(bx+bw/2, PY+144, bx+bw/2, PY+164, C['b'])
rect(bx+70, PY+166, bw-140, 40, C['b'], C['b'], 1, rx=10)
text(bx+bw/2, PY+192, 'VLM (Astra)', 17, '#fff', 'bold', 'middle')
arrow(bx+bw/2, PY+206, bx+bw/2, PY+226, C['b'])
y = lines(bx+16, PY+246, [
    ('Per region: label + confidence + reason', dict(weight='bold')),
], 13.5)
for i, (r, lab, cf, col) in enumerate((('R1', 'normal', .86, C['no']), ('R2', 'normal', .83, C['no']),
                                       ('R3', 'fragile', .96, C['fr']), ('R4', 'normal', .79, C['no']),
                                       ('R5', 'strong', .80, C['st']))):
    chip(bx+16+i*61, y-6, 56, 40, '', col, '#fff')
    text(bx+44+i*61, y+10, r, 12, C['ink'], 'bold', 'middle')
    text(bx+44+i*61, y+26, f'{lab} {cf:.2f}', 9.5, col, 'bold', 'middle')
y = lines(bx+16, y+56, [
    ('"pale patch: skin missing" → card text', dict(size=12, color=C['sub'], style='italic')),
    ('Object: strength class', dict(weight='bold')),
    ('fragile / normal / strong (no force numbers)', dict(size=12.5)),
], 13.5)
rect(bx+16, y+2, bw-32, 64, '#fff', C['b'], 1.6, rx=9, dash='5 4')
lines(bx+28, y+24, [
    ('label → prior (handwritten map)', dict(weight='bold', color=C['b'])),
    ('class median × {0.45, 1, 1.4}; spread', dict(size=12.5)),
    ('widened when confidence is low', dict(size=12.5)),
], 13)
gx, gy, gw, gh = bx+42, y+100, bw-70, 120
axes(gx, gy, gw, gh, 'force the region can take (N)', 'density')
fs = [i*.05 for i in range(1, 161)]
for med, s, col in ((1.4, .45, C['fr']), (3.2, .4, C['no']), (4.5, .4, C['st'])):
    curve(gx, gy, gw, gh, fs, [lognormal_pdf(f, med, s) for f in fs], col, xmax=8, ymax=.75)
text(gx+gw-4, gy+14, 'prior p₀(θ_r)', 12, C['sub'], anchor='end')
text(gx+12, gy+28, 'fragile', 11, C['fr'], 'bold')
text(gx+gw*.43, gy+gh*.42, 'normal', 11, C['no'], 'bold')
text(gx+gw*.68, gy+gh*.62, 'strong', 11, C['st'], 'bold')

# ------------------------------------------------------------------ (c) damage belief
cx0, cw = 690, 420
panel(cx0, PY, cw, PH, 'c', 'Damage belief', 'per region, updated in context — no test-time training', C['c'], C['c_bg'])
text(cx0+16, PY+86, 'Region cards (one per region)', 13.5, C['ink'], 'bold')
for i in range(5):
    chip(cx0+16+i*46, PY+96, 40, 34, f'R{i+1}', C['c'], '#fff', 12.5, 'bold')
lines(cx0+250, PY+104, [
    ('VLM label, conf., reason', dict(size=11.5)),
    ('geometry · settle touch', dict(size=11.5)),
    ('prior p₀ · own record digest', dict(size=11.5)),
], 11.5, 1.25)
text(cx0+16, PY+160, 'Record of earlier grasps of THIS object', 13.5, C['ink'], 'bold')
for i, (s, col) in enumerate((('R3: θ > 2.1 N', C['st']), ('R1: θ > 1.0 N', C['st']), ('R4: θ ∈ (1.20, 1.35] N', C['red']))):
    chip(cx0+16+[0, 112, 224][i], PY+170, [104, 104, 164][i], 32, s, col, '#fff', 11.5)
text(cx0+16, PY+222, 'survived → lower bound; broke → interval', 12, C['sub'], style='italic')
arrow(cx0+cw/2, PY+230, cx0+cw/2, PY+250, C['c'])
rect(cx0+16, PY+252, cw-32, 58, '#fff', C['c'], 2, rx=10)
lines(cx0+30, PY+276, [
    ('Censored Bayes update (backbone)', dict(weight='bold', color=C['c'])),
    ('shared object scale × region offsets; exact on a grid', dict(size=12.5)),
], 13.5)
arrow(cx0+cw/2, PY+310, cx0+cw/2, PY+330, C['c'])
rect(cx0+16, PY+332, cw-32, 86, '#fff', C['c'], 2, rx=10, dash='6 4')
lines(cx0+30, PY+356, [
    ('CensorFormer: learned correction', dict(weight='bold', color=C['c'])),
    ('cards + record in context; trust token weighs the VLM;', dict(size=12.5)),
    ('outputs a shift / scale of the Bayes posterior', dict(size=12.5)),
    ('(zero-initialised: untrained = Bayes)', dict(size=12, color=C['sub'], style='italic')),
], 13.5)
gx, gy, gw, gh = cx0+52, PY+440, cw-90, 150
axes(gx, gy, gw, gh, 'force on region (N)', 'P(damage)')
fs = [i*.05 for i in range(0, 161)]
for med, s, col, lab in ((1.27, .12, C['fr'], 'R4 (after the break)'), (2.6, .45, C['no'], 'R1'), (4.0, .45, C['st'], 'R3')):
    curve(gx, gy, gw, gh, fs, [lognormal_cdf(f, med, s) for f in fs], col, xmax=8, ymax=1.)
add(f'<line x1="{gx}" y1="{gy+gh-gh*.05}" x2="{gx+gw}" y2="{gy+gh-gh*.05}" stroke="{C["ink"]}" stroke-width="1.3" '
    f'stroke-dasharray="4 3"/>')
text(gx+gw-4, gy+gh-gh*.05-5, 'budget ε = 5 %', 11.5, C['ink'], anchor='end')
text(gx+gw*.22, gy+gh*.30, 'R4', 11.5, C['fr'], 'bold')
text(gx+gw*.40, gy+52, 'R1', 11.5, C['no'], 'bold')
text(gx+gw*.60, gy+80, 'R3', 11.5, C['st'], 'bold')
lines(cx0+16, PY+640, [
    ('Output: risk curve per region', dict(weight='bold')),
    ('H_r(f) = −log P(θ_r > f), convex for the allocator', dict(size=12.5)),
], 13.5)

# ------------------------------------------------------------------ (d) allocation
dx, dw = 1125, 360
panel(dx, PY, dw, PH, 'd', 'Risk-aware force allocation', 'SOCP, re-solved every 4 control ticks (15 Hz)', C['d'], C['d_bg'])
y = lines(dx+16, PY+86, [
    ('Inputs', dict(weight='bold')),
    '• risk curves H_r (from c)',
    '• contact points + normals (snapshot)',
    '• object pose → gravity direction, COM',
    '• mass m (est. on hardware) · friction μ̂',
], 13.5)
rect(dx+16, y+4, dw-32, 236, '#fff', C['d'], 2, rx=10)
y2 = lines(dx+30, y+28, [
    ('Priorities (high → low)', dict(weight='bold', color=C['d'])),
    ('1  hold: grasp wrench balances gravity', dict(size=13)),
    ('2  slip floor (hard): |f_t| ≤ (μ̂ / 1.3) f_n', dict(size=13)),
    ('3  damage budget:', dict(size=13)),
    ('    Σ_r H_r(F_r + margin) ≤ −log(1−ε)', dict(size=13)),
    ('    (per allocation; ε = 5 %)', dict(size=12, color=C['sub'])),
    ('4  within the budget, maximise slip', dict(size=13, weight='bold')),
    ('    margin toward μ̂ / 4  (= stability)', dict(size=13, weight='bold')),
    ('5  finger force limits; smooth in time', dict(size=13)),
    ('accurate belief → firm grip where safe;', dict(size=12, color=C['sub'], style='italic')),
    ('pessimistic belief → light grip', dict(size=12, color=C['sub'], style='italic')),
], 13, 1.36)
gx, gy, gw, gh = dx+56, PY+560, dw-90, 95
axes(gx, gy, gw, gh, '', 'N')
for j, (lab, vals) in enumerate((('weak under I', (.83, 1.42)), ('weak under M', (1.42, .83)))):
    for k, (v, col) in enumerate(zip(vals, ('#e8590c', '#2b8a3e'))):
        bx_ = gx+30+j*130+k*34
        add(f'<rect x="{bx_}" y="{gy+gh-gh*v/1.6:.1f}" width="28" height="{gh*v/1.6:.1f}" fill="{col}"/>')
    text(gx+62+j*130, gy+gh+16, lab, 11.5, C['sub'], anchor='middle')
add(f'<rect x="{gx+gw-70}" y="{gy-4}" width="12" height="12" fill="#e8590c"/>')
text(gx+gw-54, gy+7, 'index', 11, C['sub'])
add(f'<rect x="{gx+gw-70}" y="{gy+12}" width="12" height="12" fill="#2b8a3e"/>')
text(gx+gw-54, gy+23, 'middle', 11, C['sub'])
text(dx+16, PY+PH-14, 'load leaves the weak region where the grasp leaves room', 12, C['sub'], style='italic')
lines(dx+16, PY+520, [('Output: target normal force f* per finger', dict(weight='bold'))], 13.5)

# ------------------------------------------------------------------ (e) execute & record
ex, ew = 1500, 370
panel(ex, PY, ew, PH, 'e', 'Execute & record', 'two loops', C['e'], C['e_bg'])
# fast loop
rect(ex+12, PY+70, ew-24, 380, '#fff', C['e'], 2, rx=10)
text(ex+26, PY+94, 'Within one grasp (fast loop)', 15, C['e'], 'bold')
text(ex+26, PY+113, '60 Hz control · 300 Hz physics', 12.5, C['sub'])
steps = [('targets f* from (d), every 4 ticks', None),
         ('force control: q* = q + Jᵀf/k_p, PI on measured f', None),
         ('contact forces → force on each touched region', None),
         ('damage detector', ('sim: region above θ_r for 3 ticks', 'hardware: needs a detector (force drop / tactile / vision)'))]
yy = PY+136
for i, (s, note) in enumerate(steps):
    rect(ex+26, yy, ew-52, 36 if not note else 64, C['e_bg'], C['e'], 1.3, rx=7)
    text(ex+36, yy+22, s, 12.5, C['ink'], 'bold' if i == 3 else 'normal')
    if note:
        text(ex+36, yy+40, note[0], 11, C['red'], style='italic')
        text(ex+36, yy+55, note[1], 11, C['red'], style='italic')
    yy += (36 if not note else 64)+12
    if i < 3:
        arrow(ex+ew/2, yy-12, ex+ew/2, yy-1, C['e'], 1.8, head=7)
# timeline
text(ex+26, yy+8, 'Grasp timeline (s)', 12.5, C['ink'], 'bold')
segs = [('settle', .25, '#dee2e6'), ('preload', 1., '#a5d8ff'), ('lift 5 cm', 1., '#74c0fc'),
        ('hold', 2., '#4dabf7'), ('shake', 1., '#f783ac'), ('rest', .5, '#dee2e6')]
tot = sum(s[1] for s in segs)
tx, tw = ex+26, ew-52
for name, d, col in segs:
    w_ = tw*d/tot
    add(f'<rect x="{tx:.1f}" y="{yy+16}" width="{w_:.1f}" height="22" fill="{col}" stroke="#fff" stroke-width="1.5"/>')
    if w_ > 28:
        text(tx+w_/2, yy+31, name, 10, C['ink'], anchor='middle')
    tx += w_
text(ex+26, yy+56, 'settle: light touch (thumb 0.4 N), not judged', 10.5, C['sub'])
text(ex+26, yy+70, 'outcome: success / broke / dropped (or turned > 30°)', 10.5, C['sub'])
# slow loop
sy = PY+466
rect(ex+12, sy, ew-24, 232, C['slow_bg'], C['slow'], 2, rx=10)
text(ex+26, sy+24, 'After the grasp (slow loop)', 15, C['slow'], 'bold')
lines(ex+26, sy+48, [
    ('one censored record per touched region:', dict(size=12.5)),
    ('survived at max F  →  θ_r > F', dict(size=12.5, weight='bold')),
    ('broke between L and U  →  θ_r ∈ (L, U]', dict(size=12.5, weight='bold')),
    ('append to THIS object\'s record — the only', dict(size=12.5)),
    ('experience kept; no parameter update', dict(size=12.5)),
    ('hardware: a broken object ends its sequence;', dict(size=11.5, color=C['sub'], style='italic')),
    ('later grasps learn mostly from survivals', dict(size=11.5, color=C['sub'], style='italic')),
    ('touch features of the settle phase also', dict(size=11.5, color=C['sub'], style='italic')),
    ('go into the cards (c)', dict(size=11.5, color=C['sub'], style='italic')),
], 12.5, 1.36)

# ------------------------------------------------------------------ arrows between panels
mid = PY+300
arrow(ax_+aw, PY+98, bx, PY+98, C['line'])
arrow(bx+bw, mid, cx0, mid, C['line'])
arrow(cx0+cw, mid, dx, mid, C['line'])
arrow(dx+dw, mid, ex, mid, C['line'])
# pose feedback inside the grasp: e -> d
polyarrow([(ex+12, PY+280), (ex-7, PY+280), (ex-7, PY+430), (dx+dw, PY+430)], C['e'], 2, dash='5 4')
text(dx+dw-6, PY+448, 'object pose (every 4 ticks)', 11, C['e'], anchor='end')
# record loop: slow box -> c record
by = PY+PH+48
polyarrow([(ex+ew/2, PY+PH), (ex+ew/2, by), (cx0+cw/2, by), (cx0+cw/2, PY+PH)], C['slow'], 2.8)
text((ex+ew/2+cx0+cw/2)/2, by-10, 'next grasp of the same object: new records join the context — the model is not retrained',
     15, C['slow'], 'bold', 'middle')

# ------------------------------------------------------------------ footer legend
fy = H-112
rect(30, fy, W-60, 104, '#f8f9fa', '#ced4da', 1.4, rx=10)
lines(48, fy+28, [
    ('Notes', dict(weight='bold')),
    ('• Solid boxes: implemented and evaluated in simulation. Dashed: the learned correction (c) is optional — with it zero the belief is the censored Bayes update; '
     'the label → prior map (b) is handwritten.', dict(size=12.5)),
    ('• The damage budget is enforced per allocation decision (sum over regions at the current forces), not as a whole-grasp probability. '
     'Mass is known in simulation and must be estimated on hardware.', dict(size=12.5)),
    ('• The thresholds θ_r stay hidden from every component; only the damage detector (e) sees whether a region broke.', dict(size=12.5)),
], 13, 1.4)

add('</svg>')
svg = '\n'.join(parts)
(OUT/'framework.svg').write_text(svg)
print('WROTE', OUT/'framework.svg')
try:
    from playwright.sync_api import sync_playwright
    with sync_playwright() as p:
        b = p.chromium.launch()
        pg = b.new_page(viewport=dict(width=W, height=H), device_scale_factor=2)
        pg.set_content(f'<html><body style="margin:0">{svg}</body></html>')
        pg.screenshot(path=str(OUT/'framework.png'), full_page=True)
        b.close()
    print('WROTE', OUT/'framework.png')
except Exception as exc:                                  # noqa: BLE001
    # no Python Playwright: use Node's (require('playwright'))
    import subprocess
    import tempfile
    js = """
const {chromium} = require('playwright'); const fs = require('fs');
(async () => {
  const [svg, png, w, h] = process.argv.slice(2);
  const b = await chromium.launch();
  const p = await b.newPage({viewport: {width: +w, height: +h}, deviceScaleFactor: 2});
  await p.setContent('<html><body style="margin:0">' + fs.readFileSync(svg, 'utf8') + '</body></html>');
  await p.screenshot({path: png, fullPage: true});
  await b.close();
})();
"""
    with tempfile.NamedTemporaryFile('w', suffix='.js', delete=False) as f:
        f.write(js)
    r = subprocess.run(['node', f.name, str(OUT/'framework.svg'), str(OUT/'framework.png'), str(W), str(H)],
                       capture_output=True, text=True)
    print('WROTE', OUT/'framework.png') if r.returncode == 0 else print('PNG not rendered:', exc, r.stderr[-300:])
