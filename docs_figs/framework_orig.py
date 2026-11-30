"""The user's framework figure, redrawn as an editable SVG with six corrections only:
  (b) 1 no pairwise "which is stronger" (not implemented)      2 the prior curves come from a label -> prior map
  (d) 3 goal: as much grip margin as the damage budget allows   4 priorities in order   5 inputs line
  (e) 6 grouped into a fast loop (within one grasp) and a slow loop (after it, back to (c)); shake added
  python docs_figs/framework_orig.py   -> docs_figs/framework_orig.svg (+ .png, 2x)
"""
from __future__ import annotations

import math
from html import escape
from pathlib import Path

W, H = 2000, 830
OUT = Path(__file__).resolve().parent
P: list[str] = []
FONT = "Helvetica, Arial, 'PingFang SC', 'Microsoft YaHei', 'WenQuanYi Zen Hei', sans-serif"
K = dict(ink='#1f2933', sub='#52606d', grid='#adb5bd',
         a='#3b5bdb', a_bg='#f4f6fb', b='#7048e8', b_bg='#f6f3ff', c='#e03131', c_bg='#fff5f5',
         d='#2f9e44', d_bg='#f1fbf3', e='#495057', e_bg='#f8f9fa', pink='#d6336c',
         blue='#1c7ed6', blue_bg='#e7f5ff', red='#e03131', red_bg='#fff0f0',
         fr='#e03131', no='#f59f00', st='#2f9e44', idx='#f76707', mid='#2b8a3e', thumb='#1c7ed6')


def add(s):
    P.append(s)


def rect(x, y, w, h, fill, stroke, sw=2, rx=14, dash=None):
    d = f' stroke-dasharray="{dash}"' if dash else ''
    add(f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" rx="{rx}" fill="{fill}" stroke="{stroke}" '
        f'stroke-width="{sw}"{d}/>')


def text(x, y, s, size=14, color=None, weight='normal', anchor='start', style='normal'):
    add(f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" fill="{color or K["ink"]}" font-weight="{weight}" '
        f'text-anchor="{anchor}" font-style="{style}">{escape(s)}</text>')


def rows(x, y, items, size=14, lh=1.38):
    for it in items:
        s, o = (it, {}) if isinstance(it, str) else it
        sz = o.get('size', size)
        text(x+o.get('dx', 0), y, s, sz, o.get('color'), o.get('weight', 'normal'), o.get('anchor', 'start'),
             o.get('style', 'normal'))
        y += sz*lh
    return y


def arrow(x1, y1, x2, y2, color='#495057', sw=2, head=9, dash=None):
    d = f' stroke-dasharray="{dash}"' if dash else ''
    add(f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" stroke="{color}" stroke-width="{sw}"{d}/>')
    a = math.atan2(y2-y1, x2-x1)
    pts = [(x2, y2), (x2-head*math.cos(a-.42), y2-head*math.sin(a-.42)), (x2-head*math.cos(a+.42), y2-head*math.sin(a+.42))]
    add(f'<polygon points="{" ".join(f"{px:.1f},{py:.1f}" for px, py in pts)}" fill="{color}"/>')


def panel(x, y, w, h, key, title, sub, col, bg):
    rect(x, y, w, h, bg, col, 2.4, 16)
    text(x+16, y+34, f'({key}) {title}', 21, col, 'bold')
    text(x+16, y+58, sub, 14, K['sub'], style='italic')


def strawberry(cx, cy, s=1., regions=True, weak=True, labels=True, fingers=False, seeds=True):
    """Strawberry outline (point down), dashed region borders, R1-R5, an optional bruise and finger markers."""
    w, h = 120*s, 150*s
    d = (f'M{cx},{cy+h*.55} C{cx-w*.9},{cy+h*.2} {cx-w*1.05},{cy-h*.45} {cx-w*.25},{cy-h*.45} '
         f'C{cx-w*.08},{cy-h*.47} {cx+w*.08},{cy-h*.47} {cx+w*.25},{cy-h*.45} '
         f'C{cx+w*1.05},{cy-h*.45} {cx+w*.9},{cy+h*.2} {cx},{cy+h*.55} Z')
    add(f'<path d="{d}" fill="#e8484f" stroke="#b02a37" stroke-width="{2*s:.1f}"/>')
    if seeds:
        for i in range(-3, 4):
            for j in range(-2, 4):
                px, py = cx+i*w*.24+(j % 2)*w*.12, cy+j*h*.18-h*.08
                if abs(px-cx)/w+abs(py-cy+h*.05)/h < .72:
                    add(f'<ellipse cx="{px:.1f}" cy="{py:.1f}" rx="{2.2*s:.1f}" ry="{3.2*s:.1f}" fill="#ffe066"/>')
    for k in range(5):            # calyx
        a = -math.pi/2+(k-2)*.5
        add(f'<path d="M{cx},{cy-h*.47} Q{cx+math.cos(a)*w*.35:.1f},{cy-h*.47+math.sin(a)*h*.05-6*s:.1f} '
            f'{cx+math.cos(a)*w*.62:.1f},{cy-h*.47+math.sin(a)*h*.12+10*s:.1f}" stroke="#2b8a3e" '
            f'stroke-width="{7*s:.1f}" fill="none" stroke-linecap="round"/>')
    if weak:
        add(f'<ellipse cx="{cx-w*.42:.1f}" cy="{cy+h*.02:.1f}" rx="{w*.24:.1f}" ry="{h*.15:.1f}" fill="#8d5524" '
            f'fill-opacity=".75"/>')
    if regions:
        for ang in (-60, 20, 95, 160, 230):
            a = math.radians(ang)
            add(f'<line x1="{cx}" y1="{cy}" x2="{cx+math.cos(a)*w*.85:.1f}" y2="{cy+math.sin(a)*h*.5:.1f}" '
                f'stroke="#fff" stroke-width="{1.6*s:.1f}" stroke-dasharray="5 4"/>')
        if labels:
            for lab, ang in (('R1', -20), ('R2', 58), ('R3', 128), ('R4', 195), ('R5', 265)):
                a = math.radians(ang)
                tx, ty = cx+math.cos(a)*w*.48, cy+math.sin(a)*h*.3
                add(f'<circle cx="{tx:.1f}" cy="{ty-5*s:.1f}" r="{13*s:.1f}" fill="#fff" fill-opacity=".85"/>')
                text(tx, ty, lab, 13*s, '#c92a2a', 'bold', 'middle')
    if fingers:
        for (fx, fy, lab, col, dx, dy) in ((cx-w*1.05, cy-h*.05, 'I', K['idx'], 1, 0), (cx+w*1.05, cy-h*.05, 'T', K['thumb'], -1, 0),
                                           (cx-w*.75, cy+h*.55, 'M', K['mid'], .7, -.7)):
            add(f'<circle cx="{fx:.1f}" cy="{fy:.1f}" r="{15*s:.1f}" fill="{col}"/>')
            text(fx, fy+5*s, lab, 14*s, '#fff', 'bold', 'middle')
            arrow(fx+dx*18*s, fy+dy*18*s, fx+dx*42*s, fy+dy*42*s, col, 2.4*s, 9*s)


def lognorm_pdf(f, m, sd):
    return 0. if f <= 0 else math.exp(-.5*((math.log(f/m))/sd)**2)/(f*sd*math.sqrt(2*math.pi))


def lognorm_cdf(f, m, sd):
    return 0. if f <= 0 else .5*(1+math.erf(math.log(f/m)/(sd*math.sqrt(2))))


def plot(x0, y0, w, h, fn, curves, xmax, ymax, xlabel, ylabel, ticks=None):
    add(f'<line x1="{x0}" y1="{y0+h}" x2="{x0+w}" y2="{y0+h}" stroke="{K["grid"]}" stroke-width="1.4"/>')
    add(f'<line x1="{x0}" y1="{y0}" x2="{x0}" y2="{y0+h}" stroke="{K["grid"]}" stroke-width="1.4"/>')
    for t in (ticks or []):
        tx = x0+w*t/xmax
        text(tx, y0+h+15, f'{t:g}', 11, K['sub'], anchor='middle')
    text(x0+w/2, y0+h+32, xlabel, 12.5, K['sub'], anchor='middle')
    add(f'<text x="{x0-12}" y="{y0+h/2}" font-size="12.5" fill="{K["sub"]}" text-anchor="middle" '
        f'transform="rotate(-90 {x0-12} {y0+h/2})">{escape(ylabel)}</text>')
    fs = [xmax*i/200 for i in range(1, 201)]
    for (m, sd, col, lw) in curves:
        pts = ' '.join(f'{x0+w*f/xmax:.1f},{y0+h-h*min(fn(f, m, sd), ymax)/ymax:.1f}' for f in fs)
        add(f'<polyline points="{pts}" fill="none" stroke="{col}" stroke-width="{lw}"/>')


add(f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" font-family="{FONT}">')
add(f'<rect width="{W}" height="{H}" fill="#fff"/>')

# ---------------------------------------------------------------- banners (unchanged)
rect(322, 6, 812, 70, K['blue_bg'], K['blue'], 2, 12)
text(728, 36, 'Too little force → slip: observable, recoverable', 21, K['blue'], 'bold', 'middle')
text(728, 62, 'the minimum holding force can be learned online from slip', 15.5, K['blue'], anchor='middle')
rect(1268, 6, 722, 70, K['red_bg'], K['red'], 2, 12)
text(1629, 36, 'Too much force → damage: irreversible, often no precursor', 21, K['red'], 'bold', 'middle')
text(1629, 62, '"did not break" only says the limit is higher (censored) → keep a belief about each region\'s limit',
     14.5, K['red'], anchor='middle')

PY, PH = 92, 650
A = (6, 336)
B = (360, 358)
C = (740, 422)
D = (1184, 364)
E = (1570, 424)

# ---------------------------------------------------------------- (a) unchanged
x, w = A
panel(x, PY, w, PH, 'a', 'Object, regions, grasp', 'unknown local fragility', K['a'], K['a_bg'])
text(x+20, PY+118, 'hidden weak region', 15, K['red'], 'bold')
text(x+20, PY+137, '(bruise-prone)', 15, K['red'])
arrow(x+96, PY+146, x+118, PY+236, K['red'], 1.6, 8)
strawberry(x+w/2+8, PY+300, 1.12, fingers=True)
rows(x+16, PY+500, [
    '• the surface is split into a few regions',
    '• each region can take a different force: unknown',
    '• tripod grasp: thumb vs. index + middle',
    ('index and middle touch different regions', dict(dx=12)),
    '• pictures from several views, regions numbered',
    ('(a weak spot may or may not be visible)', dict(dx=12)),
], 14)

# ---------------------------------------------------------------- (b) changes 1 and 2
x, w = B
panel(x, PY, w, PH, 'b', 'VLM semantic prior', '', K['b'], K['b_bg'])
for i in range(4):
    vx = x+18+i*83
    rect(vx, PY+52, 74, 70, '#fff', '#ced4da', 1.2, 6)
    add(f'<g transform="translate({vx+37},{PY+88}) scale(.33) translate({-(vx+37)},{-(PY+88)})">')
    strawberry(vx+37, PY+88, 1., regions=False, weak=(i == 2), labels=False, seeds=False)
    add('</g>')
    text(vx+37, PY+138, f'view {i+1}', 12, K['sub'], anchor='middle')
arrow(x+w/2, PY+146, x+w/2, PY+164, K['b'])
rect(x+60, PY+166, w-120, 52, '#e5dbff', K['b'], 2, 10)
text(x+w/2, PY+203, 'VLM', 32, K['b'], 'bold', 'middle')
rows(x+16, PY+244, [('输出方向性的语义判断：每块的易碎程度；置信度', dict(size=14.5, color=K['b']))], 14.5)   # change 1
y = PY+276
for lab, cls, cf, col in (('R1', 'normal', .7, K['ink']), ('R2', 'strong', .9, K['ink']), ('R3', 'fragile', .6, K['red']),
                          ('R4', 'normal', .5, K['ink']), ('R5', 'strong', .9, K['ink'])):
    text(x+22, y, f'{lab} {cls} {cf:.1f}', 15, col, 'bold' if col == K['red'] else 'normal')
    y += 22
text(x+22, y+4, '+ object-level strength class', 14, K['sub'], style='italic')   # change 1: no pairwise line
text(x+w/2, PY+432, 'first guess per region (before touching)', 14.5, K['ink'], 'bold', 'middle')
text(x+w/2, PY+452, '(label → prior: fragile 0.45× / normal 1× / strong 1.4×)', 12.5, K['b'], anchor='middle')  # change 2
plot(x+40, PY+466, w-64, 128, lognorm_pdf, [(1.4, .38, K['fr'], 2.4), (3.0, .42, K['no'], 2.4), (4.4, .42, K['st'], 2.4)],
     10, .8, 'force the region can take (N)', '', ticks=[0, 2, 4, 6, 8, 10])
for i, (lab, col) in enumerate((('fragile', K['fr']), ('normal', K['no']), ('strong', K['st']))):
    add(f'<line x1="{x+w-108}" y1="{PY+480+i*17}" x2="{x+w-88}" y2="{PY+480+i*17}" stroke="{col}" stroke-width="2.6"/>')
    text(x+w-82, PY+485+i*17, lab, 12, K['sub'])

# ---------------------------------------------------------------- (c) unchanged
x, w = C
panel(x, PY, w, PH, 'c', 'Damage belief', '', K['c'], K['c_bg'])
text(x+16, PY+60, '結合过往抓取记录和大模型的判断', 15, K['c'])
text(x+16, PY+90, 'region cards', 15, K['ink'], 'bold')
for i, col in enumerate(('#d0ebff', '#ffe8cc', '#d3f9d8', '#e5dbff', '#ffe3e3')):
    rect(x+16+i*37, PY+100, 33, 40, col, '#868e96', 1.2, 6)
    text(x+32.5+i*37, PY+126, f'R{i+1}', 12.5, K['ink'], 'bold', 'middle')
text(x+16, PY+158, 'VLM guess, shape, touch,', 12, K['sub'])
text(x+16, PY+173, 'force so far', 12, K['sub'])
text(x+214, PY+90, 'past grasps (record)', 15, K['ink'], 'bold')
for s_, col, xx, ww in (('≥2.1 N', K['st'], 210, 52), ('≥1.0 N', K['st'], 266, 52), ('(1.2–1.35] N', K['red'], 322, 78)):
    rect(x+xx, PY+102, ww, 30, '#fff', col, 1.6, 6)
    text(x+xx+ww/2, PY+122, s_, 11.5, col, 'bold', 'middle')
rect(x+w-20, PY+102, 18, 30, '#fff3bf', '#f59f00', 1.4, 5)
text(x+w-11, PY+123, '★', 12, '#f59f00', anchor='middle')
text(x+w-4, PY+150, 'trust token', 11, K['sub'], anchor='end')
arrow(x+w/2, PY+182, x+w/2, PY+200, K['c'])
rect(x+16, PY+202, w-32, 74, '#ffe3e3', K['c'], 2, 10)
text(x+w/2, PY+228, 'CensorFormer', 19, K['c'], 'bold', 'middle')
text(x+w/2, PY+249, 'regions read the archive;', 12.5, K['ink'], anchor='middle')
text(x+w/2, PY+266, 'the trust token checks how often the VLM was right', 12.5, K['ink'], anchor='middle')
arrow(x+w/2, PY+276, x+w/2, PY+292, K['c'])
text(x+150, PY+306, 'risk curve per region', 14.5, K['ink'], 'bold', 'middle')
plot(x+44, PY+318, 210, 200, lognorm_cdf, [(1.27, .07, K['fr'], 3), (2.5, .35, '#4dabf7', 2), (3.6, .35, '#9775fa', 2),
                                            (5.0, .35, '#74c0fc', 2), (6.0, .35, '#b197fc', 2)],
     10, 1., 'force on region (N)', 'chance of damage', ticks=[0, 2, 4, 6, 8, 10])
add(f'<line x1="{x+44}" y1="{PY+318+200*.95:.1f}" x2="{x+254}" y2="{PY+318+200*.95:.1f}" stroke="{K["ink"]}" '
    f'stroke-width="1.2" stroke-dasharray="4 3"/>')
text(x+252, PY+318+200*.95-5, 'risk budget', 11, K['ink'], anchor='end')
for i, (lab, col) in enumerate((('R1', '#4dabf7'), ('R2', '#9775fa'), ('R3', K['fr']), ('R4', '#74c0fc'), ('R5', '#b197fc'))):
    add(f'<line x1="{x+200}" y1="{PY+400+i*15}" x2="{x+216}" y2="{PY+400+i*15}" stroke="{col}" stroke-width="2.4"/>')
    text(x+220, PY+404+i*15, lab, 11, K['sub'])
rows(x+282, PY+340, [
    ('learn from outcomes', dict(weight='bold', color=K['c'], size=14.5)),
    ('"held 2 N, no damage"', dict(size=13)),
    ('→ its limit is above 2 N', dict(size=13)),
    ('', dict(size=6)),
    ('"broke between', dict(size=13)),
    ('1.2 and 1.35 N"', dict(size=13)),
    ('→ its limit is in there', dict(size=13)),
    ('', dict(size=6)),
    ('the curves are trained', dict(size=13, color=K['c'])),
    ('to agree with both', dict(size=13, color=K['c'])),
], 13)
rows(x+282, PY+590, [('more past grasps, better', dict(size=11.5, color=K['sub'])),
                     ('estimates (synthetic check)', dict(size=11.5, color=K['sub']))], 11.5)

# ---------------------------------------------------------------- (d) changes 3, 4, 5
x, w = D
panel(x, PY, w, PH, 'd', 'Risk-aware force allocation', 'fast loop · a small optimisation each step', K['d'], K['d_bg'])
strawberry(x+w/2, PY+170, .62, fingers=True, labels=False)
y = rows(x+16, PY+268, [
    ('inputs: risk curves · contact points & normals ·', dict(size=12.5, color=K['sub'])),                     # change 5
    ('object pose · mass (estimated on hardware)', dict(size=12.5, color=K['sub'])),
    ('goal: within the damage budget, as much grip', dict(size=13.5, weight='bold')),                         # change 3
    ('margin as possible; smooth over time', dict(size=13.5, weight='bold')),
    ('1. hold the object against gravity', dict(size=13.5)),                                                  # change 4
    ('2. never let a finger slip (hard friction floor)', dict(size=13.5)),
    ('3. keep the total chance of damage ≤ 5%', dict(size=13.5)),
    ('4. within that, keep as much extra grip', dict(size=13.5)),
    ('    against slip as possible', dict(size=13.5)),
    ('5. stay within the finger motors\' limits', dict(size=13.5)),
], 13.5, 1.36)
rows(x+16, y+4, [('slip is recoverable, damage is not — the finger', dict(size=12.5, color=K['blue'], style='italic')),
                 ('on a risky region gives up its slip margin first', dict(size=12.5, color=K['blue'], style='italic'))], 12.5)
gx, gy, gw, gh = x+40, PY+556, w-70, 64
add(f'<line x1="{gx}" y1="{gy+gh}" x2="{gx+gw}" y2="{gy+gh}" stroke="{K["grid"]}" stroke-width="1.4"/>')
add(f'<line x1="{gx}" y1="{gy}" x2="{gx}" y2="{gy+gh}" stroke="{K["grid"]}" stroke-width="1.4"/>')
text(gx-8, gy+gh/2+4, 'N', 12, K['sub'], anchor='end')
for j, (lab, vi, vm) in enumerate((('ignore risk', 1.0, 1.0), ('weak under index', .55, 1.25), ('weak under middle', 1.25, .55))):
    bx = gx+18+j*(gw/3)
    for k, (v, col) in enumerate(((vi, K['idx']), (vm, K['mid']))):
        add(f'<rect x="{bx+k*24:.1f}" y="{gy+gh-gh*v/1.3:.1f}" width="20" height="{gh*v/1.3:.1f}" fill="{col}"/>')
    text(bx+22, gy+gh+16, lab, 10.5, K['sub'], anchor='middle')
add(f'<rect x="{gx+gw-92}" y="{gy-16}" width="12" height="10" fill="{K["idx"]}"/>')
text(gx+gw-76, gy-7, 'index', 11, K['sub'])
add(f'<rect x="{gx+gw-40}" y="{gy-16}" width="12" height="10" fill="{K["mid"]}"/>')
text(gx+gw-24, gy-7, 'middle', 11, K['sub'])

# ---------------------------------------------------------------- (e) change 6
x, w = E
panel(x, PY, w, PH, 'e', 'Execute & observe', 'fast loop · 60 Hz control · 300 Hz physics', K['e'], K['e_bg'])
rect(x+12, PY+72, w-24, 380, '#ffffff', K['blue'], 2, 12, dash='7 5')                                       # change 6
text(x+26, PY+94, 'within one grasp — fast loop (60 Hz)', 14.5, K['blue'], 'bold')
boxes = [('target force for each finger', None, '#495057'),
         ('turn forces into joint commands,|correct with the measured force', None, '#495057'),
         ('hand squeezes, lifts 5 cm,|holds 2 s, shakes 1 s', None, '#495057'),
         ('contact forces → force on each region', None, '#495057'),
         ('damage if a region stays above|its hidden limit (simulated)', 'hardware: needs a damage detector', K['red'])]
yy = PY+108
for i, (s, note, col) in enumerate(boxes):
    ls = s.split('|')
    hh = 22+18*len(ls)+(16 if note else 0)
    rect(x+32, yy, w-64, hh, '#fff', col, 1.8, 8)
    for j, l in enumerate(ls):
        text(x+w/2, yy+24+j*18, l, 14, K['ink'], anchor='middle')
    if note:
        text(x+w/2, yy+24+len(ls)*18, note, 12, K['red'], anchor='middle', style='italic')
    yy += hh
    if i < len(boxes)-1:
        arrow(x+w/2, yy+1, x+w/2, yy+13, '#495057', 1.8, 7)
        yy += 14
arrow(x+w/2, PY+452, x+w/2, PY+478, '#495057', 1.8, 8)
rect(x+12, PY+480, w-24, 120, '#fff4e6', '#e8590c', 2, 12, dash='7 5')                                      # change 6
text(x+26, PY+504, 'after the grasp — slow loop', 14.5, '#e8590c', 'bold')
rect(x+32, PY+518, w-64, 66, '#fff', K['red'], 1.8, 8)
for j, l in enumerate(('record for each touched region: held up to some', 'force without damage, or broke within a known range',
                       'appended to this object\'s record (no retraining)')):
    text(x+w/2, PY+540+j*18, l, 13 if j < 2 else 12.5, K['ink'] if j < 2 else '#e8590c', anchor='middle',
         style='normal' if j < 2 else 'italic')

# ---------------------------------------------------------------- arrows between panels (unchanged labels)
for (xa, xb, lab, yv) in ((A[0]+A[1], B[0], '', PY+300), (B[0]+B[1], C[0], 'prior', PY+300),
                          (C[0]+C[1], D[0], 'risk', PY+300), (D[0]+D[1], E[0], 'forces', PY+300)):
    arrow(xa+1, yv, xb-1, yv, '#495057', 2.2, 10)
    if lab:
        tw = 7*len(lab)+10
        rect((xa+xb)/2-tw/2, yv-30, tw, 18, '#fff', '#ced4da', 1, 4)
        text((xa+xb)/2, yv-17, lab, 11.5, K['sub'], anchor='middle')
# ---------------------------------------------------------------- record -> (c) loop (change 6) + bottom note (unchanged)
ex, ey = E[0]+E[1]/2, PY+PH
cxm = C[0]+C[1]/2
add(f'<path d="M{ex},{PY+600} L{ex},{ey+34} L{cxm},{ey+34} L{cxm},{ey+2}" fill="none" stroke="{K["pink"]}" '
    f'stroke-width="2.6"/>')
arrow(cxm, ey+12, cxm, ey+1, K['pink'], 2.6, 11)
text((ex+cxm)/2, ey+70, '抓同一个物体时，新的记录直接加进输入，模型不用重新训练就能给出更准的估计', 19, K['pink'], 'bold', 'middle')

add('</svg>')
svg = '\n'.join(P)
(OUT/'framework_orig.svg').write_text(svg)
print('WROTE', OUT/'framework_orig.svg')
try:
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
    r = subprocess.run(['node', f.name, str(OUT/'framework_orig.svg'), str(OUT/'framework_orig.png'), str(W), str(H)],
                       capture_output=True, text=True)
    print('WROTE', OUT/'framework_orig.png') if r.returncode == 0 else print('PNG not rendered:', r.stderr[-300:])
except Exception as exc:                                  # noqa: BLE001
    print('PNG not rendered:', exc)
