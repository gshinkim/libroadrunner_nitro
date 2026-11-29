"""Digitize Boehm et al. 2014 SI Figure S5C (page 7 rendered at 600 dpi): per panel, the x of the optimum (gray
asterisk) and of both crossings of the profile with the 95% threshold (red dashed line), on the parameter axis.
x axis calibrated from the centres of the tick labels below each panel (values given per panel)."""
import sys
import numpy as np
from PIL import Image

img = np.asarray(Image.open(sys.argv[1]).convert('RGB')).astype(int)
R, G, B = img[..., 0], img[..., 1], img[..., 2]
dark = (R < 90) & (G < 90) & (B < 90)
red = (R > 170) & (G < 110) & (B < 110)
gray = (abs(R - G) < 20) & (abs(G - B) < 20) & (R > 110) & (R < 215)

# panels: (name, box x0, x1 in crop coords, crop origin x, y of the box rows, label-row y range, tick values)
OX = 3100
rows = {'top': (3540 + 128, 3540 + 440, (3990 + 0, 3990 + 32)), 'bot': (3990 + 125, 3990 + 438, (4440 + 0, 4440 + 32))}
panels = [
    ('k_deg', 'top', 118, 355, (-1.6, -1.4)), ('k_nuc_homo', 'top', 428, 667, (-2.5, -2.0)),
    ('k_imp_hetero', 'top', 740, 978, (-1.9, -1.8, -1.7)), ('k_phos', 'top', 1052, 1290, (4.1, 4.2, 4.3)),
    ('sd_pSTAT5A_rel', 'bot', 118, 355, (0.6, 0.8)), ('sd_pSTAT5B_rel', 'bot', 428, 667, (0.8, 1.0)),
    ('sd_rSTAT5A_rel', 'bot', 740, 978, (0.4, 0.6)),
]


def clusters(xs, gap):
    xs = np.sort(np.unique(xs))
    out, cur = [], [xs[0]]
    for x in xs[1:]:
        if x - cur[-1] > gap:
            out.append(cur)
            cur = []
        cur.append(x)
    out.append(cur)
    return out


for name, row, bx0, bx1, ticks in panels:
    y0, y1, (ly0, ly1) = rows[row]
    x0, x1 = OX + bx0, OX + bx1
    # tick labels: dark clusters in the label row within the panel's span (labels can overhang the box a little)
    lab = dark[ly0:ly1, x0 - 50:x1 + 50]
    cols = np.where(lab.any(axis=0))[0] + x0 - 50
    groups = [g for g in clusters(cols, 14) if len(g) > 2]
    centres = [(g[0] + g[-1]) / 2 for g in groups]
    if len(centres) != len(ticks):
        print(name, 'label groups', [(g[0], g[-1]) for g in groups], 'expected', ticks)
        continue
    a, b = np.polyfit(centres, ticks, 1)  # value = a * x + b
    val = lambda x: a * x + b
    # interior of the box
    iy0, iy1, ix0, ix1 = y0 + 10, y1 - 10, x0 + 10, x1 - 10
    rr, rc = np.where(red[iy0:iy1, ix0:ix1])
    ry = int(np.median(rr)) + iy0
    # crossing: left and right curve x on rows near the red line (skipping the line itself), fitted linearly
    ys, xl, xr = [], [], []
    for y in list(range(ry - 30, ry - 6)) + list(range(ry + 7, ry + 30)):
        c = np.where(dark[y, ix0:ix1])[0] + ix0
        if len(c) < 2:
            continue
        mid = (ix0 + ix1) / 2
        L, Rr = c[c < mid], c[c > mid]
        if len(L) and len(Rr):
            ys.append(y); xl.append(L.mean()); xr.append(Rr.mean())
    ys = np.array(ys)
    lo = np.polyval(np.polyfit(ys, xl, 1), ry)
    hi = np.polyval(np.polyfit(ys, xr, 1), ry)
    # optimum: centroid of the gray asterisk in the lower part of the box
    gy, gx = np.where(gray[iy1 - 80:iy1 + 10, ix0:ix1])
    xo = gx.mean() + ix0 if len(gx) else float('nan')
    print(f'{name:16s} opt {val(xo):8.4f}  95% [{val(lo):8.4f}, {val(hi):8.4f}]   '
          f'(px/unit {1 / a:.0f}, red y {ry}, ticks at {[round(c) for c in centres]})')
