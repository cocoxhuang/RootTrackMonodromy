"""Render docs/root_tracking.gif from an actual run of monodromy.py on f = t x^5 - x + 1.

    pip install matplotlib && python docs/make_animation.py

Left: z moves along the lassos in the t-plane; the blue disc is the certified step |t - t0| <= h.
Middle and right: the fibre f(x, z) = 0. For every t in the blue disc, each coloured disc holds
exactly one root (Rouche), so each root is matched with its continuation.
"""
import cmath
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.patches import Circle, Rectangle

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import monodromy as M

# Record every certified step (t0, h, roots in label order, disc radii) while monodromy() runs.
log, step = [], M.Cover.certified_step
def recording_step(self, t, rts, hmax):
    h, discs = step(self, t, rts, hmax)
    log.append((t, h, [complex(z) for z in rts], [float(R) for _, R in discs]))
    return h, discs
M.Cover.certified_step = recording_step

f = M.poly_from_terms({(5, 1): 1, (1, 0): -1, (0, 0): 1})       # t x^5 - x + 1
base, punctures, names = 0.04 + 0.03j, [0, 256 / 3125], ['0', '256/3125']
perms = M.monodromy(f, base, punctures)
starts = [k for k, entry in enumerate(log) if entry[0] == base] + [len(log)]   # first step of each loop
start_roots = log[0][2]
n = len(start_roots)

# Label the roots: the four outer ones 1..4 counterclockwise, then the inner one.
order = sorted(range(n), key=lambda i: (abs(start_roots[i]) < 1.5, cmath.phase(start_roots[i])))
label = {i: order.index(i) + 1 for i in range(n)}
colors = {i: plt.cm.tab10.colors[label[i]] for i in range(n)}

def cycles(sigma):
    seen, out = set(), []
    for i in order:
        cyc = []
        while i not in seen:
            seen.add(i)
            cyc.append(str(label[i]))
            i = sigma[i]
        if len(cyc) > 1:
            out.append('(' + r'\,'.join(cyc) + ')')
    return ''.join(out)

# Frames: 2 interpolated frames per certified step, then a pause after each loop and at the end.
frames = []
for L, (a, b) in enumerate(zip(starts, starts[1:])):
    steps = log[a:b] + [(base, None, [start_roots[k] for k in perms[L]], None)]
    for k in range(len(steps) - 1):
        (t0, h, x0, R), (t1, _, x1, _) = steps[k], steps[k + 1]
        for s in (0, 0.5):
            frames.append(dict(loop=L, k=k, nsteps=len(steps) - 1, t=t0 + s * (t1 - t0), step=(t0, h, x0, R),
                               x=[u + s * (v - u) for u, v in zip(x0, x1)]))
    frames += [dict(loop=L, k=len(steps) - 1, t=base, x=steps[-1][2], step=None)] * 30
frames += [dict(loop=None, t=base, x=start_roots, step=None)] * 45

fig = plt.figure(figsize=(13, 5), dpi=80)
gs = fig.add_gridspec(1, 3, width_ratios=[1.65, 1, 1], left=0.035, right=0.99, bottom=0.07, top=0.76, wspace=0.15)
axt, axx, axz = (fig.add_subplot(g) for g in gs)
title = fig.text(0.5, 0.95, '', ha='center', va='center', fontsize=14)
subtitle = fig.text(0.5, 0.865, '', ha='center', va='center', fontsize=11, color='0.3')
ZOOM = (0.85, 1.95, -0.6, 0.5)


def draw_t_plane(ax, fr):
    ax.set_title('t-plane: z moves along a loop based at b', fontsize=10)
    ax.set_xlim(-0.03, 0.11)
    ax.set_ylim(-0.035, 0.05)
    for L, (a, b) in enumerate(zip(starts, starts[1:])):
        path = [e[0] for e in log[a:b]] + [base]
        ax.plot([p.real for p in path], [p.imag for p in path], color='0.8', lw=1,
                ls=':' if fr['loop'] is not None and L > fr['loop'] else '-')
        if L == fr['loop']:
            seen = path[:fr['k'] + 1] + [fr['t']]
            ax.plot([p.real for p in seen], [p.imag for p in seen], color='tab:blue', lw=1.5)
    for p, name in zip(punctures, names):
        ax.plot(p, 0, 'x', color='tab:red', ms=9, mew=2)
        ax.annotate(name, (p, 0), (p - 0.003 * len(name), -0.008), color='tab:red', fontsize=10)
    ax.plot(base.real, base.imag, 'ko', ms=5)
    ax.annotate('b', (base.real, base.imag), (base.real + 0.002, base.imag + 0.003), fontsize=11)
    if fr['step']:
        t0, h = fr['step'][:2]
        ax.add_patch(Circle((t0.real, t0.imag), h, color='tab:blue', alpha=0.2))
    ax.plot(fr['t'].real, fr['t'].imag, 'o', color='tab:blue', ms=6)
    ax.annotate('z', (fr['t'].real, fr['t'].imag), (fr['t'].real + 0.002, fr['t'].imag - 0.007),
                color='tab:blue', fontsize=11)


def draw_fibre(ax, fr, lims, offset):
    ax.set_xlim(*lims[:2])
    ax.set_ylim(*lims[2:])
    for z in start_roots:
        ax.plot(z.real, z.imag, 'o', mfc='none', mec='0.15', mew=1.6, ms=12, zorder=4)
    if fr['loop'] is not None:
        a = starts[fr['loop']]
        for i in range(n):
            trail = [e[2][i] for e in log[a:a + fr['k'] + 1]] + [fr['x'][i]]
            ax.plot([z.real for z in trail], [z.imag for z in trail], color=colors[i], lw=1.2)
    if fr['step']:
        for i, (c, R) in enumerate(zip(*fr['step'][2:])):
            ax.add_patch(Circle((c.real, c.imag), R, color=colors[i], alpha=0.15))
    for i, z in enumerate(fr['x']):
        ax.plot(z.real, z.imag, 'o', color=colors[i], ms=7)
        ax.annotate(str(label[i]), (z.real, z.imag), (z.real + offset, z.imag + offset), fontsize=10,
                    color=colors[i], weight='bold', annotation_clip=True)


def draw(i):
    fr = frames[i]
    for ax in (axt, axx, axz):
        ax.clear()
        ax.set_aspect('equal')
        ax.tick_params(labelsize=8)
    draw_t_plane(axt, fr)
    axx.set_title('x-plane: the fibre f(x, z) = 0 above z', fontsize=10)
    draw_fibre(axx, fr, (-3.2, 3.2, -3.2, 3.2), 0.12)
    axx.add_patch(Rectangle(ZOOM[::2], ZOOM[1] - ZOOM[0], ZOOM[3] - ZOOM[2], fill=False, ls='--', color='0.5'))
    axz.set_title('zoom of the dashed box', fontsize=10)
    draw_fibre(axz, fr, ZOOM, 0.03)
    if fr['loop'] is None:
        title.set_text(r'Monodromy group $= \langle %s \rangle = S_5$  (order 120)' % r',\ '.join(map(cycles, perms)))
        subtitle.set_text('one permutation per puncture, all from loops based at b')
    elif fr['step'] is None:
        title.set_text(r'Back at b, root $i$ sits where root $\sigma(i)$ started:   $\sigma = %s$'
                       % cycles(perms[fr['loop']]))
        subtitle.set_text('local monodromy at t = %s' % names[fr['loop']])
    else:
        title.set_text('Loop %d around t = %s,  certified step %d of %d'
                       % (fr['loop'] + 1, names[fr['loop']], fr['k'] + 1, fr['nsteps']))
        subtitle.set_text("For every t in the blue disc, each coloured disc holds exactly one root (Rouché's theorem),\n"
                          'so we know which new root each old root has moved to.')


out = Path(__file__).with_name('root_tracking.gif')
FuncAnimation(fig, draw, frames=len(frames)).save(out, writer=PillowWriter(fps=15))
print('wrote', out, len(frames), 'frames')
