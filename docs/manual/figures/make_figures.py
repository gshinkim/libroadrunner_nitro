"""Make the figures of the user manual from the examples in the text.

    python docs/manual/figures/make_figures.py [path/to/Boehm_JProteomeRes2014/problem.yaml]

Needs roadrunner_nitro and matplotlib. Each figure is written as a PDF beside this script and included in the
manual with \\includegraphics. The code of each figure is the example of the manual, plus the lines that save it.
The profile and bootstrap figures use the Boehm et al. (2014) problem of the PEtab Benchmark Collection
(https://github.com/Benchmarking-Initiative/Benchmark-Models-PEtab, problems/Boehm_JProteomeRes2014/v1); without
its path they are skipped.
"""
import os
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

import roadrunner_nitro as rn
from roadrunner_nitro import fit

HERE = os.path.dirname(os.path.abspath(__file__))
SIZE = (5.5, 3.4)

FIRST_MODEL = """
    J1: $X0 -> S1; k1*X0
    J2: S1 -> ;    k2*S1
    X0 = 10; S1 = 0; k1 = 1; k2 = 1
"""
FIRST_DATA = {'time': [0, 2, 4, 6, 8, 10, 15, 20, 25, 30],
              'S1':   [0.0, 7.0, 14.0, 17.2, 19.7, 21.5, 22.7, 24.4, 24.4, 26.6]}


def save(name, size=SIZE, crop=False):
    fig = plt.gcf()
    fig.set_size_inches(*size)
    fig.tight_layout()
    # crop: trim the empty margin matplotlib leaves around 3-D axes
    fig.savefig(os.path.join(HERE, name + '.pdf'), **({'bbox_inches': 'tight', 'pad_inches': 0.35} if crop else {}))
    plt.close('all')
    print('wrote', name + '.pdf')


def time_course():
    """Section 3.2: a time course of the linear pathway."""
    r = rn.RoadRunner(rn.antimony_to_sbml('''
        J1: $X0 -> S1; k1*X0
        J2: S1 -> S2;  k2*S1
        J3: S2 -> ;    k3*S2
        X0 = 10; k1 = 0.5; k2 = 0.2; k3 = 0.4
    '''))
    r.simulate(0, 30, 301, ['time', 'S1', 'S2'])
    r.plot(show=False)
    plt.xlabel('time')
    plt.legend()
    save('time_course')


def first_fit():
    """Section 4.1.1: the first fit."""
    result = fit.fit_model(FIRST_MODEL, FIRST_DATA, ['k1', 'k2'])
    result.plot()
    save('first_fit')


def residuals():
    """Section 4.1.x: residuals of the first fit, against time and as a normal quantile plot."""
    result = fit.fit_model(FIRST_MODEL, FIRST_DATA, ['k1', 'k2'])
    _, (a, b) = plt.subplots(1, 2)
    result.plot_residuals(ax=a)
    result.plot_residuals(kind='qq', standardized=True, ax=b)
    save('residuals', (9.0, 3.4))


def bands():
    """Section 4.1.x: the first fit with its 95% prediction band."""
    result = fit.fit_model(FIRST_MODEL, FIRST_DATA, ['k1', 'k2'])
    result.plot(bands='linear')
    save('bands')


def two_species():
    """Section 4.1.7: two measured species."""
    nan = float('nan')
    model = """
        J1: $X0 -> S1; k1*X0
        J2: S1 -> S2;  k2*S1
        J3: S2 -> ;    k3*S2
        X0 = 10; S1 = 0; S2 = 0; k1 = 1; k2 = 1; k3 = 1
    """
    data = {'time': [0, 3, 6, 9, 12, 15, 18, 21, 24, 27, 30],
            'S1':   [0.04, 9.85, 14.1, 15.58, 16.05, 16.59, 16.98, 16.92, 16.44, 16.28, 16.48],
            'S2':   [0.01, 3.91, 12.91, nan, 27.87, 33.38, 37.62, 40.99, 43.53, 44.93, 46.68]}
    result = fit.fit_model(model, data, ['k1', 'k2', 'k3'])
    result.plot()
    save('two_species')


def damped_cosine():
    """Section 4.2: fitting a function."""
    t = np.linspace(0, 10, 100)
    rng = np.random.default_rng(1)
    y = (1 - 0.5 + 0.5 * np.cos(4.0 * t)) * np.exp(-0.3 * t) + rng.normal(0, 0.02, t.size)
    model = """
        y := (1 - a + a*cos(k*time)) * exp(-b*time)
        a = 0.2; k = 3.0; b = 0.1
    """
    result = fit.fit_model(model, {'time': t, 'y': y}, {'a': (0, 1, 0.2), 'k': (0, 20, 3.0), 'b': (0, 5, 0.1)})
    result.plot()
    save('damped_cosine')


def against_x():
    """Section 4.3: a rate curve and a dose-response, side by side."""
    _, (ax1, ax2) = plt.subplots(1, 2)
    S = [0.1, 0.2, 0.5, 1, 2, 5, 10, 20]
    v = [0.344, 0.596, 1.01, 1.294, 1.627, 1.832, 1.889, 1.969]
    r1 = fit.fit_model('v := Vmax*S/(Km + S); Vmax = 1; Km = 1; S = 1', {'S': S, 'v': v}, ['Vmax', 'Km'], x='S')
    r1.plot(ax=ax1)
    ax1.set_title('a formula: Michaelis-Menten rate')
    model = """
        J1: -> P; Vm*L/(K + L)
        J2: P -> ; kd*P
        Vm = 1; K = 1; kd = 0.5; L = 0; P = 0
    """
    L = [0.03, 0.1, 0.3, 1, 3, 10, 30, 100]
    P = [0.15, 0.41, 1.05, 2.72, 4.73, 6.65, 7.45, 7.9]
    r2 = fit.fit_model(model, {'L': L, 'P': P}, ['Vm', 'K'], x='L')
    r2.plot(ax=ax2)
    ax2.set_title('a steady state: dose-response')
    save('against_x', (7.5, 3.2))


def compare_models():
    """Section 4.8: first-order against Michaelis-Menten degradation on the first fit's data."""
    mm = """
        J1: $X0 -> S1; k1*X0
        J2: S1 -> ;    Vm*S1/(Km + S1)
        X0 = 10; S1 = 0; k1 = 1; Vm = 5; Km = 10
    """
    linear = fit.fit_model(FIRST_MODEL, FIRST_DATA, ['k1', 'k2'])
    saturating = fit.fit_model(mm, FIRST_DATA, ['k1', 'Vm', 'Km'])
    plt.plot(FIRST_DATA['time'], FIRST_DATA['S1'], 'o', color='k', label='S1 data')
    for res, name, style in [(linear, 'first order', '-'), (saturating, 'Michaelis-Menten', '--')]:
        sim = np.asarray(res.simulate())
        plt.plot(sim[:, 0], sim[:, 1], style, label=f'{name} (AICc {res.aicc:.1f})')
    plt.xlabel('time')
    plt.legend()
    save('compare_models')


def basics_normal():
    """Chapter 2: the normal density, with one standard deviation and the 68% and 95% regions marked."""
    x = np.linspace(-4, 4, 801)
    p = np.exp(-x ** 2 / 2) / np.sqrt(2 * np.pi)
    ax = plt.gca()
    ax.plot(x, p, color='C0', lw=2)
    w = np.abs(x) <= 1.96
    ax.fill_between(x[w], p[w], color='C0', alpha=0.15, label='within 1.96 standard deviations: 95%')
    w = np.abs(x) <= 1
    ax.fill_between(x[w], p[w], color='C0', alpha=0.35, label='within 1 standard deviation: 68%')
    ax.axvline(0, color='k', lw=0.8, ls=':')
    top = 1 / np.sqrt(2 * np.pi)
    h = np.exp(-0.5) / np.sqrt(2 * np.pi)      # the density one standard deviation from the mean
    ax.annotate('', xy=(-1, h), xytext=(0, h), arrowprops=dict(arrowstyle='<->', lw=1.2))
    ax.annotate('', xy=(1, h), xytext=(0, h), arrowprops=dict(arrowstyle='<->', lw=1.2))
    ax.text(-0.5, h + 0.012, r'$\sigma$', ha='center', fontsize=12)
    ax.text(0.5, h + 0.012, r'$\sigma$', ha='center', fontsize=12)
    ax.text(0.08, top + 0.01, r'mean $\mu$', fontsize=10)
    ax.set_xticks([-3, -2, -1, 0, 1, 2, 3])
    ax.set_xticklabels([r'$\mu-3\sigma$', r'$\mu-2\sigma$', r'$\mu-\sigma$', r'$\mu$', r'$\mu+\sigma$',
                        r'$\mu+2\sigma$', r'$\mu+3\sigma$'])
    ax.set_ylim(0, top * 1.18)
    ax.set_xlim(-4, 4)
    ax.set_ylabel('probability density')
    ax.legend(loc='upper left', fontsize=8, frameon=False)
    save('basics_normal', (6.0, 3.2))


LINE_X = np.arange(0.0, 11.0)          # chapter 2: x = 0, 1, ..., 10


def line_data():
    """Chapter 2: points scattered about the line y = 1 + 0.8 x, noise of standard deviation 0.6."""
    rng = np.random.default_rng(2)      # a typical draw: its scatter (s = 0.69) is close to the true 0.6
    return LINE_X, 1.0 + 0.8 * LINE_X + rng.normal(0, 0.6, LINE_X.size)


def basics_line():
    """Section 2.1: a straight line fitted by least squares, with the residuals drawn."""
    x, y = line_data()
    b, a = np.polyfit(x, y, 1)                     # slope, intercept
    fitted = a + b * x
    ssr = float(np.sum((y - fitted) ** 2))
    print(f'  line: a = {a:.4f}, b = {b:.4f}, S = {ssr:.4f}; data y = {np.round(y, 2).tolist()}')
    xs = np.linspace(-0.3, 10.3, 2)
    plt.plot(xs, a + b * xs, color='C0', label=f'fitted line, y = {a:.2f} + {b:.2f} x')
    plt.vlines(x, fitted, y, color='C3', lw=1.2, label='residuals')
    plt.plot(x, y, 'o', color='k', label='data')
    plt.xlabel('x')
    plt.ylabel('y')
    plt.legend()
    save('basics_line')


def basics_landscape_1d():
    """Section 2.3: the straight line's one-dimensional landscape. Left, the data with lines of three slopes
    (intercept fixed at its best value); right, the sum of squares against the slope, a parabola, with the three
    slopes marked."""
    x, y = line_data()
    b0, a0 = np.polyfit(x, y, 1)
    _, (ax1, ax2) = plt.subplots(1, 2)
    slopes = [(b0 - 0.15, 'C1', 'shallower'), (b0, 'C0', 'best'), (b0 + 0.15, 'C2', 'steeper')]
    ax1.plot(x, y, 'o', color='k', ms=4)
    xs = np.array([-0.3, 10.3])
    for b, c, name in slopes:
        ax1.plot(xs, a0 + b * xs, color=c, lw=1.6, label=f'slope {b:.2f} ({name})')
    ax1.set_xlabel('x')
    ax1.set_ylabel('y')
    ax1.legend(fontsize=7, loc='upper left')
    ax1.set_title('lines with intercept fixed', fontsize=9)
    bs = np.linspace(b0 - 0.25, b0 + 0.25, 201)
    S = ((y[None, :] - a0 - bs[:, None] * x[None, :]) ** 2).sum(1)
    ax2.plot(bs, S, color='k', lw=1.4)
    for b, c, _ in slopes:
        ax2.plot([b], [float(((y - a0 - b * x) ** 2).sum())], 'o', color=c, ms=7)
    ax2.set_xlabel('slope b')
    ax2.set_ylabel('sum of squares S')
    ax2.set_title('sum of squares against slope: a parabola', fontsize=9)
    print(f'  1d: line S at slopes {[round(float(((y - a0 - b * x) ** 2).sum()), 2) for b, _, _ in slopes]}')
    save('basics_landscape_1d', (7.0, 3.2))


def basics_model_slice():
    """Section 2.3: a one-dimensional slice through the kinetic model's landscape (k1 fixed at its best value),
    which is lopsided."""
    result = fit.fit_model(FIRST_MODEL, FIRST_DATA, ['k1', 'k2'])
    p, best = result.problem, np.asarray(result.result.best)
    fmin = float(result.result.best_value)
    k2s = np.linspace(0.10, 0.45, 141)
    F = np.array([p.objective([best[0], np.log10(k)]) for k in k2s]) - fmin
    plt.plot(k2s, F, color='k', lw=1.4)
    plt.plot([10 ** best[1]], [0], 'x', color='C3', ms=9, mew=2, label='best fit')
    plt.xlabel('k2  (k1 held at its best value)')
    plt.ylabel('objective above its minimum')
    plt.legend(loc='upper center')
    print(f'  model slice: rise at k2 = 0.10: {F[0]:.1f}, at k2 = 0.45: {F[-1]:.1f}')
    save('basics_model_slice', (5.0, 3.6))


def basics_landscape_line_3d():
    """Section 2.3: the straight line's sum of squares as a 3-D surface over intercept and slope: the bowl, with
    its lowest point marked."""
    x, y = line_data()
    b0, a0 = np.polyfit(x, y, 1)
    A, B = np.meshgrid(np.linspace(a0 - 1.5, a0 + 1.5, 61), np.linspace(b0 - 0.25, b0 + 0.25, 61))
    S = ((y[None, None, :] - A[..., None] - B[..., None] * x[None, None, :]) ** 2).sum(-1)
    smin = float(S.min())
    ax = plt.figure().add_subplot(projection='3d')
    ax.plot_surface(A, B, S, cmap='viridis', alpha=0.8, linewidth=0, antialiased=True, rstride=2, cstride=2)
    ax.scatter([a0], [b0], [smin], color='C3', s=40, depthshade=False)
    ax.set_zlim(0, float(S.max()))
    ax.set_xlabel('intercept a', labelpad=2)
    ax.set_ylabel('slope b', labelpad=2)
    ax.set_zlabel('S', labelpad=2)           # a long label is clipped by the crop; the caption names it
    ax.view_init(elev=28, azim=-60)
    ax.tick_params(labelsize=7)
    save('basics_landscape_line_3d', (5.0, 4.0), crop=True)


def basics_landscape_line():
    """Section 2.3: the sum of squares of the line as a function of intercept and slope."""
    x, y = line_data()
    b0, a0 = np.polyfit(x, y, 1)
    A, B = np.meshgrid(np.linspace(a0 - 1.5, a0 + 1.5, 241), np.linspace(b0 - 0.25, b0 + 0.25, 241))
    S = ((y[None, None, :] - A[..., None] - B[..., None] * x[None, None, :]) ** 2).sum(-1)
    smin = float(S.min())
    cs = plt.contour(A, B, S - smin, levels=[0.5, 1, 2, 4, 8, 16], colors='C0', linewidths=1)
    plt.clabel(cs, fontsize=7, fmt='%g')
    plt.plot([a0], [b0], 'x', color='C3', ms=9, mew=2, label='best fit')
    plt.xlabel('intercept a')
    plt.ylabel('slope b')
    plt.legend(loc='upper right')
    save('basics_landscape_line', (5.0, 3.6))


def basics_landscape_model():
    """Section 2.3: the objective of the first fit's model as a function of k1 and k2."""
    result = fit.fit_model(FIRST_MODEL, FIRST_DATA, ['k1', 'k2'])
    p = result.problem
    best = np.asarray(result.result.best)            # log10 k1, log10 k2
    l1 = np.linspace(best[0] - 0.45, best[0] + 0.45, 121)
    l2 = np.linspace(best[1] - 0.45, best[1] + 0.45, 121)
    F = np.empty((l2.size, l1.size))
    for i, v2 in enumerate(l2):
        for j, v1 in enumerate(l1):
            try:
                F[i, j] = p.objective([v1, v2])
            except Exception:
                F[i, j] = np.nan
    fmin = float(result.result.best_value)
    print(f'  model: best k1 = {10**best[0]:.4f}, k2 = {10**best[1]:.4f}, objective {fmin:.4f}')
    K1, K2 = np.meshgrid(10 ** l1, 10 ** l2)
    cs = plt.contour(K1, K2, F - fmin, levels=[2, 8, 32, 128], colors='C0', linewidths=1)
    plt.clabel(cs, fontsize=7, fmt='%g')
    plt.plot([10 ** best[0]], [10 ** best[1]], 'x', color='C3', ms=9, mew=2, label='best fit')
    plt.xlabel('k1')
    plt.ylabel('k2')
    plt.legend(loc='upper left')
    save('basics_landscape_model', (5.0, 3.6))


SINE_T = np.linspace(0, 10, 51)       # section 2.4: y = sin(k t) sampled at 51 times, true k = 2


def sine_data():
    rng = np.random.default_rng(5)
    return SINE_T, np.sin(2.0 * SINE_T) + rng.normal(0, 0.2, SINE_T.size)


def descend(f, k, step=0.002, lo=0.2, hi=4.0):
    """Walk downhill from k in small steps until no step lowers f: the path a simple local search takes."""
    path = [k]
    while True:
        here = f(k)
        nxt = min([k - step, k + step], key=f)
        if not lo <= nxt <= hi or f(nxt) >= here:
            return np.array(path)
        k = nxt
        path.append(k)


def basics_local_minima():
    """Section 2.4: a landscape with several valleys. The sum of squares of y = sin(k t) against k, and the path a
    local search takes downhill from four starting points."""
    t, y = sine_data()

    def S(k):
        return float(((y - np.sin(k * t)) ** 2).sum())
    ks = np.linspace(0.2, 4.0, 1201)
    plt.plot(ks, [S(k) for k in ks], color='k', lw=1.0)
    ends = []
    for k0, c in [(1.05, 'C1'), (1.75, 'C2'), (2.55, 'C4'), (3.6, 'C5')]:
        path = descend(S, k0)
        Sp = [S(k) for k in path]
        plt.plot(path, Sp, color=c, lw=3, alpha=0.8, solid_capstyle='round')
        plt.plot([k0], [Sp[0]], 'o', color=c, ms=7, mfc='white', mew=1.8)
        plt.plot([path[-1]], [Sp[-1]], 'o', color=c, ms=7)
        ends.append((k0, round(float(path[-1]), 3), round(Sp[-1], 1)))
    plt.xlabel('k')
    plt.ylabel('sum of squares S')
    plt.plot([], [], 'o', color='0.4', mfc='white', mew=1.5, label='start')
    plt.plot([], [], 'o', color='0.4', label='where the search stops')
    plt.legend(loc='upper right', fontsize=8)
    print(f'  local minima (start, end, S): {ends}')
    save('basics_local_minima', (6.0, 3.4))


def basics_repeats():
    """Section 2.5: the straight-line experiment repeated 2000 times with fresh noise; the fitted slopes scatter
    about the true slope with the standard deviation the formula predicts."""
    x = LINE_X
    sxx = float(((x - x.mean()) ** 2).sum())
    rng = np.random.default_rng(12)
    slopes = np.array([np.polyfit(x, 1.0 + 0.8 * x + rng.normal(0, 0.6, x.size), 1)[0] for _ in range(2000)])
    se = 0.6 / np.sqrt(sxx)
    plt.hist(slopes, bins=40, density=True, color='C0', alpha=0.6, label='fitted slopes, 2000 repeats')
    bs = np.linspace(slopes.min(), slopes.max(), 300)
    plt.plot(bs, np.exp(-(bs - 0.8) ** 2 / (2 * se ** 2)) / np.sqrt(2 * np.pi * se ** 2), color='k', lw=1.5,
             label=f'normal, standard deviation {se:.3f}')
    plt.axvline(0.8, color='C3', lw=1.2, ls='--', label='true slope 0.8')
    plt.xlabel('fitted slope b')
    plt.ylabel('probability density')
    plt.legend(fontsize=8, loc='upper left')
    xd, yd = line_data()
    b, a = np.polyfit(xd, yd, 1)
    s = float(np.sqrt(((yd - a - b * xd) ** 2).sum() / (xd.size - 2)))
    inside = np.mean(np.abs(slopes - 0.8) <= 1.96 * se)
    print(f'  repeats: mean {slopes.mean():.4f}, sd {slopes.std(ddof=1):.4f}, formula {se:.4f}, '
          f'within 1.96 se of 0.8: {inside:.3f}; our data: b = {b:.4f}, s = {s:.4f}, se = {s / np.sqrt(sxx):.4f}, '
          f'interval {b - 1.96 * s / np.sqrt(sxx):.3f} to {b + 1.96 * s / np.sqrt(sxx):.3f}; sxx = {sxx}')
    save('basics_repeats', (6.0, 3.4))


def basics_overfit():
    """Section 2.6: the straight line against a polynomial of degree 7 on the same eleven points."""
    x, y = line_data()
    n = x.size
    xs = np.linspace(0, 10, 400)
    out = []
    for d, c, name in [(1, 'C0', 'straight line'), (7, 'C3', 'polynomial of degree 7')]:
        coef = np.polyfit(x, y, d)
        S = float(((y - np.polyval(coef, x)) ** 2).sum())
        k = d + 2                                   # the coefficients and the estimated error
        m2lnL = n * np.log(S / n) + n * (1 + np.log(2 * np.pi))    # -2 ln L at the maximum-likelihood error
        aic = m2lnL + 2 * k
        aicc = aic + 2 * k * (k + 1) / (n - k - 1)
        bic = m2lnL + k * np.log(n)
        out.append((d, round(S, 2), round(aic, 1), round(aicc, 1), round(bic, 1)))
        plt.plot(xs, np.polyval(coef, xs), color=c, lw=1.6, label=f'{name}: S = {S:.2f}')
    plt.plot(xs, 1 + 0.8 * xs, color='0.5', lw=1, ls='--', label='true line')
    plt.plot(x, y, 'o', color='k', ms=5, label='data')
    plt.xlabel('x')
    plt.ylabel('y')
    plt.legend(fontsize=8, loc='upper left')
    print(f'  overfit (degree, S, AIC, AICc, BIC): {out}')
    save('basics_overfit', (6.0, 3.4))


def boehm(path):
    """Sections 4.7.1 and 4.7.2: profiles and bootstrap of the Boehm problem."""
    p = fit.Problem.from_petab(path)
    r = p.fit(n_starts=20)
    pr = p.profile(r.best)
    pr.plot()
    save('profiles', (7.5, 6.5))
    b = p.bootstrap(r.best)
    b.plot()
    save('bootstrap', (7.5, 6.5))


if __name__ == '__main__':
    basics_normal()
    basics_line()
    basics_landscape_1d()
    basics_model_slice()
    basics_landscape_line_3d()
    basics_landscape_line()
    basics_landscape_model()
    basics_local_minima()
    basics_repeats()
    basics_overfit()
    time_course()
    first_fit()
    residuals()
    bands()
    two_species()
    damped_cosine()
    against_x()
    compare_models()
    if len(sys.argv) > 1:
        boehm(sys.argv[1])
    else:
        print('profiles.pdf, bootstrap.pdf skipped: give the path of the Boehm problem.yaml')
