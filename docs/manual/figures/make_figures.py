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


def save(name, size=SIZE):
    fig = plt.gcf()
    fig.set_size_inches(*size)
    fig.tight_layout()
    fig.savefig(os.path.join(HERE, name + '.pdf'))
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


LINE_X = np.arange(0.0, 11.0)          # chapter 2: x = 0, 1, ..., 10


def line_data():
    """Chapter 2: points scattered about the line y = 1 + 0.8 x, noise of standard deviation 0.6."""
    rng = np.random.default_rng(3)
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
    basics_line()
    basics_landscape_line()
    basics_landscape_model()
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
