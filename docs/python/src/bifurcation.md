# Bifurcation recipes

Short, complete examples of `roadrunner_nitro.bifurcation`, which shows how a model's steady states, and their
stability, change as one parameter varies. Each recipe runs as it stands; they are tested automatically
(`tests/test_recipes.py`), so the code here works with the current release. Plots need matplotlib.

- [1. A first diagram: a bistable switch](#1-a-first-diagram-a-bistable-switch)
- [2. Reading the results](#2-reading-the-results)
- [3. Hysteresis: two steady states at once](#3-hysteresis-two-steady-states-at-once)
- [4. A Hopf point: where oscillations begin](#4-a-hopf-point-where-oscillations-begin)
- [5. Which parameters can be varied](#5-which-parameters-can-be-varied)
- [6. Branch points and switching](#6-branch-points-and-switching)
- [7. Choosing the starting steady state](#7-choosing-the-starting-steady-state)
- [8. A finer curve, a wider range](#8-a-finer-curve-a-wider-range)
- [9. Saving a diagram](#9-saving-a-diagram)

How it works: the analysis starts from the steady state at the model's current values and follows the curve of
steady states in both directions by pseudo-arclength continuation, so it goes round folds where the curve turns
back. At every point it computes the eigenvalues of the Jacobian, and it locates **folds** (limit points, where two
steady states meet and vanish), **branch points** (where two curves of steady states cross) and **Hopf points**
(where a pair of complex eigenvalues crosses the imaginary axis and oscillations begin). The numerical methods are
those of [bifurcata](https://github.com/sys-bio/bifurcata-rs), run on the model's exact Jacobian.

## 1. A first diagram: a bistable switch

A protein `x` activates its own synthesis (a Hill function with n = 4) and is degraded at rate `k2`. Over a range of
`k2` the switch has two stable steady states, low and high.

```python
from roadrunner_nitro import bifurcation

switch = """
J0: -> x; k0 + k1*x^4/(K^4 + x^4)
J1: x -> ; k2*x
k0 = 0.1; k1 = 2; K = 1; k2 = 1; x = 0.1
"""

d = bifurcation.diagram(switch, 'k2', (0.2, 3))
print(d)
d.plot('x')
```

The printout lists the two folds where the curve turns back:

```
Bifurcation diagram in k2 over [0.2, 3]: 2 branches, 2 bifurcations
      kind                        k2           x  classification
  LP  fold                0.36951369    0.362934
  LP  fold                 1.2165882     1.28712
```

In the plot, stable steady states are solid and unstable ones dashed. Between the two folds there are three steady
states: the low and high ones, both stable, and an unstable one between them. The model can be Antimony text (as
here), SBML text, a file name, or a `RoadRunner` instance; the parameter's current value (here `k2 = 1`) must lie in
the range, as the analysis starts there. The model itself is not changed.

## 2. Reading the results

`d.bifurcations` lists the points found; `d['Fold']` (or `d['LP']`) those of one kind. `d.branches` holds the
curves: one for each direction from the start.

```python
for b in d['Fold']:
    print(b.label, b.value, b.state['x'])     # LP, the value of k2, x there

branch = d.branches[0]
print(len(branch), branch.termination)       # the number of points; why it ended
k2, x = branch['k2'], branch['x']            # arrays along the branch
print(branch.stable[:5])                     # stability of each point
print(branch.unstable[:5])                   # unstable directions (0: stable)
```

A branch ends where it leaves the range (`'parameterBound'`; its last point is the first one past the bound), or
for other reasons given by `termination`. `d.ok` is False when the continuation failed, with the reason in
`d.message`.

## 3. Hysteresis: two steady states at once

Between the folds the switch is bistable: where it settles depends on where it starts. The fold values bound the
bistable range, and a simulation from a low and from a high start confirms the two stable states.

```python
import roadrunner_nitro as rn

lo, hi = sorted(b.value for b in d['Fold'])
print(f'bistable for {lo:.4f} < k2 < {hi:.4f}')

r = rn.RoadRunner(rn.antimony_to_sbml(switch))
r.k2 = 0.8                                    # inside the bistable range
for x0 in (0.1, 5):
    r.resetAll()
    r.x = x0
    r.simulate(0, 100, 2)
    print(f'from x = {x0}: settles at x = {r.x:.4f}')
```

## 4. A Hopf point: where oscillations begin

The Brusselator's steady state (X = A, Y = B/A) loses stability at B = 1 + A^2: a pair of complex eigenvalues
crosses into the right half plane, and a limit cycle is born.

```python
brusselator = """
J0: -> X; A
J1: X -> Y; B*X
J2: 2X + Y -> 3X; X^2*Y
J3: X -> ; X
A = 1; B = 1.2; X = 1; Y = 1.2
"""

d = bifurcation.diagram(brusselator, 'B', (1, 4))
print(d)
h = d['Hopf'][0]
print(h.value, h.classification)             # 2.0, supercritical
print(h.l1, h.omega, h.period)               # -0.5, 1.0, 6.283...
d.plot(['X', 'Y'])
```

A **supercritical** Hopf point (first Lyapunov coefficient `l1 < 0`) gives birth to a stable limit cycle whose
amplitude grows from zero as the parameter passes it; a **subcritical** one (`l1 > 0`) to an unstable cycle, and
the system jumps to a distant state, with hysteresis. Near the Hopf point the oscillation's period is about
`h.period` (2 pi / omega). A simulation past the Hopf point shows the oscillation:

```python
import numpy as np

r = rn.RoadRunner(rn.antimony_to_sbml(brusselator))
r.B = 2.5
res = r.simulate(0, 200, 2001, ['time', 'X'])
late = res[res[:, 0] > 150, 1]
print(f'X oscillates between {late.min():.3f} and {late.max():.3f}')
```

## 5. Which parameters can be varied

Global parameters (not those set by rules), boundary species (by their concentration) and conserved moiety totals
can be the parameter. `bifurcation.parameters` lists them.

```python
signal = """
J0: $S -> x; S*(k0 + k1*x^4/(K^4 + x^4))
J1: x -> ; k2*x
S = 1; k0 = 0.1; k1 = 2; K = 1; k2 = 1; x = 0.1
"""
print(bifurcation.parameters(signal))        # ['k0', 'k1', 'K', 'k2', 'S']
d = bifurcation.diagram(signal, 'S', (0.1, 3))   # the input signal S, a boundary species
print(d)
```

In a model with conservation laws the totals appear as `_CSUM0`, `_CSUM1`, ... (amounts, defined as libroadrunner
defines them; `r.getConservationMatrix()` shows which species each one sums):

```python
cycle = """
J0: S1 -> S2; k1*S1
J1: S2 -> S1; k2*S2
k1 = 1; k2 = 3; S1 = 3; S2 = 1
"""
print(bifurcation.parameters(cycle))         # ['k1', 'k2', '_CSUM0']
d = bifurcation.diagram(cycle, '_CSUM0', (1, 10))   # S1 + S2 from 1 to 10
b = d.branches[0]
print(b['S1'][:3], b['S2'][:3])
```

## 6. Branch points and switching

Where two curves of steady states cross, the analysis reports a **branch point** and, with `switch=True`, follows
the other curve through it too. In logistic growth, dx/dt = r x - x^2, the steady state x = 0 is stable for r < 0
and the other, x = r, for r > 0; they exchange stability at r = 0.

```python
logistic = """
J0: -> x; r*x - x^2
r = -0.5; x = 0
"""
d = bifurcation.diagram(logistic, 'r', (-1, 1), switch=True)
print(d)
for b in d.branches:
    print(b.id, b.parent, b.origin, round(b.values.min(), 3), round(b.values.max(), 3))
d.plot('x')
```

Branches 0 and 1 follow x = 0 up and down from the start, and branch 0 finds the branch point at r = 0. Branches 2
and 3, found by switching there, follow x = r both ways; for them `parent` is the branch they were switched from and
`origin` the index of the branch point in `d.bifurcations`. Branch 3 passes through the crossing again on its way
down, so the branch point is listed twice, once from each curve. `d.switch_failures` lists any branch points where
switching failed.

## 7. Choosing the starting steady state

The analysis starts from the steady state the steady-state solver finds from the model's current values. In a model
with several steady states this may not be the one wanted. In this predator-prey model (MatCont's Lab 2) the solver
finds the prey-only state (x = 1, y = 0), a saddle; a simulation first takes the model to its stable coexistence
state, and the analysis starts from there.

```python
lab2 = """
J0: -> x; r*x*(1 - x) - x*y/(x + a)
J1: -> y; -c*y + x*y/(x + a) - d*y^2/(y^2 + b^2)
r = 2; a = 0.6; b = 0.25; c = 0.25; d = 0.1; x = 1.2; y = 1
"""
r = rn.RoadRunner(rn.antimony_to_sbml(lab2))
print(bifurcation.diagram(r, 'd', (-1, 1)))  # from the prey-only saddle

r.simulate(0, 500, 2)                        # to the coexistence state
print(r.x, r.y)
d = bifurcation.diagram(r, 'd', (-1, 1))     # starts from the current state
print(d)
```

Setting the species near the steady state wanted (`r.x = 0.3; r.y = 1.3`) works the same way.

## 8. A finer curve, a wider range

The curve is followed in steps of arclength, measured in the parameter and the states together. The defaults scale
with the range (the largest step is a hundredth of it, at least 0.1); a smaller `max_step` gives more points, and a
long or winding curve may need a larger `max_points` (default 1000 per branch).

```python
d = bifurcation.diagram(switch, 'k2', (0.2, 3), max_step=0.02)
print([len(b) for b in d.branches])
d = bifurcation.diagram(switch, 'k2', (0.2, 3), max_points=20)
print(d.branches[0].termination, d.message)  # maxPoints: the curve is cut off
```

The steps are not scaled to the model's units. Where the states are large (molecule or cell counts), the default
steps reach the point limit near the start, and the message says so: pass steps of about a thousandth and a hundredth
of the states' size (`step=10, max_step=100` for states near 1000).

`direction='up'` or `'down'` follows the curve one way only; `normal_forms=False` skips the classification.

## 9. Saving a diagram

`to_json` writes the whole run (every point with its eigenvalues, the bifurcations and the settings) in bifurcata's
`bifurcata/1` format, which websim and the Delphi Bifurcata also read and write.

```python
d = bifurcation.diagram(switch, 'k2', (0.2, 3))
d.to_json('switch.json')
run = d.to_dict()                            # the same as Python objects
print(run['schema'], len(run['branches']))
```
