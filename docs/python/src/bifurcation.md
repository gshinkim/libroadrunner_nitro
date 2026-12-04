# Bifurcation recipes

Short, complete examples of `roadrunner_nitro.bifurcation`, which shows how a model's steady states and periodic
orbits, and their stability, change with its parameters. Each recipe runs as it stands, in order (later recipes use
models defined in earlier ones); they are tested automatically (`tests/test_recipes.py`), so the code here works with
the current release. Plots need matplotlib.

- [1. A first diagram: a bistable switch](#1-a-first-diagram-a-bistable-switch)
- [2. Reading the results](#2-reading-the-results)
- [3. Hysteresis: two steady states at once](#3-hysteresis-two-steady-states-at-once)
- [4. A Hopf point: where oscillations begin](#4-a-hopf-point-where-oscillations-begin)
- [5. Which parameters can be varied](#5-which-parameters-can-be-varied)
- [6. Branch points and switching](#6-branch-points-and-switching)
- [7. Choosing the starting steady state](#7-choosing-the-starting-steady-state)
- [8. A finer curve, a wider range](#8-a-finer-curve-a-wider-range)
- [9. Saving a diagram](#9-saving-a-diagram)

Beyond one parameter:

- [10. Where is the switch bistable? A fold curve in two parameters](#10-where-is-the-switch-bistable-a-fold-curve-in-two-parameters)
- [11. Where does the Brusselator oscillate? A Hopf curve](#11-where-does-the-brusselator-oscillate-a-hopf-curve)
- [12. Periodic orbits from a Hopf point](#12-periodic-orbits-from-a-hopf-point)
- [13. Resting and spiking together: a subcritical Hopf point](#13-resting-and-spiking-together-a-subcritical-hopf-point)
- [14. Orbits found by simulation](#14-orbits-found-by-simulation)
- [15. Codimension-2 points: the catalytic oscillator](#15-codimension-2-points-the-catalytic-oscillator)
- [16. A curve of folds of cycles](#16-a-curve-of-folds-of-cycles)
- [17. The whole diagram at once](#17-the-whole-diagram-at-once)

How it works: the analysis starts from the steady state at the model's current values and follows the curve of
steady states in both directions by pseudo-arclength continuation, so it goes round folds where the curve turns
back. At every point it computes the eigenvalues of the Jacobian, and it locates **folds** (limit points, where two
steady states meet and vanish), **branch points** (where two curves of steady states cross) and **Hopf points**
(where a pair of complex eigenvalues crosses the imaginary axis and oscillations begin). The numerical methods are
those of [bifurcata](https://github.com/sys-bio/bifurcata-rs), run on the model's exact Jacobian. Recipes 10 to 17
follow those points in two parameters, follow the periodic orbits born at Hopf points, and build a whole diagram
automatically.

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

## 10. Where is the switch bistable? A fold curve in two parameters

The switch of recipe 1 is bistable between its two folds. How that range depends on a second parameter, here the
basal synthesis rate `k0`, is the curve of folds in the (`k2`, `k0`) plane: `curve` finds the first fold on the
steady-state branch in `k2` and follows it with `k0` free.

```python
c = bifurcation.curve(switch, ('k2', 'k0'), (0.2, 3), kind='fold')
print(c)
ax = c.plot()
ax.set_ylim(0, 1.3)
```

```
Bifurcation diagram in k2 and k0 (k2 over [0.2, 3]): 2 branches, 1 bifurcation
      kind                                k2            k0           x  period / classification
  CP  cusp                         2.1304113         1.125    0.880112
```

The two folds of recipe 1 are the two arms of one curve, which meet at a **cusp** (CP): inside the wedge the switch
is bistable, outside it has one steady state, and past the cusp (more basal synthesis) the switch becomes graded.
Every point of the curve is a fold: `c.branches[0].values` and `.values2` are its `k2` and `k0`. The range bounds the
first parameter only; a curve that runs off in the second stops at `max_points` (here the lower arm continues to
negative `k0`, which the plot leaves out).

## 11. Where does the Brusselator oscillate? A Hopf curve

The Hopf point of recipe 4 moves with `A`; `kind='hopf'` follows it in (`B`, `A`). For the Brusselator the curve is
known exactly, B = 1 + A^2, and the steady state oscillates above it.

```python
hc = bifurcation.curve(brusselator, ('B', 'A'), (1, 4), kind='hopf', max_points=60)
for b in hc.branches:
    print(np.max(np.abs(b.values - (1 + b.values2**2))))   # 0 to rounding: B = 1 + A^2
hc.plot()
```

On a fold or Hopf curve the analysis also locates the **codimension-2 points** where the picture changes: a cusp, a
**Bogdanov-Takens** point (the fold and Hopf curves meet and the oscillation's frequency goes to zero), a
**Bautin** point (the Hopf point changes from supercritical to subcritical), a zero-Hopf or a double Hopf point.
Recipe 15 has an example with several.

## 12. Periodic orbits from a Hopf point

Past its Hopf point the Brusselator oscillates. `cycles` grows the branch of periodic orbits (limit cycles) out of
the Hopf point and follows it: each point is a whole orbit, with its period and each state's range.

```python
o = bifurcation.cycles(brusselator, 'B', (1, 4), max_step=0.5)
orbits = o.branches[0]
print(orbits.values[0], orbits.period[0])       # starts at the Hopf point, period 2 pi / omega
k = np.argmin(np.abs(orbits.values - 3))
print(f'B = {orbits.values[k]:.3f}: period {orbits.period[k]:.4f}, '
      f'X from {orbits.min("X")[k]:.3f} to {orbits.max("X")[k]:.3f}')
steady = bifurcation.diagram(brusselator, 'B', (1, 4))
ax = steady.plot('X')                           # the steady states of recipe 4 ...
o.plot('X', ax=ax)                              # ... and the orbits' range, dotted
```

```
2.0000000020600135 6.283185307179586
B = 3.010: period 7.1716, X from 0.369 to 3.777
```

The orbits are computed by collocation on a mesh (20 intervals of 4 points by default); the range of a state is
taken over the mesh, so an orbit with sharp peaks, like this one, needs more intervals for an accurate maximum: at
B = 3 the largest X is 3.740 on 20 intervals and 3.750 on 80 (`intervals=80`), and a long simulation gives 3.752.
The period converges faster.
On an orbit the arclength counts every mesh value, so the steps along the branch are small in the parameter:
`max_step` (or `max_points`, default 200) has to be raised to cover a wide range. `o.plot('period')` plots the
period.

Along the branch, the analysis locates the bifurcations of periodic orbits, from their Floquet multipliers: a **fold
of cycles** (LPC: two orbits meet and vanish), a **period doubling** (PD: an orbit of twice the period branches off,
a route to chaos), a **Neimark-Sacker** point (NS: a torus) and a branch point of cycles (BPC). The Brusselator's
orbits have none; recipe 13 has a fold of cycles.

## 13. Resting and spiking together: a subcritical Hopf point

The Morris-Lecar model of an excitable cell, in the fast form MatCont's manual uses (`v` the membrane potential,
`w` the potassium gating, `y` the applied current). Its Hopf point is **subcritical**: the resting state is stable
above it, and the orbits born there are unstable; they grow towards higher current until they turn, at a fold of
cycles, into the stable spiking orbit, which reaches back to lower current. Between the two the cell is bistable,
resting or spiking.

```python
ml = """
minf := (1 + tanh((v + 0.01)/0.15))/2
winf := (1 + tanh((v - z)/0.145))/2
tauw := cosh((v - 0.1)/0.29)
J0: -> v; y - 0.5*(v + 0.5) - 2*w*(v + 0.7) - minf*(v - 1)
J1: -> w; 1.15*(winf - w)*tauw
y = 0.11047; z = 0.1; v = 0.047222; w = 0.32564
"""
rest = bifurcation.diagram(ml, 'y', (-0.1, 0.15), max_step=0.01)
spikes = bifurcation.cycles(ml, 'y', (-0.1, 0.15), intervals=30)
print(rest)
print(spikes)
ax = rest.plot('v')
spikes.plot('v', ax=ax)
ax.set_xlim(0.06, 0.1)
```

```
Bifurcation diagram in y (y over [-0.1, 0.15]): 2 branches, 4 bifurcations
      kind                                 y           v           w  period / classification
  LP  fold                      -0.020727166  -0.0337376    0.136501
  NS0 neutral saddle             0.033207085   -0.119894    0.045956
  H   Hopf                       0.075658786   0.0367563     0.29477  subcritical (l1 = 4.349)
  LP  fold                       0.083256569   -0.244915   0.0085144
Bifurcation diagram in y (y over [-0.1, 0.15]): 1 orbit branch, 1 bifurcation
      kind                                 y           v           w  period / classification
  LPC fold of cycles             0.084569483   0.0437512    0.395978  T = 4.22201
```

Between the Hopf point (y = 0.0757) and the fold of cycles (y = 0.0846) a stable resting state and a stable
spiking orbit coexist. Lowering the current below the Hopf point makes the resting state unstable and the cell starts
spiking; raising it again, the cell keeps spiking until the fold of cycles, where the spiking orbit disappears and
the cell returns to rest. The plot shows each orbit's range of `v` (dotted), not its stability: the unstable orbits
are the inner ones, between the Hopf point and the fold of cycles.

## 14. Orbits found by simulation

`cycles` normally starts at a Hopf point. With `from_simulation=True` it instead simulates the model from its
current state, at the parameter's current value, until it settles on an orbit, and follows that orbit both ways: for
an oscillation with no Hopf point in the range, or one that is not born at a Hopf point at all.

```python
r = rn.RoadRunner(rn.antimony_to_sbml(brusselator))
r.B = 3                                          # oscillating
sim = bifurcation.cycles(r, 'B', (2.5, 3.5), from_simulation=True, max_points=30)
first = sim.branches[0]
print(first.values[0], first.period[0])          # the orbit at B = 3
```

The simulation must reach an attracting orbit: an unstable orbit, or a model that settles to a steady state, cannot
be found this way.

## 15. Codimension-2 points: the catalytic oscillator

MatCont's catalytic oscillator (its manual, section 8.1.5) has two folds and two Hopf points in `q2`. Followed in
(`q2`, `k`), the fold curve has a cusp and two Bogdanov-Takens points, where it meets the Hopf curve; the Hopf curve
has the same two Bogdanov-Takens points and two Bautin points. The values agree with MatCont's printed ones.

```python
catalytic = """
J0: -> x; 2*q1*z^2 - 2*q5*x^2 - q3*x*y
J1: -> y; q2*z - q6*y - q3*x*y
J2: -> s; q4*z - k*q4*s
z := 1 - x - y - s
q1 = 2.5; q2 = 2.204678; q3 = 10; q4 = 0.0675; q5 = 1; q6 = 0.1; k = 0.4
x = 0.001137; y = 0.891483; s = 0.062345
"""
folds = bifurcation.curve(catalytic, ('q2', 'k'), (0.8, 2.3), kind='fold', max_step=0.025, max_points=300)
hopfs = bifurcation.curve(catalytic, ('q2', 'k'), (0.8, 2.3), kind='hopf', max_step=0.1, max_points=400)
print(folds)
print(hopfs)
ax = folds.plot(label='folds')
hopfs.plot(ax=ax, color='C1', label='Hopf points')
ax.set_xlim(0.8, 1.8)
ax.set_ylim(0, 2)
```

```
Bifurcation diagram in q2 and k (q2 over [0.8, 2.3]): 2 branches, 3 bifurcations
      kind                                q2             k           x           y           s  period / classification
  CP  cusp                         1.0064083    0.35599127   0.0359406    0.352005     0.45137
  BT  Bogdanov-Takens              1.1611987    0.72233908    0.016337     0.63841    0.200456
  BT  Bogdanov-Takens              1.4176276    0.97139755    0.115909    0.315467    0.288437
Bifurcation diagram in q2 and k (q2 over [0.8, 2.3]): 2 branches, 4 bifurcations
      kind                                q2             k           x           y           s  period / classification
  GH  Bautin                      0.89131898    0.23248735   0.0180224    0.368238    0.497968
  GH  Bautin                      0.92425502    0.30587927   0.0643113    0.211095     0.55487
  BT  Bogdanov-Takens              1.1611988    0.72233946    0.016337     0.63841    0.200456
  BT  Bogdanov-Takens              1.4176275    0.97139723    0.115909    0.315467    0.288437
```

At a Bogdanov-Takens point a homoclinic orbit is also born; at a Bautin point a curve of folds of cycles starts,
which `cycle_curve` follows (next recipe). The points' normal-form coefficients are in `p.coefficients` (`c` at the
cusp, `a` and `b` at a Bogdanov-Takens point).

## 16. A curve of folds of cycles

`cycle_curve` follows a bifurcation of periodic orbits in two parameters: `kind='lpc'` a fold of cycles, `'pd'` a
period doubling, `'ns'` a Neimark-Sacker point. Here the fold of cycles of recipe 13, followed in (`y`, `z`): the
edge (in current) of the region where resting and spiking coexist, as the potassium gating's half-activation
voltage `z` changes.

```python
lpc = bifurcation.cycle_curve(ml, ('y', 'z'), (-0.1, 0.15), kind='lpc', intervals=30, max_points=60)
print(lpc.branches)
lpc.plot()
```

```
[<Branch 0: 36 orbits, y 0.0845695 to 0.150471, z 0.0789102 to 0.1>, <Branch 1: 60 orbits, y 0.0311535 to 0.0845695, z 0.1 to 0.119878>]
```

Each point of the curve is an orbit at both parameters, with its period and range (`lpc.branches[0].period`).

## 17. The whole diagram at once

`explore` builds the diagram automatically: it follows the steady states from the start both ways, switches at
every branch point it finds, follows the new branches, and so on to `depth` levels; with `cycles=True` it also
follows the periodic orbits from every Hopf point. For AUTO's predator-prey model PP2, started at the state with no
fish and no sharks, one call finds the fish-only branch, the coexistence branch with its fold and Hopf point, and
the orbits from the Hopf point.

```python
pp2 = """
J0: -> fish;   p2*fish*(1 - fish) - fish*sharks - p1*(1 - exp(-p3*fish))
J1: -> sharks; -sharks + p4*fish*sharks
p1 = 0; p2 = 3; p3 = 5; p4 = 3; fish = 0; sharks = 0
"""
x = bifurcation.explore(pp2, 'p1', (0, 1), cycles=True, max_step=0.02)
print(x)
print(x.message)
for b in x.branches:
    start = x.bifurcations[b.origin] if b.origin is not None else None
    print(b, '' if start is None else f'from the {start.label} at p1 = {start.value:.4f}')
ax = x.plot('fish')
ax.set_ylim(-0.1, 1.1)
```

```
Bifurcation diagram in p1 (p1 over [0, 1]): 7 branches, 9 bifurcations
      kind                                p1        fish      sharks  period / classification
  NS0 neutral saddle                     0.4           0           0
  BP  branch point                       0.6           0           0
  BP  branch point                0.60000002  1.50025e-08  -1.17057e-115
  H   Hopf                        0.67159385    0.333333    0.365762  supercritical (l1 = -0.7098)
  NS0 neutral saddle              0.75257749    0.606093  3.37316e-143
  NS0 neutral saddle              0.75861119    0.198846  4.98278e-25
  BP  branch point                0.82190434    0.333333  5.58135e-09
  BP  branch point                0.82190435    0.333333  -1.17801e-22
  LP  fold                        0.83292932    0.411162  2.03729e-25
complete: the diagram is closed: nothing further emanates from it
<Branch 0: 53 points, p1 0 to 1.0199> 
<Branch 1: 2 points, p1 -0.01 to 0> 
<Branch 2: 80 points, p1 -0.0133554 to 0.832826> from the BP at p1 = 0.6000
<Branch 3: 1000 points, p1 5.12916e-10 to 0.606682> from the BP at p1 = 0.6000
<Branch 4: 25 points, p1 0.825705 to 1.00052> from the BP at p1 = 0.8219
<Branch 5: 111 points, p1 -0.00289009 to 0.825705> from the BP at p1 = 0.8219
<Branch 6: 200 orbits, p1 0.671594 to 0.689506> from the H at p1 = 0.6716
```

Each branch point appears once from each of the two curves that cross there. The orbits from the Hopf point stop at
their point budget (`cycle_points_per_branch`, default 200): their period grows without bound (13.3 after 200
orbits, 49 after 2000, by p1 = 0.708) as they approach an orbit of infinite period, so no range bound ends them. The
fish-only branch below p1 = 0.6 runs on to negative fish (mathematically a branch, biologically meaningless) until its
`max_points`; the plot's limits leave it out. The branches form a tree:
`b.parent` is the branch a branch started from and `b.origin` the bifurcation it started at. A curve reached again
from another point is not traced twice. The budgets (`depth`, `max_branches`, `max_total_points`, and for the orbits
`max_cycle_branches` and `cycle_points_per_branch`) and `time_limit` (seconds) keep a diagram of a large model in
bounds; stopping at one is a normal end, keeping what was found, and `x.message` says why it stopped.
