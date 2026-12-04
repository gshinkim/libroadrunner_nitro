"""Bifurcation analysis: how the steady states and periodic orbits of a model change with its parameters.

```python
from roadrunner_nitro import bifurcation
d = bifurcation.diagram(model, 'k1', (0, 10))
print(d)          # the bifurcations found
d.plot('S1')      # the steady states of S1 against k1: solid stable, dashed unstable
```

Five analyses, each returning a `Diagram`:

- `diagram`: the curve of steady states in one parameter, with the stability of every point; folds (limit points),
  branch points and Hopf points located and classified (a Hopf point is supercritical, a stable limit cycle is born,
  or subcritical, an unstable one).
- `curve`: a curve of folds or of Hopf points in two parameters (the boundary between regions of different
  behaviour), with the codimension-2 points on it: cusp, Bogdanov-Takens, zero-Hopf, Bautin, double Hopf.
- `cycles`: the branch of periodic orbits (limit cycles) in one parameter, grown from a Hopf point or found by
  simulation: period and amplitude at every point; folds of cycles, period doublings and Neimark-Sacker (torus)
  points.
- `cycle_curve`: a curve of folds of cycles, period doublings or Neimark-Sacker points in two parameters.
- `explore`: the automatic diagram: every branch point switched at, to a depth, and optionally the periodic orbits
  from every Hopf point.

Curves are followed by pseudo-arclength continuation, so they are traced round folds. The numerical methods are those
of bifurcata (https://github.com/sys-bio/bifurcata-rs), run on the model's exact Jacobian.
"""

import json as _json
import os

import numpy as np

from . import core

__all__ = ['diagram', 'curve', 'cycles', 'cycle_curve', 'explore', 'parameters', 'Diagram', 'Branch', 'Bifurcation']

_NAMES = {'Fold': 'fold', 'BranchPoint': 'branch point', 'Hopf': 'Hopf', 'NeutralSaddle': 'neutral saddle',
          'Cusp': 'cusp', 'BogdanovTakens': 'Bogdanov-Takens', 'ZeroHopf': 'zero-Hopf', 'Bautin': 'Bautin',
          'HopfHopf': 'double Hopf', 'FoldCycle': 'fold of cycles', 'PeriodDoubling': 'period doubling',
          'NeimarkSacker': 'Neimark-Sacker', 'BranchPointCycle': 'branch point of cycles'}
_DIRECTIONS = {'both': 0, 'up': 1, 'down': -1, 0: 0, 1: 1, -1: -1}


def _core(model):
    """The core RoadRunner of a RoadRunner instance (its current values), or a new one for SBML, Antimony or a
    file."""
    if hasattr(model, '_rr'):
        return model._rr
    from .fit import _model_sbml
    return core.RoadRunner(_model_sbml(model))


def parameters(model):
    """The names that can be varied: global parameters (not those set by rules), boundary species and conserved
    moiety totals (``_CSUM0``, ... when the model has conservation laws)."""
    return list(_core(model)._bifurcation_parameter_ids())


def _run(model, analysis, parameter, range, second=None, kind=None, direction='both', **opts):
    lo, hi = (float(v) for v in range)
    if direction not in _DIRECTIONS:
        raise ValueError(f"direction: 'both', 'up' or 'down' (got {direction!r})")
    opts['direction'] = _DIRECTIONS[direction]
    d = _core(model)._bifurcation_run(analysis, parameter, lo, hi, second, kind, opts)
    return Diagram(d, (lo, hi))


def _pair(parameters):
    if isinstance(parameters, str) or len(parameters) != 2:
        raise ValueError(f"parameters: a pair of names, the first one bounded by the range (got {parameters!r})")
    return parameters


def diagram(model, parameter, range, direction='both', switch=False, max_points=1000, step=None, max_step=None,
            min_step=None, normal_forms=True):
    """Follow the steady states of `model` as `parameter` varies over `range`.

    - `model`: a RoadRunner instance (its current values are used and left unchanged), or SBML or Antimony text,
      or a file name.
    - `parameter`: a global parameter, a boundary species (its concentration) or a conserved total ``_CSUMk``
      (an amount); `parameters(model)` lists them.
    - `range`: (lower, upper). The analysis starts from the steady state at the model's current values, so the
      parameter's current value must lie in the range; the curve is followed in both directions from there until it
      leaves the range.
    - `direction`: 'both' (default), 'up' or 'down' from the current value.
    - `switch`: at each branch point, also follow the other branch through it (both ways).
    - `max_points`: points per branch at most (default 1000).
    - `step`, `max_step`, `min_step`: arclength steps (the curve is measured in the parameter and all independent
      states together). By default the first step is max(0.01, width / 1000) and the largest max(0.1, width / 100),
      width = upper - lower; lower `max_step` for a finer curve.
    - `normal_forms`: classify the points found (default True).

    The steady state at the start is the one the steady-state solver finds from the current values. Where a model
    has several, it may not be the one wanted: simulate the model first (or set values near the steady state
    wanted), and the analysis starts from there.

    Models with events, delays, algebraic rules or rates depending on time are refused.
    """
    return _run(model, 'steady', parameter, range, direction=direction, switch=bool(switch), max_points=int(max_points),
                initial_step=step, max_step=max_step, min_step=min_step, normal_forms=bool(normal_forms))


def curve(model, parameters, range, kind='fold', direction='both', switch=False, max_points=1000, step=None,
          max_step=None, min_step=None):
    """Follow a curve of folds (`kind` 'fold') or of Hopf points ('hopf') in two parameters.

    - `parameters`: (first, second). The steady states are followed in the first parameter over `range` (from the
      steady state at the model's current values, as `diagram`) to the first fold or Hopf point; that point is then
      followed with both parameters free. `range` bounds the first parameter only: a curve that runs off in the
      second ends at `max_points`.
    - `switch`: from each zero-Hopf and Bogdanov-Takens point on the curve, also follow the curve of the other kind.
    - `direction`, `max_points`, `step`, `max_step`, `min_step`: as in `diagram`, for the curve.

    Every point of the curve is a fold (or Hopf point); the points found on it are codimension-2: 'Cusp' (two folds
    meet; coefficient c), 'BogdanovTakens' (the fold and Hopf curves meet, the Hopf frequency goes to 0; a, b),
    'ZeroHopf', 'Bautin' (the Hopf point changes from supercritical to subcritical: a fold of cycles starts there)
    and 'HopfHopf'. The result's branches have `values` and `values2` (the two parameters at each point);
    `Diagram.plot` draws the curve in the parameter plane.
    """
    p1, p2 = _pair(parameters)
    return _run(model, 'curve', p1, range, second=p2, kind=str(kind), direction=direction, switch=bool(switch),
                max_points=int(max_points), initial_step=step, max_step=max_step, min_step=min_step)


def cycles(model, parameter, range, from_simulation=False, direction='both', max_points=200, step=None, max_step=None,
           min_step=None, intervals=20, coll_points=4, settle=400.0, search=60.0, simulation_step=1e-3):
    """Follow the branch of periodic orbits (limit cycles) as `parameter` varies over `range`.

    - The orbits are grown out of the first Hopf point on the steady-state branch through the steady state at the
      model's current values (the branch starts at the Hopf point, with period 2 pi / omega). With
      `from_simulation=True` the model is instead simulated from its current state, at the parameter's current
      value, onto an attracting orbit (`settle` time units of transient, `search` to find one period, fixed step
      `simulation_step`), which is then followed both ways: for an orbit with no Hopf point to grow from.
    - The orbits are computed by orthogonal collocation on `intervals` mesh intervals with `coll_points` points each
      (default 20 and 4; more intervals for an orbit with sharp peaks).
    - `max_points`: orbits on the branch at most (default 200); `direction`, `step`, `max_step`, `min_step` as in
      `diagram` (on an orbit the arclength counts every mesh value).

    Each orbit has its period (`Branch.period`) and each state's minimum and maximum over the orbit
    (`Branch.min('S')`, `Branch.max('S')`; taken over the mesh, so a sharp peak needs more intervals). Located on the
    branch, from the Floquet multipliers: 'FoldCycle' (two orbits meet and vanish), 'PeriodDoubling' (an orbit of
    twice the period branches off), 'NeimarkSacker' (a torus) and 'BranchPointCycle'. An orbit's stability is not
    reported per point.
    """
    return _run(model, 'cycles', parameter, range, direction=direction, from_simulation=bool(from_simulation),
                max_points=int(max_points), initial_step=step, max_step=max_step, min_step=min_step,
                intervals=int(intervals), coll_points=int(coll_points), settle=float(settle), search=float(search),
                step=float(simulation_step))


def cycle_curve(model, parameters, range, kind='lpc', from_simulation=False, direction='both', max_points=200,
                step=None, max_step=None, min_step=None, intervals=20, coll_points=4):
    """Follow a curve of folds of cycles (`kind` 'lpc'), period doublings ('pd') or Neimark-Sacker points ('ns') in two
    parameters.

    - `parameters`: (first, second). The branch of periodic orbits is followed in the first parameter (as `cycles`,
      including `from_simulation`, `intervals` and `coll_points`) to its first point of that kind, which is then
      followed with both parameters free. `range` bounds the first parameter, for the orbits and the curve.
    - `direction`, `max_points`, `step`, `max_step`, `min_step`: for the curve.

    Each point of the curve is an orbit at both parameters (`values`, `values2`, `period`, `min`, `max`); the
    codimension-2 points of cycles on it are located.
    """
    p1, p2 = _pair(parameters)
    return _run(model, 'cycle_curve', p1, range, second=p2, kind=str(kind), direction=direction,
                from_simulation=bool(from_simulation), max_points=int(max_points), initial_step=step, max_step=max_step,
                min_step=min_step, intervals=int(intervals), coll_points=int(coll_points))


def explore(model, parameter, range, depth=3, cycles=False, max_branches=32, max_total_points=20000,
            max_cycle_branches=4, max_cycle_points=4000, cycle_points_per_branch=200, time_limit=None, max_points=1000,
            step=None, max_step=None, min_step=None, intervals=20, coll_points=4):
    """The automatic bifurcation diagram in `parameter` over `range`.

    From the steady state at the model's current values the steady states are followed both ways; at every branch
    point found the other branch is followed too, level by level to `depth`; with `cycles=True` the periodic orbits
    from every Hopf point are followed as well (one level below the branch carrying the Hopf point). A curve already
    traced, reached again from another point, is not traced twice.

    - Budgets: `max_branches` steady-state branches, `max_total_points` points on them over the whole diagram;
      `max_cycle_branches` orbit branches, `max_cycle_points` points on them, `cycle_points_per_branch` on each;
      `time_limit` in seconds. Stopping at a budget is a normal end (`Diagram.ok` stays True; `message` says why),
      keeping everything found.
    - `max_points`, `step`, `max_step`, `min_step`: as in `diagram`, per branch; `intervals`, `coll_points`: the
      orbits' mesh, as in `cycles`.

    The branches form a tree: `Branch.parent` and `Branch.origin` give where each one starts; `Branch.kind` tells
    steady states ('equilibrium') from orbits ('cycle').
    """
    return _run(model, 'diagram', parameter, range, max_depth=int(depth), cycles=bool(cycles),
                max_branches=int(max_branches), max_total_points=int(max_total_points),
                max_cycle_branches=int(max_cycle_branches), max_cycle_points=int(max_cycle_points),
                cycle_points_per_branch=int(cycle_points_per_branch),
                time_limit=None if time_limit is None else float(time_limit), max_points=int(max_points),
                initial_step=step, max_step=max_step, min_step=min_step, intervals=int(intervals),
                coll_points=int(coll_points))


class Bifurcation:
    """A located bifurcation.

    - `kind`: 'Fold', 'BranchPoint', 'Hopf' or 'NeutralSaddle' (a pair of real eigenvalues summing to zero: it
      looks like a Hopf point to the test function but is not a bifurcation); on fold and Hopf curves 'Cusp',
      'BogdanovTakens', 'ZeroHopf', 'Bautin', 'HopfHopf'; on periodic orbits 'FoldCycle', 'PeriodDoubling',
      'NeimarkSacker', 'BranchPointCycle'; on their curves bifurcata's names of the codimension-2 points of cycles.
      `label`: 'LP', 'BP', 'H', 'NS0', 'CP', 'BT', 'ZH', 'GH', 'HH', 'LPC', 'PD', 'NS', 'BPC', ...
    - `value`: the (first) parameter's value; `value2`: the second parameter's on a two-parameter curve (else None);
      `period`: on a periodic orbit, its period (else None); `state`: {state id: value} there (on an orbit, its
      state at one phase).
    - `classification`: for a Hopf point 'supercritical' (a stable limit cycle is born) or 'subcritical' (an
      unstable one: expect hysteresis), 'degenerate' when the coefficient is too close to zero to have a reliable
      sign (a Bautin point is suspected); otherwise 'unknown'.
    - `coefficients`: the normal-form coefficients: `a` for a fold (near 0: a cusp is suspected), and for a Hopf
      point `l1` (the first Lyapunov coefficient, Kuznetsov's normalisation), `l1MatCont` (MatCont's: l1 times
      omega) and `omega` (the angular frequency of the cycle born there; period 2 pi / omega); `c` at a cusp, `a`
      and `b` at a Bogdanov-Takens point, others at further points.
    - `branch`: the id of the branch it lies on; `detail`: the analysis' own description.
    """

    def __init__(self, d, state_ids):
        self.id = d['id']
        self.branch = d['branch']
        self.kind = d['kind']
        self.label = d['abbreviation']
        self.value = d['parameter']
        self.value2 = d.get('parameter2')
        self._period = d.get('period')
        self.state = dict(zip(state_ids, d['states']))
        self.coefficients = dict(d['coefficients'])
        self.classification = d['classification']
        self.detail = d['detail']

    @property
    def l1(self):
        """First Lyapunov coefficient of a Hopf point (None otherwise)."""
        return self.coefficients.get('l1')

    @property
    def omega(self):
        """Angular frequency at a Hopf point (None otherwise)."""
        return self.coefficients.get('omega')

    @property
    def period(self):
        """On a periodic orbit its period; at a Hopf point the period 2 pi / omega of the cycle born there; None
        otherwise."""
        if self._period is not None:
            return self._period
        w = self.omega
        return None if not w else 2 * np.pi / w

    def __repr__(self):
        c = f' {self.classification}' if self.classification not in ('unknown', '') else ''
        v2 = '' if self.value2 is None else f', {self.value2:.8g}'
        return f'<Bifurcation {self.label} at {self.value:.8g}{v2}{c}>'


class Branch:
    """One curve: of steady states (`kind` 'equilibrium'), or of periodic orbits ('cycle').

    - `values`: the (first) parameter at each point; `values2`: the second parameter on a two-parameter curve (else
      None); `branch['S1']` is one state's column (or a parameter's, by its name, or 'period').
    - Steady states: `states` (points x states, `Diagram.state_ids`); `stable` (whether each point is stable);
      `unstable` (the number of eigenvalues with positive real part: 0 stable, 1 a saddle, 2 past a Hopf point,
      ...); `eigenvalues` (points x independent states, complex, of the Jacobian of the independent states).
    - Periodic orbits: `period` at each point; `min('S')` and `max('S')`, each state's range over the orbit (for the
      independent states, `Diagram.independent_ids`); `stable` and `unstable` are None (an orbit's stability is
      its Floquet multipliers, not reported per point); `states` holds each orbit's state at one phase.
    - `parent`, `origin`: for a branch found by switching (or the orbits from a Hopf point in `explore`), the branch
      it started from (its `id`) and the bifurcation it starts at (an index into `Diagram.bifurcations`); None
      otherwise.
    - `termination`: why it ended ('parameterBound', 'maxPoints', 'stepTooSmall', ...); the last point is the first
      past the bound of the range.
    """

    def __init__(self, d, parameters, state_ids, independent_ids):
        self.id = d['id']
        self.kind = d.get('kind', 'equilibrium')
        self.parent = d['parent']
        self.origin = d['origin']
        self.parameters = list(parameters)
        self.parameter = self.parameters[0]
        self.state_ids = list(state_ids)
        self.independent_ids = list(independent_ids)
        self.values = np.asarray(d['parameter'])
        self.values2 = None if d.get('parameter2') is None else np.asarray(d['parameter2'])
        self.states = np.asarray(d['states'])
        cycle = self.kind == 'cycle'
        self.unstable = None if cycle else np.asarray(d['unstable'], dtype=int)
        self.stable = None if cycle else self.unstable == 0
        self.eigenvalues = np.asarray(d['eigenvalues'])
        self.period = np.asarray(d['period']) if cycle else None
        self._min = np.asarray(d['state_min']) if cycle else None
        self._max = np.asarray(d['state_max']) if cycle else None
        self.termination = d['termination']
        self.termination_detail = d['termination_detail']

    def _column(self, m, name):
        if m is None:
            raise ValueError('min and max are the range over a periodic orbit: this branch is of steady states')
        try:
            return m[:, self.independent_ids.index(name.strip('[]'))]
        except ValueError:
            raise KeyError(f"'{name}': not an independent state ({', '.join(self.independent_ids)})") from None

    def min(self, name):
        """The smallest value of state `name` over each periodic orbit (taken over the collocation mesh)."""
        return self._column(self._min, name)

    def max(self, name):
        """The largest value of state `name` over each periodic orbit (taken over the collocation mesh)."""
        return self._column(self._max, name)

    def __getitem__(self, name):
        if name == self.parameters[0]:
            return self.values
        if len(self.parameters) > 1 and name == self.parameters[1]:
            return self.values2
        if name == 'period' and self.period is not None:
            return self.period
        try:
            return self.states[:, self.state_ids.index(name.strip('[]'))]
        except ValueError:
            raise KeyError(f"'{name}': not a state of the model ({', '.join(self.state_ids)})") from None

    def __len__(self):
        return len(self.values)

    def __repr__(self):
        what = 'orbits' if self.kind == 'cycle' else 'points'
        p2 = '' if self.values2 is None else f', {self.parameters[1]} {self.values2.min():.6g} to {self.values2.max():.6g}'
        return (f'<Branch {self.id}: {len(self)} {what}, {self.parameter} {self.values.min():.6g} to '
                f'{self.values.max():.6g}{p2}>')


class Diagram:
    """The result of an analysis: `branches`, `bifurcations`, and the run's `message`.

    - `parameters`: the parameter(s) varied, one or two (`parameter`: the first); `range`: the first one's range;
      `state_ids`: every state of the model (floating species, then variables with rate rules) as the columns of
      `Branch.states`; `independent_ids`: those the analysis solves for (the others follow from conservation laws),
      the states of `Branch.min` and `Branch.max`.
    - `ok`: False when the continuation failed (`message` says why). Reaching the end of the range, or a budget of
      `explore`, is normal.
    - `declined`: points that looked like bifurcations but were not confirmed, with the reason; `switch_failures`:
      branch points where switching failed (and in `explore`, Hopf points where orbits would not start).
    - `to_json()`: the run in bifurcata's ``bifurcata/1`` format (as websim and the Delphi Bifurcata write it).
    """

    def __init__(self, d, range):
        self.parameters = list(d.get('parameters', [d['parameter']]))
        self.parameter = self.parameters[0]
        self.range = range
        self.state_ids = list(d['state_ids'])
        self.independent_ids = list(d['independent_ids'])
        self.branches = [Branch(b, self.parameters, self.state_ids, self.independent_ids) for b in d['branches']]
        self.bifurcations = [Bifurcation(b, self.state_ids) for b in d['bifurcations']]
        self.exit_code = d['exit_code']
        self.ok = self.exit_code in (0, 1)
        self.message = d['message']
        self.declined = list(d['declined'])
        self.switch_failures = list(d['switch_failures'])
        self._json = d['json']

    def to_json(self, path=None):
        """The run as ``bifurcata/1`` JSON text; written to `path` as well when given."""
        if path is not None:
            with open(os.fspath(path), 'w', encoding='utf-8') as f:
                f.write(self._json)
        return self._json

    def to_dict(self):
        """The ``bifurcata/1`` JSON as Python objects."""
        return _json.loads(self._json)

    def __getitem__(self, kind):
        """The bifurcations of one kind: d['Hopf'], d['Fold'] (or 'LP', 'H', 'BP', 'PD', ...)."""
        return [b for b in self.bifurcations if kind in (b.kind, b.label)]

    def __str__(self):
        nb, nx = len(self.branches), len(self.bifurcations)
        kinds = {b.kind for b in self.branches}
        what = 'orbit branch' if kinds == {'cycle'} else 'branch'
        title = (f'Bifurcation diagram in {" and ".join(self.parameters)} ({self.parameter} over '
                 f'[{self.range[0]:g}, {self.range[1]:g}]): {nb} {what}{"es" if nb != 1 else ""}, '
                 f'{nx} bifurcation{"s" if nx != 1 else ""}')
        lines = [title]
        if self.bifurcations:
            two = len(self.parameters) > 1
            ids = self.state_ids[:4 - two]
            w = max([len(s) for s in ids] + [10])
            head = f'  {"":4}{"kind":24}{self.parameter:>14}' + (f'{self.parameters[1]:>14}' if two else '')
            head += '  ' + '  '.join(f'{s:>{w}}' for s in ids) + ('  ...' if len(self.state_ids) > len(ids) else '')
            lines.append(head + '  period / classification')
            for b in sorted(self.bifurcations, key=lambda b: (b.value2 is not None, b.value)):
                row = f'  {b.label:4}{_NAMES.get(b.kind, b.kind):24}{b.value:>14.8g}'
                if two:
                    row += f'{b.value2:>14.8g}'
                row += '  ' + '  '.join(f'{b.state[s]:>{w}.6g}' for s in ids) + ('  ...' if len(self.state_ids) > len(ids) else '')
                extra = ''
                if b._period is not None:
                    extra = f'T = {b._period:.6g}'
                elif b.kind == 'Hopf':
                    extra = b.classification + (f' (l1 = {b.l1:.4g})' if b.l1 is not None else '')
                lines.append(f'{row}  {extra}'.rstrip())
        if not self.ok:
            lines.append(f'  failed: {self.message}')
        for s in self.switch_failures:
            lines.append(f'  switching failed at {s}')
        for s in self.declined:
            lines.append(f'  not confirmed: {s}')
        return '\n'.join(lines)

    def __repr__(self):
        return self.__str__()

    def plot(self, y=None, ax=None, labels=True, title=None, show=None, color=None, label=None):
        """Plot the diagram; returns the matplotlib Axes.

        - One parameter: the states against the parameter. Steady states solid where stable, dashed where unstable;
          periodic orbits as the range of the state over each orbit (its maximum and minimum, dotted lines). `y`: a
          state id or a list of them (default: all states), or 'period' (the orbits' periods).
        - Two parameters: the curves in the parameter plane (the first parameter across), `y` unused.

        Each bifurcation is marked and labelled (LP fold, H Hopf, BP branch point, CP cusp, BT Bogdanov-Takens, GH
        Bautin, LPC fold of cycles, PD period doubling, NS Neimark-Sacker, ...). `color`: one colour for every curve
        (to tell two diagrams apart on the same `ax`); `label`: the legend entry for this diagram's curves."""
        import matplotlib.pyplot as plt
        if ax is None:
            _, ax = plt.subplots()
        colors = plt.rcParams['axes.prop_cycle'].by_key().get('color', ['C0'])
        mark = lambda b: 'red' if b.kind in ('Hopf', 'Bautin', 'HopfHopf') else 'black'  # noqa: E731
        if len(self.parameters) > 1:
            for i, br in enumerate(self.branches):
                col = color or (colors[i % len(colors)] if br.parent is not None else colors[0])
                ax.plot(br.values, br.values2, color=col, label=label if i == 0 else None)
            if label:
                ax.legend()
            for b in self.bifurcations:
                ax.plot(b.value, b.value2, 'o', color=mark(b), markersize=5)
                if labels:
                    ax.annotate(b.label, (b.value, b.value2), textcoords='offset points', xytext=(4, 4), fontsize=8)
            ax.set_xlabel(self.parameters[0])
            ax.set_ylabel(self.parameters[1])
        else:
            ys = self.state_ids if y is None else [y] if isinstance(y, str) else list(y)
            ys = [s.strip('[]') for s in ys]
            for k, s in enumerate(ys):
                col = color or colors[k % len(colors)]
                first = True
                for br in self.branches:
                    v = br.values
                    if br.kind == 'cycle':
                        if s == 'period':
                            ax.plot(v, br.period, color=col, linestyle=':', label='period' if first else None)
                            first = False
                        elif s in br.independent_ids:
                            ax.plot(v, br.max(s), color=col, linestyle=':', label=f'{s} (orbit range)' if first and len(ys) > 1 else None)
                            ax.plot(v, br.min(s), color=col, linestyle=':')
                            first = False
                        continue
                    if s == 'period':
                        continue
                    x, st = br[s], br.stable
                    # runs of equal stability, each joined to the next point so the curve has no gaps
                    start = 0
                    for i in range(1, len(v) + 1):
                        if i == len(v) or st[i] != st[start]:
                            end = min(i + 1, len(v))
                            ax.plot(v[start:end], x[start:end], color=col, linestyle='-' if st[start] else '--',
                                    label=(label or s) if first else None)
                            first = False
                            start = i
                for b in self.bifurcations:
                    if b.kind == 'NeutralSaddle':
                        continue
                    yv = b._period if s == 'period' else b.state.get(s)
                    if yv is None or (s == 'period' and b._period is None):
                        continue
                    if s != 'period' and b._period is not None:  # an orbit's state at one phase: mark its range instead
                        br = next((x for x in self.branches if x.id == b.branch), None)
                        if br is not None and br.kind == 'cycle' and s in br.independent_ids:
                            i = int(np.argmin(np.abs(br.values - b.value)))
                            yv = br.max(s)[i]
                    ax.plot(b.value, yv, 'o', color=mark(b), markersize=5)
                    if labels:
                        ax.annotate(b.label, (b.value, yv), textcoords='offset points', xytext=(4, 4), fontsize=8)
            ax.set_xlim(*self.range)
            ax.set_xlabel(self.parameter)
            ax.set_ylabel(ys[0] if len(ys) == 1 else 'steady state')
            if len(ys) > 1:
                ax.legend()
        if title:
            ax.set_title(title)
        if show:
            plt.show()
        return ax
