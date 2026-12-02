"""Bifurcation analysis: how the steady states of a model change as one parameter varies.

```python
from roadrunner_nitro import bifurcation
d = bifurcation.diagram(model, 'k1', (0, 10))
print(d)          # the bifurcations found
d.plot('S1')      # the steady states of S1 against k1: solid stable, dashed unstable
```

The steady-state curve is followed by pseudo-arclength continuation, so it is traced round folds. Along it the
stability of every point is computed, and folds (limit points, saddle-nodes), branch points and Hopf points are
located and classified: a Hopf point is supercritical (a stable limit cycle is born) or subcritical (an unstable
one), from its first Lyapunov coefficient. With ``switch=True`` the other branch through each branch point is
followed too. The numerical methods are those of bifurcata (https://github.com/sys-bio/bifurcata-rs), run on the
model's exact Jacobian.
"""

import json as _json
import os

import numpy as np

from . import core

__all__ = ['diagram', 'parameters', 'Diagram', 'Branch', 'Bifurcation']

_NAMES = {'Fold': 'fold', 'BranchPoint': 'branch point', 'Hopf': 'Hopf', 'NeutralSaddle': 'neutral saddle'}


def _core(model):
    """The core RoadRunner of a RoadRunner instance (its current values), or a new one for SBML, Antimony or a
    file."""
    if hasattr(model, '_rr'):
        return model._rr
    from .fit import _model_sbml
    return core.RoadRunner(_model_sbml(model))


def parameters(model):
    """The names that can be varied in `diagram`: global parameters (not those set by rules), boundary species
    and conserved moiety totals (``_CSUM0``, ... when the model has conservation laws)."""
    return list(_core(model)._bifurcation_parameter_ids())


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
    lo, hi = (float(v) for v in range)
    dirs = {'both': 0, 'up': 1, 'down': -1, 0: 0, 1: 1, -1: -1}
    if direction not in dirs:
        raise ValueError(f"direction: 'both', 'up' or 'down' (got {direction!r})")
    d = _core(model)._bifurcation(parameter, lo, hi, dirs[direction], bool(switch), int(max_points),
                                  None if step is None else float(step), None if min_step is None else float(min_step),
                                  None if max_step is None else float(max_step), None, bool(normal_forms))
    return Diagram(d, (lo, hi))


class Bifurcation:
    """A located bifurcation.

    - `kind`: 'Fold', 'BranchPoint', 'Hopf' or 'NeutralSaddle' (a pair of real eigenvalues summing to zero: it
      looks like a Hopf point to the test function but is not a bifurcation); `label`: 'LP', 'BP', 'H', 'NS0'.
    - `value`: the parameter's value; `state`: {state id: steady-state value} there.
    - `classification`: for a Hopf point 'supercritical' (a stable limit cycle is born) or 'subcritical' (an
      unstable one: expect hysteresis), 'degenerate' when the coefficient is too close to zero to have a reliable
      sign (a Bautin point is suspected); otherwise 'unknown'.
    - `coefficients`: the normal-form coefficients: `a` for a fold (near 0: a cusp is suspected), and for a Hopf
      point `l1` (the first Lyapunov coefficient, Kuznetsov's normalisation), `l1MatCont` (MatCont's: l1 times
      omega) and `omega` (the angular frequency of the cycle born there; period 2 pi / omega).
    - `branch`: the id of the branch it lies on; `detail`: the analysis' own description.
    """

    def __init__(self, d, state_ids):
        self.id = d['id']
        self.branch = d['branch']
        self.kind = d['kind']
        self.label = d['abbreviation']
        self.value = d['parameter']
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
        """Period 2 pi / omega of the cycle born at a Hopf point (None otherwise)."""
        w = self.omega
        return None if not w else 2 * np.pi / w

    def __repr__(self):
        c = f' {self.classification}' if self.classification not in ('unknown', '') else ''
        return f'<Bifurcation {self.label} at {self.value:.8g}{c}>'


class Branch:
    """One curve of steady states.

    - `values`: the parameter at each point; `states`: points x states (`Diagram.state_ids`); `branch['S1']` is
      one state's column (or the parameter's, by its name).
    - `stable`: whether each point is stable; `unstable`: the number of eigenvalues with positive real part
      (0: stable, 1: a saddle, 2 at a Hopf point's unstable side, ...); `eigenvalues`: points x independent states
      (complex), of the Jacobian of the independent states.
    - `parent`, `origin`: for a branch found by switching, the branch it was switched from (its `id`) and the
      branch point it starts at (an index into `Diagram.bifurcations`); None otherwise.
    - `termination`: why it ended ('parameterBound', 'maxPoints', 'stepTooSmall', ...); the last point is the first
      past the bound of the range.
    """

    def __init__(self, d, parameter, state_ids):
        self.id = d['id']
        self.parent = d['parent']
        self.origin = d['origin']
        self.parameter = parameter
        self.state_ids = list(state_ids)
        self.values = np.asarray(d['parameter'])
        self.states = np.asarray(d['states'])
        self.unstable = np.asarray(d['unstable'], dtype=int)
        self.stable = self.unstable == 0
        self.eigenvalues = np.asarray(d['eigenvalues'])
        self.termination = d['termination']
        self.termination_detail = d['termination_detail']

    def __getitem__(self, name):
        if name == self.parameter:
            return self.values
        try:
            return self.states[:, self.state_ids.index(name.strip('[]'))]
        except ValueError:
            raise KeyError(f"'{name}': not a state of the model ({', '.join(self.state_ids)})") from None

    def __len__(self):
        return len(self.values)

    def __repr__(self):
        return f'<Branch {self.id}: {len(self)} points, {self.parameter} {self.values.min():.6g} to {self.values.max():.6g}>'


class Diagram:
    """The result of `diagram`: `branches`, `bifurcations`, and the run's `message`.

    - `parameter`, `range`; `state_ids`: every state of the model (floating species, then variables with rate
      rules) as the columns of `Branch.states`; `independent_ids`: those the analysis solves for (the others follow
      from conservation laws).
    - `ok`: False when the continuation failed (`message` says why). Reaching the end of the range is normal.
    - `declined`: points that looked like bifurcations but were not confirmed, with the reason; `switch_failures`:
      branch points where switching failed.
    - `to_json()`: the run in bifurcata's ``bifurcata/1`` format (as websim and the Delphi Bifurcata write it).
    """

    def __init__(self, d, range):
        self.parameter = d['parameter']
        self.range = range
        self.state_ids = list(d['state_ids'])
        self.independent_ids = list(d['independent_ids'])
        self.branches = [Branch(b, self.parameter, self.state_ids) for b in d['branches']]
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
        """The bifurcations of one kind: d['Hopf'], d['Fold'] (or 'LP', 'H', 'BP')."""
        return [b for b in self.bifurcations if kind in (b.kind, b.label)]

    def __str__(self):
        lines = [f'Bifurcation diagram in {self.parameter} over [{self.range[0]:g}, {self.range[1]:g}]: '
                 f'{len(self.branches)} branch{"es" if len(self.branches) != 1 else ""}, '
                 f'{len(self.bifurcations)} bifurcation{"s" if len(self.bifurcations) != 1 else ""}']
        if self.bifurcations:
            w = max(len(s) for s in self.state_ids[:4])
            lines.append(f'  {"":4}{"kind":16}{self.parameter:>14}  ' + '  '.join(f'{s:>{max(w, 10)}}' for s in self.state_ids[:4])
                         + ('  ...' if len(self.state_ids) > 4 else '') + '  classification')
            for b in sorted(self.bifurcations, key=lambda b: b.value):
                st = '  '.join(f'{b.state[s]:>{max(w, 10)}.6g}' for s in self.state_ids[:4]) + ('  ...' if len(self.state_ids) > 4 else '')
                c = b.classification if b.kind == 'Hopf' else ''
                if b.kind == 'Hopf' and b.l1 is not None:
                    c += f' (l1 = {b.l1:.4g})'
                lines.append(f'  {b.label:4}{_NAMES.get(b.kind, b.kind):16}{b.value:>14.8g}  {st}  {c}'.rstrip())
        if not self.ok:
            lines.append(f'  failed: {self.message}')
        for s in self.switch_failures:
            lines.append(f'  switching failed at {s}')
        for s in self.declined:
            lines.append(f'  not confirmed: {s}')
        return '\n'.join(lines)

    def __repr__(self):
        return self.__str__()

    def plot(self, y=None, ax=None, labels=True, title=None, show=None):
        """Steady states against the parameter: solid where stable, dashed where unstable, each bifurcation
        marked and labelled (LP fold, H Hopf, BP branch point). `y`: a state id or a list of them (default: all
        states). Returns the matplotlib Axes."""
        import matplotlib.pyplot as plt
        ys = self.state_ids if y is None else [y] if isinstance(y, str) else list(y)
        ys = [s.strip('[]') for s in ys]
        if ax is None:
            _, ax = plt.subplots()
        colors = plt.rcParams['axes.prop_cycle'].by_key().get('color', ['C0'])
        for k, s in enumerate(ys):
            col = colors[k % len(colors)]
            first = True
            for br in self.branches:
                v, x, st = br.values, br[s], br.stable
                # runs of equal stability, each joined to the next point so the curve has no gaps
                start = 0
                for i in range(1, len(v) + 1):
                    if i == len(v) or st[i] != st[start]:
                        end = min(i + 1, len(v))
                        ax.plot(v[start:end], x[start:end], color=col, linestyle='-' if st[start] else '--',
                                label=s if first else None)
                        first = False
                        start = i
            for b in self.bifurcations:
                if b.kind == 'NeutralSaddle':
                    continue
                ax.plot(b.value, b.state[s], 'o', color='black' if b.kind != 'Hopf' else 'red', markersize=5)
                if labels:
                    ax.annotate(b.label, (b.value, b.state[s]), textcoords='offset points', xytext=(4, 4), fontsize=8)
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
