# Model fitting in Python

`roadrunner_nitro.fit` fits SBML models to data: exact gradients, local and global optimizers, confidence
intervals from the Fisher information, profile likelihood and the bootstrap, and prediction bands. It is
roadrunner_nitro's own module; the rest of the Python API is libroadrunner's, and
[libroadrunner's documentation](https://libroadrunner.readthedocs.io/en/latest/) applies to it.

```python
import numpy as np
from roadrunner_nitro import fit

# the model, as Antimony text: X0 -> S1 -> (X0 held constant)
model = """
J1: $X0 -> S1; k1*X0
J2: S1 -> ; k2*S1
X0 = 10; S1 = 0
k1 = 1; k2 = 1
"""

# the data: S1 measured over time
t = np.array([0, 2, 4, 6, 8, 10, 15, 20, 25, 30.])
s1 = np.array([0.0, 7.0, 14.0, 17.2, 19.7, 21.5, 22.7, 24.4, 24.4, 26.6])

r = fit.fit_model(model, {'time': t, 'S1': s1}, ['k1', 'k2'])
print(r)          # values, 95% intervals, fit statistics
r.plot()          # data and fitted curves
```

`model` can be Antimony text (as here), SBML text, the name of a model file (SBML or Antimony), or a `RoadRunner`
instance. The data are a dict, a pandas DataFrame or a simulation result, with a `time` column and one column per
measured quantity, named by its model symbol. The values in the model (`k1 = 1; k2 = 1`) are where the search
starts.

## Where to start

- The best place to start is to look at the short, tested examples in the **[recipes](recipes.md)**, for common
  tasks from a first time-course fit to profile likelihood, the bootstrap and prediction bands.
- **API reference**, at three levels:
    - [`ModelFitter`](api/modelfitter.md): a fit built step by step; for teaching and first fits.
    - [`fit_model`](api/fit_model.md): one call for a model and a data table; returns a `ModelFit`.
    - [`Problem`](api/problem.md): full control, and PEtab problems; its fits, profiles and bootstraps return the
      [results](api/results.md) objects.

## Conventions

- **Parameter vectors** ("theta") hold the estimated parameters in `Problem.free_ids` order, each on its own scale
  (lin, log or log10). `to_linear` and `to_scale` convert.
- **The objective** is the negative log-likelihood of the data (PEtab's convention, constants included), plus the
  priors' negative log densities.
- **Errors:** a failed simulation raises `RuntimeError`; bad input raises `ValueError`. `fit`, `profile` and
  `bootstrap` raise `roadrunner_nitro.roadrunner.RoadRunnerError` for both, which is a `ValueError` and a `RuntimeError`.
- **Reproducible:** the same seed gives the same result, to the last bit, whatever the number of threads.

## Bifurcation analysis

`roadrunner_nitro.bifurcation`, also roadrunner_nitro's own, shows how a model's steady states and periodic orbits,
and their stability, change with its parameters: it follows the curve of steady states round folds, and locates and
classifies folds, branch points and Hopf points (where oscillations begin).

```python
from roadrunner_nitro import bifurcation

d = bifurcation.diagram(model, 'k2', (0.1, 2))   # k2 from 0.1 to 2, from the current steady state
print(d)          # the bifurcations found
d.plot('S1')      # steady states of S1: solid stable, dashed unstable
```

It also follows folds and Hopf points in two parameters (`curve`: the boundaries between regions of different
behaviour, with cusp, Bogdanov-Takens and Bautin points on them), the periodic orbits born at a Hopf point or found
by simulation (`cycles`: period and amplitude, folds of cycles, period doublings), their bifurcations in two
parameters (`cycle_curve`), and builds a whole diagram automatically (`explore`). See the
[bifurcation recipes](bifurcation.md) and the [API reference](api/bifurcation.md).

## Bode plots

`RoadRunner.bode` gives the frequency response of a model at its steady state: how strongly, and with what phase
lag, an output (a species or a reaction rate) follows a small sinusoidal change of an input (a parameter or a
boundary species). Exact derivatives; the phase is unwrapped, as Bode plots draw it.

```python
import roadrunner_nitro as rn

lag = rn.RoadRunner(rn.antimony_to_sbml(model))   # the model above: X0 -> S1 ->, a first-order lag
b = lag.bode('k1', 'S1')      # input, output (or a list of outputs); frequency range chosen from the model
b.plot()                      # gain (dB) and phase (degrees) against log frequency
```

See the [Bode plot recipes](bode.md) and the [API reference](api/bode.md).

## Also

- The [C API reference](../capi/), for using the same fitting and bifurcation analysis from C and other languages.
- The user manual (in preparation) explains the methods.
- [Source code and releases](https://github.com/hsauro/libroadrunner_nitro) on GitHub.
