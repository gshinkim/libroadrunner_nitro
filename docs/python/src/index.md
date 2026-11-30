# Model fitting in Python

`roadrunner_nitro.fit` fits SBML models to data: exact gradients, local and global optimizers, confidence
intervals from the Fisher information, profile likelihood and the bootstrap, and prediction bands. It is
roadrunner_nitro's own module; the rest of the Python API is libroadrunner's, and
[libroadrunner's documentation](https://libroadrunner.readthedocs.io/en/latest/) applies to it.

```python
from roadrunner_nitro import fit

r = fit.fit_model(model, {'time': t, 'S1': s1}, ['k1', 'k2'])
print(r)          # values, 95% intervals, fit statistics
r.plot()          # data and fitted curves
```

## Where to start

- **[Recipes](recipes.md)**: short, tested examples for common tasks, from a first time-course fit to profile
  likelihood, the bootstrap and prediction bands. Start here.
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
- **Errors:** a failed simulation raises `RuntimeError`; bad input raises `ValueError`.
- **Reproducible:** the same seed gives the same result, to the last bit, whatever the number of threads.

## Also

- The [C API reference](../capi/), for using the same fitting from C and other languages.
- The user manual (in preparation) explains the methods.
- [Source code and releases](https://github.com/hsauro/libroadrunner_nitro) on GitHub.
