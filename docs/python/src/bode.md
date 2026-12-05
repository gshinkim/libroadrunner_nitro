# Bode plot recipes

`RoadRunner.bode` computes the frequency response of a model at its steady state: how much, and with what delay, an
output (a species concentration or a reaction rate) follows a small sinusoidal change of an input (a parameter or a
boundary species). Each recipe runs as it stands, in order; they are tested automatically (`tests/test_recipes.py`),
so the code here works with the current release. Plots need matplotlib.

- [1. A first Bode plot: a first-order lag](#1-a-first-bode-plot-a-first-order-lag)
- [2. Reading the numbers: the corner frequency](#2-reading-the-numbers-the-corner-frequency)
- [3. A second-order system: resonance](#3-a-second-order-system-resonance)
- [4. Reaction rates as outputs](#4-reaction-rates-as-outputs)
- [5. Frequency range and units](#5-frequency-range-and-units)
- [6. Checking a Bode plot against a simulation](#6-checking-a-bode-plot-against-a-simulation)

How it works: the model is taken to its steady state (and left there) and linearised: for small deviations
x' = J x + b u, with J the Jacobian and b the derivative of the rates of change with respect to the input u. The
transfer function to a species is H(iw) = (iwI - J)^-1 b, to a reaction rate H = dv/du + E (iwI - J)^-1 b (E the
elasticities). A sinusoidal input u = u0 + a sin(w t) then makes the output oscillate, once transients have died
away, as y0 + |H(iw)| a sin(w t + arg H(iw)). The derivatives are exact (no finite differences). The gain is
reported as |H| and in decibels (20 log10 |H|), the phase in degrees, unwrapped along the frequencies so it is
continuous (a third-order system falls to -270, not back to +90). A Bode plot describes small oscillations about a
stable steady state; at an unstable one the function warns.

## 1. A first Bode plot: a first-order lag

S1 is made at rate k0 X and removed at rate k1 S1. The input is k0, the output S1.

```python
import roadrunner_nitro as rn

lag = rn.RoadRunner(rn.antimony_to_sbml('''
    J0: $X -> S1; k0*X
    J1: S1 -> ; k1*S1
    X = 2; k0 = 0.5; k1 = 0.3; S1 = 1
'''))
b = lag.bode('k0', 'S1')
b.plot()
```

Flat gain at low frequency, a corner near w = k1, then a fall of 20 dB per decade; the phase goes from 0 to -90
degrees. The frequency range was chosen from the model: two decades either side of its time scale (1 / k1).

## 2. Reading the numbers: the corner frequency

The data are arrays: `frequency`, and per output `magnitude`, `magnitude_db` and `phase`. For a first-order lag
the transfer function is X / (iw + k1): at w = k1 the gain is 3 dB below its low-frequency value and the phase is
-45 degrees.

```python
import numpy as np

b = lag.bode('k0', 'S1', fmin=0.3, fmax=0.3 * 100, points=3)   # 0.3, 3 and 30
print(b.frequency)
print(b.magnitude_db_of('S1'))      # 20 log10 |X / (iw + k1)|
print(b.phase_of('S1'))             # -45 at w = 0.3, then towards -90
low = 20 * np.log10(2 / 0.3)        # the gain at w -> 0
print(round(low - b.magnitude_db_of('S1')[0], 3))   # 3.01 dB down at the corner
```

## 3. A second-order system: resonance

The classic mass-spring-damper, x'' + 2 z wn x' + wn^2 x = u, written as two equations (x1 = x', x2 = x). With a
small damping ratio z the gain peaks near the natural frequency wn, and the phase falls from 0 to -180, through
-90 at wn.

```python
spring = rn.RoadRunner(rn.antimony_to_sbml('''
    R1: -> x1; u - 2*z*wn*x1 - wn^2*x2
    R2: -> x2; x1
    u = 1; z = 0.1; wn = 2; x1 = 0; x2 = 0
'''))
b = spring.bode('u', 'x2', fmin=0.02, fmax=200, points=400)
k = b.magnitude_of('x2').argmax()
print('peak at w =', round(b.frequency[k], 2), 'gain', round(b.magnitude_db_of('x2')[k], 1), 'dB')
b.plot()
```

Lower the damping (`spring.setValue('z', 0.02)`) and the peak grows; at z above 0.707 it disappears.

## 4. Reaction rates as outputs

Outputs can be reaction rates as well as concentrations, several at once. In the lag, J1 = k1 S1 follows S1, while
J0 = k0 X responds to k0 directly, with no lag at all.

```python
b = lag.bode('k0', ['S1', 'J1', 'J0'])
print(b.outputs)
print(b.phase[:, -1])     # at the highest frequency: S1 and J1 near -90, J0 at 0
b.plot()
```

## 5. Frequency range and units

`fmin` and `fmax` set the range, `points` the number of frequencies (spaced logarithmically, 200 by default).
Frequencies are angular (radians per time unit) unless `hz=True`, which uses cycles per time unit for the range and
the results alike.

```python
b = lag.bode('k0', 'S1', fmin=0.001, fmax=10, points=50, hz=True)
print(b.frequency[0], b.frequency[-1], b.hz)
table = b.to_table()['S1']      # columns: frequency, gain (dB), phase
print(table.shape)
```

## 6. Checking a Bode plot against a simulation

A good classroom check: drive the input sinusoidally in a simulation and measure how much the output oscillates.
After the transient the amplitude is |H(iw)| times the input's, as the Bode plot predicts.

```python
w, a = 0.6, 0.05                                   # frequency and amplitude of the input
driven = rn.RoadRunner(rn.antimony_to_sbml('''
    J0: $X -> S1; k0*X
    J1: S1 -> ; k1*S1
    X = 2; k1 = 0.3; S1 = 1
    k0 := 0.5 + a*sin(w*time)
    a = %g; w = %g
''' % (a, w)))
r = driven.simulate(0, 200, 4001, ['time', 'S1'])
late = r[r[:, 0] > 120, 1]                          # after the transient
measured = float(late.max() - late.min()) / 2
predicted = float(lag.bode('k0', 'S1', fmin=w, fmax=10 * w, points=2).magnitude_of('S1')[0]) * a
print(round(measured, 4), round(predicted, 4))
```
