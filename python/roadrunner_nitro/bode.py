"""Bode plots: the frequency response of a model at its steady state (RoadRunner.bode).

A small sinusoidal input u(t) = u0 + a sin(w t) on a parameter or boundary species makes each output oscillate,
once transients have died away, at the same frequency with amplitude |H(iw)| a, shifted in phase by arg H(iw).
H(iw) = (iwI - J)^-1 b is the transfer function of the system linearised at the steady state (J the Jacobian,
b the derivative of the rates of change with respect to the input); for a reaction rate as output,
H = dv/du + E (iwI - J)^-1 b. Derivatives are exact (no finite differences). A Bode plot describes the response
about a stable steady state; at an unstable one the transfer function still exists, but there is nothing to
oscillate about, and RoadRunner.bode warns.
"""
import numpy as np


class Bode:
    """Bode data of one input and one or more outputs.

    frequency: angular frequency (rad per time unit), or in Hz (cycles per time unit) when made with hz=True.
    magnitude, magnitude_db, phase: one row per output (index with an output id: b.magnitude_db_of('S1')).
    phase: degrees, unwrapped (continuous along the frequencies; the lowest frequency's in (-180, 180]).
    unstable: eigenvalues of the Jacobian with positive real part at the steady state (0: stable).
    """

    def __init__(self, d):
        self.input = d['input']
        self.outputs = list(d['outputs'])
        self.frequency = np.asarray(d['frequency'])
        self.hz = bool(d['hz'])
        self.magnitude = np.asarray(d['magnitude'])
        self.magnitude_db = np.asarray(d['magnitude_db'])
        self.phase = np.asarray(d['phase'])
        self.unstable = int(d['unstable'])

    def _row(self, output):
        if output is None:
            if len(self.outputs) != 1:
                raise ValueError('several outputs: name one of %s' % self.outputs)
            return 0
        try:
            return self.outputs.index(output)
        except ValueError:
            raise ValueError("'%s' is not an output of this Bode plot (%s)" % (output, self.outputs)) from None

    def magnitude_of(self, output=None):
        return self.magnitude[self._row(output)]

    def magnitude_db_of(self, output=None):
        return self.magnitude_db[self._row(output)]

    def phase_of(self, output=None):
        return self.phase[self._row(output)]

    def to_table(self):
        """Rows of (frequency, magnitude in dB, phase) per output, as a dict output -> n x 3 array."""
        return {o: np.column_stack([self.frequency, self.magnitude_db[k], self.phase[k]]) for k, o in enumerate(self.outputs)}

    def plot(self, outputs=None, axes=None, show=None, db=True, title=None):
        """The two Bode panels, gain (dB) and phase (degrees) against log frequency, for the given outputs (default
        all); returns the two matplotlib Axes. axes: an existing pair to draw into."""
        import matplotlib.pyplot as plt
        outs = self.outputs if outputs is None else ([outputs] if isinstance(outputs, str) else list(outputs))
        if axes is None:
            _, axes = plt.subplots(2, 1, sharex=True, figsize=(6.4, 6.0))
        gain, ph = axes
        for o in outs:
            k = self._row(o)
            gain.semilogx(self.frequency, self.magnitude_db[k] if db else self.magnitude[k], label=o)
            ph.semilogx(self.frequency, self.phase[k], label=o)
        gain.set_ylabel('gain (dB)' if db else 'gain')
        ph.set_ylabel('phase (degrees)')
        ph.set_xlabel('frequency (Hz)' if self.hz else 'frequency (rad / time)')
        for a in axes:
            a.grid(True, which='both', alpha=0.3)
        if len(outs) > 1:
            gain.legend()
        gain.set_title(title if title is not None else 'Bode plot: input %s' % self.input)
        if show:
            plt.show()
        return axes

    def __repr__(self):
        return 'Bode(input=%r, outputs=%r, %d frequencies %.3g..%.3g %s%s)' % (
            self.input, self.outputs, len(self.frequency), self.frequency[0], self.frequency[-1],
            'Hz' if self.hz else 'rad/time', ', UNSTABLE steady state' if self.unstable else '')
