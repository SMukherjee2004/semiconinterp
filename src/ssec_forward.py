"""Reciprocal two-port circuit drawn in thesis Figure 3."""

import numpy as np


TARGETS = ("Rbv", "Cbv", "Rdv", "Ldv", "Cdv", "Rav")
# Chart labels are in ohms, fF, ohms, nH, fF and ohms, respectively.
LOWER_BOUNDS = np.array([1000, 50, 2000, 1, 0.5, 10], dtype=float)
UPPER_BOUNDS = np.array([20000, 200, 25000, 10, 5, 100], dtype=float)
CHANNELS = ("S11", "S21", "S22")
LOG_LOWER = np.log(LOWER_BOUNDS)
LOG_SPAN = np.log(UPPER_BOUNDS) - LOG_LOWER


class Figure3Circuit:
    """Eliminate the internal junction node, then convert admittance to S."""

    def __init__(self, freq_hz):
        self.jw = 2j * np.pi * np.asarray(freq_hz, dtype=float)
        self.lead = 1 / (0.35 + self.jw * 50e-12)
        self.pad = self.jw * 4.5e-15
        self.coupling = self.jw * 5.5e-15

    def _network(self, physical):
        rb, cb_ff, rd, ld_nh, cd_ff, ra = physical
        bulk = 1 / rb
        z_channel = rd + self.jw * ld_nh * 1e-9
        channel = self.jw * cd_ff * 1e-15 + 1 / z_channel
        access = 1 / (ra + 1 / channel)
        shunt = self.coupling + access
        total = self.lead + bulk + shunt

        y11 = self.pad + self.lead * (bulk + shunt) / total
        y22 = self.jw * cb_ff * 1e-15 + bulk * (self.lead + shunt) / total
        y21 = -self.lead * bulk / total
        # S = 2 (I + 50 Y)^(-1) - I for equal real reference impedances.
        d11, d22, d21 = 1 + 50 * y11, 1 + 50 * y22, 50 * y21
        determinant = d11 * d22 - d21**2
        inv = (d22 / determinant, -d21 / determinant, d11 / determinant)
        return bulk, z_channel, channel, access, total, inv

    def spectra(self, physical):
        """Return S11, S21 and S22 in three complex rows, with 50-ohm ports."""
        _, _, _, _, _, (a, b, d) = self._network(physical)
        return np.array([2 * a - 1, 2 * b, 2 * d - 1])

    def features(self, physical):
        """Pack channels in the training pipeline's real/imaginary block order."""
        s = self.spectra(physical)
        return np.stack((s.real, s.imag), axis=1).ravel()

    def log_scaled_features(self, x):
        return self.features(from_log_scaled(x))

    def log_scaled_jacobian(self, x):
        """Analytic feature derivatives with respect to the scaled log coordinates."""
        physical = from_log_scaled(x)
        bulk, z_channel, channel, access, total, (a, b, d) = self._network(physical)
        rb, cb, rd, ld, cd, ra = physical * LOG_SPAN
        d_bulk = np.zeros((len(TARGETS), len(self.jw)), dtype=complex)
        d_bulk[0] = -rb * bulk**2
        d_shunt = np.zeros_like(d_bulk)
        channel_factor = (access / (channel * z_channel))**2
        d_shunt[2] = -rd * channel_factor
        d_shunt[3] = -self.jw * ld * 1e-9 * channel_factor
        d_shunt[4] = self.jw * cd * 1e-15 * (access / channel)**2
        d_shunt[5] = -ra * access**2

        common = (d_bulk + d_shunt) / total**2
        dy11 = self.lead**2 * common
        dy21 = self.lead * (bulk * common - d_bulk / total)
        dy22 = (1 - 2 * bulk / total) * d_bulk + bulk**2 * common
        dy22[1] += self.jw * cb * 1e-15
        # dS = -2 Z0 (I + Z0 Y)^(-1) dY (I + Z0 Y)^(-1).
        ds = -100 * np.stack((
            a**2 * dy11 + 2 * a * b * dy21 + b**2 * dy22,
            a * b * dy11 + (a * d + b**2) * dy21 + b * d * dy22,
            b**2 * dy11 + 2 * b * d * dy21 + d**2 * dy22,
        )).transpose(0, 2, 1)
        return np.stack((ds.real, ds.imag), axis=1).reshape(-1, len(TARGETS))


def from_log_scaled(x):
    """Map unit-interval optimizer coordinates to the physical parameter bounds."""
    return np.exp(LOG_LOWER + LOG_SPAN * x)


def spectral_objective(circuit, observation, basis, residual_scale):
    """Build residual and gradient in raw space or an orthonormal projected space."""
    def residual(x):
        error = circuit.log_scaled_features(x) - observation
        if basis is not None:
            error = error @ basis
        return error / residual_scale

    def jacobian(x):
        gradient = circuit.log_scaled_jacobian(x)
        if basis is not None:
            gradient = basis.T @ gradient
        return gradient / residual_scale

    return residual, jacobian
