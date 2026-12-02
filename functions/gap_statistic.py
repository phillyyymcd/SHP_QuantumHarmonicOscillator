import numpy as np


def gap_statistic(S, n, a):
    """Energy gap E_1 - E_0 in physical units from C(0) and C(n).

    Uses C(tau) ~ exp(-(E_1 - E_0) tau), so

        E_1 - E_0 = -ln( C(n a) / C(0) ) / (n a).

    For the harmonic oscillator only one excited state contributes, so any n
    works; for the anharmonic oscillator n should be on the plateau of the
    effective energy. Returns a single number, so it can be passed to
    `jackknife` as `statistic`.

    Parameters
    ----------
    S : array_like, shape (N_sweeps, N_tau)
        Stored paths.
    n : int
        Lattice separation compared with tau = 0 (physical tau = n * a).
    a : float
        Lattice spacing delta_tau.

    Returns
    -------
    float
        E_1 - E_0, or NaN if C(n) / C(0) <= 0.
    """
    S = np.asarray(S)
    x_bar = S.mean()
    C_0 = np.mean(S * S) - x_bar**2
    C_n = np.mean(S * np.roll(S, -n, axis=1)) - x_bar**2
    ratio = C_n / C_0
    return -np.log(ratio) / (n * a) if ratio > 0 else np.nan
