import numpy as np

from .correlation import correlation


def energy_gap(data, n_max):
    """Effective energy gap from neighbouring values of the correlator.

    Uses C(n) ~ exp(-(E_1 - E_0) n a), so for each n

        a (E_1 - E_0)_eff(n) = -ln( C(n+1) / C(n) ).

    The result is in lattice units (multiply by 1/a for physical units).
    A plateau in n shows where the first excited state dominates.

    Parameters
    ----------
    data : array_like, shape (N_sweeps, N_tau)
        Stored paths, passed straight to `correlation`.
    n_max : int
        Number of correlator values to use, C(0) ... C(n_max - 1).

    Returns
    -------
    gap : ndarray, shape (n_max - 1,)
        Effective gap for n = 0, ..., n_max - 2. Entries where
        C(n+1)/C(n) <= 0 (the correlator has fallen into noise) are NaN.
    """
    c = correlation(data)[:n_max]
    ratio = c[1:] / c[:-1]
    return -np.log(np.where(ratio > 0, ratio, np.nan))
