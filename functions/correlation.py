import numpy as np


def correlation(S):
    """Connected two-point correlation function C(n) of the lattice paths.

    For each separation n, computes

        C(n) = < x(tau) x(tau + n) > - <x>^2

    averaged over every sweep and every lattice site tau. Periodic boundary
    conditions are used, so tau + n wraps around the lattice.

    Parameters
    ----------
    S : array_like, shape (N_sweeps, N_tau)
        Stored paths: one row per measured sweep, one column per time slice.

    Returns
    -------
    C : ndarray, shape (N_tau,)
        C[n] for n = 0, ..., N_tau - 1. C[0] is the variance of x.

    Raises
    ------
    ValueError
        If S is not two-dimensional.
    """
    S = np.array(S)

    if S.ndim != 2:
        raise ValueError("Expected a 2D array of shape (N_sweeps, N_tau)")

    N_sweeps_local, N_tau_local = S.shape

    C = np.zeros(N_tau_local)

    for n in range(N_tau_local):
        C[n] = np.mean(S * np.roll(S, -n, axis=1)) - S.mean()**2
    return C
