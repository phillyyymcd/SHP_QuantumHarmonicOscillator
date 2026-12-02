import warnings

import numpy as np


def integrated_auto_correlation(a, c=5):
    """Integrated autocorrelation time of a Monte Carlo time series.

    Computes the normalised autocorrelation function

        C(L) = < a_i a_{i+L} > / < a_i^2 >     (series mean subtracted)

    and the running sum tau_int(W) = 1/2 + sum_{L=1}^{W} C(L). The window W
    is chosen with Sokal's automatic criterion: the smallest W with
    W >= c * tau_int(W), which stops the sum before it is dominated by noise.

    Parameters
    ----------
    a : array_like, shape (N,)
        Time series of one observable, one entry per sweep.
    c : float, optional
        Sokal window constant. Default 5.

    Returns
    -------
    tau_int : float
        Integrated autocorrelation time, in sweeps.
    W : int
        Summation window used. Equal to N // 2 if the window never closed.
    C : ndarray, shape (N // 2,)
        Normalised autocorrelation function for lags 0 ... N//2 - 1 (C[0] = 1).
    tau_path : ndarray, shape (N // 2 - 1,)
        tau_int(W) for every W = 1 ... N//2 - 1.

    Raises
    ------
    ValueError
        If the series has zero or non-finite variance.

    Warns
    -----
    RuntimeWarning
        If the Sokal criterion is never met; the last value of tau_path is
        returned and is likely an underestimate. Run more sweeps.
    """
    a = np.asarray(a) - np.mean(a) #ensuring series is centered (mean = 0)

    N = len(a)
    var = np.mean(a**2)
    max_lag = N//2

    #C(L) is the correlation between two measurements that are L sweeps apart
    #must be computed one at a time
    C = np.zeros(max_lag)

    if not np.isfinite(var) or var<=0:
        raise ValueError(
            "The series has zero or invalid variance;"
            "autocorrelation time cannot be estimated"
        )
    # a[:N-lag] is the series with the last entry chopped off
    # a[lag:] is the series with the first entry chopped off]
    for lag in range(max_lag):
        C[lag] = np.mean(a[:N-lag]*a[lag:]) / var

    A = np.cumsum(C[1:])

    tau_path = 1/2 + A

    #we will use Sokal's cutoff criterion to ensure that once the error reduces into noise we stop itnegrating
    for W in range(1, len(tau_path) + 1):
        tau_int = tau_path[W-1]
        if W >= c*tau_int:
            return tau_int, W, C, tau_path

    warnings.warn(
        "Sokal window criterion did not close."
        "The autocorrelation estimate may be unreliable;"
        "consider running more sweeps.",
        RuntimeWarning
    )

    #what to return if the window never closed due to not enough sweeps
    return tau_path[-1], max_lag, C, tau_path
