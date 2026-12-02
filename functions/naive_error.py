import numpy as np


def naive_error(a):
    """Standard error of the mean, assuming uncorrelated samples.

        sigma = s / sqrt(N),   s = sample standard deviation (ddof=1)

    For Monte Carlo data this underestimates the true error by about
    sqrt(2 tau_int); see `integrated_auto_correlation`.

    Parameters
    ----------
    a : array_like, shape (N,)
        Samples.

    Returns
    -------
    float
        Naive error on the mean of a.
    """
    
    a = np.asarray(a)
    return a.std(ddof=1)/np.sqrt(len(a))
