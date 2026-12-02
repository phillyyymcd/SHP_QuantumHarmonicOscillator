import numpy as np


def jackknife(S, B, statistic):
    """Blocked jackknife estimate and error of a statistic.

    The data are split into blocks of B consecutive measurements. The
    statistic is recomputed with each block left out in turn, and the spread
    of these leave-one-block-out values gives the error:

        sigma^2 = (N_blocks - 1) / N_blocks * sum_i (theta_i - theta_bar)^2

    Blocking with B larger than the autocorrelation time accounts for
    correlations between successive sweeps.

    Parameters
    ----------
    S : array_like
        Measurements, one per entry along axis 0 (e.g. shape
        (N_sweeps, N_tau) for stored paths, or (N_sweeps,) for a scalar series).
        If len(S) is not a multiple of B, the first len(S) % B entries are
        discarded.
    B : int
        Block size (number of measurements per block).
    statistic : callable
        Function taking an array like S and returning a number or an array
        (e.g. `correlation`, or `lambda S: gap_statistic(S, n, a)`).

    Returns
    -------
    estimate : float or ndarray
        statistic evaluated on the full (trimmed) data set.
    error : float or ndarray
        Jackknife error, same shape as estimate.

    Raises
    ------
    ValueError
        If there are fewer than 2 blocks.
    """
    S = np.array(S)
    N = len(S)

    remainder = N % B
    if remainder != 0:
        S = S[remainder:]
        N = len(S)

    N_blocks = N // B
    if N_blocks < 2:
        raise ValueError('Need at least 2 blocks.')

    estimates_j = []
    estimate = statistic(S)

    for i in range(N_blocks):
        start = i * B
        end = start + B

        S_leave_out = np.concatenate((S[:start], S[end:]), axis=0)
        estimates_j.append(statistic(S_leave_out))

    estimates_j = np.array(estimates_j)

    mean_j = estimates_j.mean(axis=0)
    var_j = (N_blocks - 1) / N_blocks * np.sum((estimates_j - mean_j)**2, axis=0)
    error_j = np.sqrt(var_j)

    return estimate, error_j
