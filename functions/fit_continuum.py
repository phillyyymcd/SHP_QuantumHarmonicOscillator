import numpy as np


def fit_continuum(a, y, y_err, order=1):
    """Weighted polynomial extrapolation in a^2 to the continuum limit a -> 0.

    Fits

        y(a) = y_cont + c_1 a^2            (order=1)
        y(a) = y_cont + c_1 a^2 + c_2 a^4  (order=2)

    with weights 1 / y_err, and reads off the intercept y_cont.

    Parameters
    ----------
    a : array_like
        Lattice spacings.
    y : array_like
        Measured quantity at each lattice spacing.
    y_err : array_like
        One-sigma error on each y.
    order : int, optional
        Highest power of a^2 in the fit. Default 1.

    Returns
    -------
    y_cont : float
        Continuum-limit value (the intercept at a = 0).
    y_cont_err : float
        Fit error on y_cont.
    coef : ndarray
        All fit coefficients in np.polyfit order (highest power of a^2 first),
        so coef[-1] == y_cont.
    cov : ndarray
        Unscaled covariance matrix of coef.
    chi2_dof : float
        Chi-squared per degree of freedom; NaN if there are no degrees of
        freedom (number of points <= order + 1).
    """
    a, y, y_err = np.asarray(a), np.asarray(y), np.asarray(y_err)
    x = a**2

    coef, cov = np.polyfit(x, y, order, w=1/y_err, cov="unscaled")

    dof = len(y) - (order + 1)
    chi2 = np.sum(((y - np.polyval(coef, x)) / y_err)**2)
    chi2_dof = chi2 / dof if dof > 0 else np.nan

    return coef[-1], np.sqrt(cov[-1, -1]), coef, cov, chi2_dof
