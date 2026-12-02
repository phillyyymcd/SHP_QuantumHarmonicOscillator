"""Lattice potentials (dimensionless units).

Each function here takes the physical parameters and returns a function V(x),
which is what local_action / metropolis_sweep expect as `potential`.
"""


def harmonic(m_tilde, omega_tilde):
    def V(x):
        """Harmonic oscillator potential in dimensionless lattice units.

        V(x) = (1/2) m_tilde omega_tilde^2 x^2

    Parameters
    ----------
    m_tilde : float
        Dimensionless mass.
    omega_tilde : float
        Dimensionless angular frequency.

    Returns
    -------
    V : callable
        Function V(x) for use as `potential` in `local_action` /
        `metropolis_sweep`.
    """
        return 0.5 * m_tilde * omega_tilde**2 * x**2
    return V


def anharmonic(m_tilde, omega_tilde, lam):
    """Anharmonic (quartic) oscillator potential in dimensionless lattice units.

     V(x) = (1/2) m_tilde omega_tilde^2 x^2 + lam m_tilde^2 omega_tilde^3 x^4

    The quartic coefficient follows Westbroek et al.; lam = 0 gives `harmonic`.

    Parameters
    ----------
    m_tilde : float
        Dimensionless mass.
    omega_tilde : float
        Dimensionless angular frequency.
    lam : float
        Dimensionless quartic coupling.

    Returns
    -------
    V : callable
        Function V(x) for use as `potential` in `local_action` /
        `metropolis_sweep`.
    """
    def V(x):
        quadratic = 0.5 * m_tilde * omega_tilde**2 * x**2  # taken from westbroek
        quartic = lam * m_tilde**2 * omega_tilde**3 * x**4
        # quartic = lam * (x**4) * delta_tau**4  # taken from westbroek
        return quadratic + quartic
    return V

def double_well(delta_tau, lam, f2):
    """Double-well potential, written for the dimensionless lattice variable.
        V(x_tilde) = delta_tau * lam * ((delta_tau x_tilde)^2 - f2)^2.

    Parameters
    ----------
    delta_tau : float
        Lattice spacing a.
    lam : float
        Coupling lambda (height of the barrier is lam * f2^2).
    f2 : float
        f^2, the square of the position of the minima.

    Returns
    -------
    V : callable
        Function V(x_tilde) for use as `potential` in `local_action` /
        `metropolis_sweep`.
    """
    def V(x):
        x_phys = delta_tau * x
        return delta_tau * lam * (x_phys**2 - f2)**2
    return V
