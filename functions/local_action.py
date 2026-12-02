def local_action(path, tau, x, m_tilde, potential):
    """Part of the lattice action that depends on the value at site tau.

    Returns the terms of the dimensionless action that change when site tau
    is given value x: the two kinetic links to its neighbours plus the
    potential at that site,

        S_loc = (m_tilde / 2) [ (x - x_{tau-1})^2 + (x_{tau+1} - x)^2 ] + V(x).

    Neighbours wrap around (periodic boundary conditions). The difference of
    two calls with different x is the Delta S needed by the Metropolis step.

    Parameters
    ----------
    path : ndarray, shape (N_tau,)
        Current path on the time lattice. Not modified.
    tau : int
        Index of the lattice site.
    x : float
        Trial value of the path at site tau.
    m_tilde : float
        Dimensionless mass.
    potential : callable
        V(x), the dimensionless lattice potential, e.g. from
        `functions.potentials.harmonic(...)`.

    Returns
    -------
    float
        Local action at site tau with value x.
    """
    N_tau = len(path)

    # Every site needs two neighbours but the array only has indicies from
    # 0 to N_tau-1, so the two ends would run off the array
    # the %N wraps the values around so the periodic boundary conditions are satisfied
    left = path[(tau - 1) % N_tau]
    right = path[(tau + 1) % N_tau]

    kinetic = (m_tilde / 2
               * ((x - left)**2 + (right - x)**2))

    return kinetic + potential(x)
