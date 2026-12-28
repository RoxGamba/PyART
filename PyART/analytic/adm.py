"""PN-expanded Hamiltonians in ADM coordinates.

Variables are rescaled: distances are in units of the total mass M, linear
momenta in units of the reduced mass mu, angular momenta in units of M * mu,
with G = c = 1. Hamiltonians are given as (H - M) / mu.
"""

import numpy as np
import sympy as sp

from .expr import _resolve_symbol


def adm_hamiltonian(order=3, p2="p2", np2="np2", u="u", nu="nu"):
    """Nonspinning ADM Hamiltonian in the center-of-mass frame.

    Parameters
    ----------
    order : int, optional
        PN order, from 0 to 4. Default is 3. At 4PN, only the local-in-time
        part is included, for a unit scale s; it contains ``log(u)``.
    p2, np2, u, nu : str or sympy.Symbol, optional
        Symbols for the squared momentum, the squared radial momentum, the
        inverse separation, and the symmetric mass ratio.

    Returns
    -------
    list[sympy.Expr]
        Contributions to (H - M) / mu at each PN order, from
        gr-qc/0005034 with vanishing static ambiguity parameter, and from
        arXiv:1401.4548 at 4PN.
    """
    if order not in range(5):
        raise ValueError("The ADM Hamiltonian is available for PN orders 0 to 4.")
    p2, np2, u, nu = map(_resolve_symbol, (p2, np2, u, nu))
    R, pi2 = sp.Rational, sp.pi**2
    newtonian = p2 / 2 - u
    first = (3 * nu - 1) * p2**2 / 8 - ((3 + nu) * p2 + nu * np2) * u / 2 + u**2 / 2
    second = (
        (1 - 5 * nu + 5 * nu**2) * p2**3 / 16
        + (
            (5 - 20 * nu - 3 * nu**2) * p2**2
            - 2 * nu**2 * np2 * p2
            - 3 * nu**2 * np2**2
        )
        * u
        / 8
        + ((5 + 8 * nu) * p2 + 3 * nu * np2) * u**2 / 2
        - (1 + 3 * nu) * u**3 / 4
    )
    third = (
        (-5 + 35 * nu - 70 * nu**2 + 35 * nu**3) * p2**4 / 128
        + (
            (-7 + 42 * nu - 53 * nu**2 - 5 * nu**3) * p2**3
            + (2 - 3 * nu) * nu**2 * np2 * p2**2
            + 3 * (1 - nu) * nu**2 * np2**2 * p2
            - 5 * nu**3 * np2**3
        )
        * u
        / 16
        + (
            (-27 + 136 * nu + 109 * nu**2) * p2**2 / 16
            + (17 + 30 * nu) * nu * np2 * p2 / 16
            + (5 + 43 * nu) * nu * np2**2 / 12
        )
        * u**2
        + (
            (-R(25, 8) + (pi2 / 64 - R(335, 48)) * nu - R(23, 8) * nu**2) * p2
            + (-R(85, 16) - 3 * pi2 / 64 - R(7, 4) * nu) * nu * np2
        )
        * u**3
        + (R(1, 8) + (R(109, 12) - R(21, 32) * pi2) * nu) * u**4
    )
    # Local part of the 4PN Hamiltonian, by power of u and of nu
    n2 = np2
    kinetic = R(7, 256) - R(63, 256) * nu + R(189, 256) * nu**2
    kinetic += -R(105, 128) * nu**3 + R(63, 256) * nu**4
    fourth = kinetic * p2**5
    fourth += u * (
        R(45, 128) * p2**4
        - R(45, 16) * p2**4 * nu
        + (R(423, 64) * p2**4 - R(3, 32) * n2 * p2**3 - R(9, 64) * n2**2 * p2**2)
        * nu**2
        + (
            -R(1013, 256) * p2**4
            + R(23, 64) * n2 * p2**3
            + R(69, 128) * n2**2 * p2**2
            - R(5, 64) * n2**3 * p2
            + R(35, 256) * n2**4
        )
        * nu**3
        + (
            -R(35, 128) * p2**4
            - R(5, 32) * n2 * p2**3
            - R(9, 64) * n2**2 * p2**2
            - R(5, 32) * n2**3 * p2
            - R(35, 128) * n2**4
        )
        * nu**4
    )
    fourth += u**2 * (
        R(13, 8) * p2**3
        + (
            -R(791, 64) * p2**3
            + R(49, 16) * n2 * p2**2
            - R(889, 192) * n2**2 * p2
            + R(369, 160) * n2**3
        )
        * nu
        + (
            R(4857, 256) * p2**3
            - R(545, 64) * n2 * p2**2
            + R(9475, 768) * n2**2 * p2
            - R(1151, 128) * n2**3
        )
        * nu**2
        + (
            R(2335, 256) * p2**3
            + R(1135, 256) * n2 * p2**2
            - R(1649, 768) * n2**2 * p2
            + R(10353, 1280) * n2**3
        )
        * nu**3
    )
    fourth += u**3 * (
        R(105, 32) * p2**2
        + (
            (R(2749, 8192) * pi2 - R(589189, 19200)) * p2**2
            + (R(63347, 1600) - R(1059, 1024) * pi2) * n2 * p2
            + (R(375, 8192) * pi2 - R(23533, 1280)) * n2**2
        )
        * nu
        + (
            (R(18491, 16384) * pi2 - R(1189789, 28800)) * p2**2
            + (-R(127, 3) - R(4035, 2048) * pi2) * n2 * p2
            + (R(57563, 1920) - R(38655, 16384) * pi2) * n2**2
        )
        * nu**2
        + (-R(553, 128) * p2**2 - R(225, 64) * n2 * p2 - R(381, 128) * n2**2) * nu**3
    )
    fourth += u**4 * (
        R(105, 32) * p2
        + (
            (R(185761, 19200) - R(21837, 8192) * pi2) * p2
            + (R(3401779, 57600) - R(28691, 24576) * pi2) * n2
        )
        * nu
        + (
            (R(672811, 19200) - R(158177, 49152) * pi2) * p2
            + (R(110099, 49152) * pi2 - R(21827, 3840)) * n2
        )
        * nu**2
    )
    fourth += u**5 * (
        -R(1, 16)
        + (R(6237, 1024) * pi2 - R(169199, 2400)) * nu
        + (R(7403, 3072) * pi2 - R(1256, 45)) * nu**2
    )
    # F(r, p) ln(r / s), with F = 2 / 5 of the Newtonian squared d^3 I_ij / dt^3
    fourth += -R(16, 15) * nu * u**4 * (12 * p2 - 11 * n2) * sp.log(u)
    return [newtonian, first, second, third, fourth][: order + 1]


def H_ADM(r, pr, L, chi1, chi2, nu, pn=2):
    """
    ADM Hamiltonian
    Eq C1 from https://arxiv.org/pdf/2209.00611

    At 2PN, the coordinates are those of the reference. They differ from the ones
    of :func:`adm_hamiltonian` by a canonical transformation (the two agree
    through 1PN, and gauge-invariant quantities agree through 2PN), so that the
    two functions should not be mixed at that order.

    Parameters
    ----------
    r : float
        Radial coordinate.
    pr : float
        Radial momentum.
    L : float
        Angular momentum.
    chi1 : float
        Dimensionless spin of body 1.
    chi2 : float
        Dimensionless spin of body 2.
    nu : float
        Symmetric mass ratio. Default is 0.25.
    pn : int, optional
        Post-Newtonian order (0, 1, or 2). Default is 2.

    Returns
    -------
    H : float
        ADM Hamiltonian at given PN order.
    """

    u = 1 / r
    u2 = u * u
    u3 = u2 * u
    u4 = u3 * u

    dm = np.sqrt(1 - 4 * nu)
    m1 = (1 + dm) / 2
    m2 = 1 - m1

    H_0 = 0.5 * pr**2 - u + 0.5 * L**2 * u2
    H_1 = (
        0.5 * u2
        - pr**2 * (nu + 3 / 2) * u
        + +(pr**4) * (3 * nu / 8 - 1.0 / 8)
        + +(L**2) * (-nu / 2 * u3 - 3.0 / 2 * u3 + pr**2 * (3 * nu / 4 - 1.0 / 4) * u2)
        + L**4 * (3.0 * nu / 8 * u4 - 1.0 / 8 * u4)
    )

    H_2 = (
        -nu / 4 * u3
        - 0.5 * u3
        + pr**2 * (9 * nu / 2 * u2 + 9 / 4 * u2)
        + +(pr**4) * (-nu * nu - 5 * nu / 2 + 5 / 8) * u
        + pr**6 * (5 * nu * nu / 16 - 5 * nu / 16 + 1.0 / 16)
        + +(L**2)
        * (
            (3 * nu + 11 / 4) * u4
            + pr**2 * (-nu * nu - 9 * nu / 2 + 5 / 4) * u3
            + pr**4 * (15 * nu * nu / 16 - 15 * nu / 16 + 3.0 / 16) * u2
        )
        + +(L**4)
        * (
            (-3 * nu * nu / 8 - 2 * nu + 5 / 8) * u4 * u
            + pr**2 * (15 * nu * nu / 16 - 15 * nu / 16 + 3.0 / 16) * u4
        )
        + L**6 * (5 * nu * nu / 16 - 5 * nu / 16 + 1.0 / 16) * u3 * u3
    )

    # Add spin part of Hamiltonian

    H_S_LO = L * (u3) * (1.5 * nu * (chi1 + chi2) + 2 * (m1**2 * chi1 + m2**2 * chi2))

    if pn == 0:
        return H_0
    elif pn == 1:
        return H_0 + H_1
    elif pn == 2:
        return H_0 + H_1 + H_2 + H_S_LO
    else:
        raise ValueError("PN order not available, max is 2")
