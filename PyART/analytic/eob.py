r"""Algorithmic construction of nonspinning EOB models from PN results.

The class :class:`EOB` maps a PN-expanded ADM Hamiltonian to an effective
one-body Hamiltonian, and factorizes waveform modes accordingly. The mapping
follows Buonanno and Damour (https://arxiv.org/abs/gr-qc/9811091) and Damour,
Jaranowski and Schaefer (https://arxiv.org/abs/gr-qc/0005034).

Variables are rescaled: distances are in units of the total mass M, linear
momenta in units of the reduced mass mu, angular momenta in units of M * mu,
with G = c = 1.
"""

import warnings
from fractions import Fraction
from functools import cached_property
from math import comb, factorial

import sympy as sp

from .expr import AnalyticExpression, _resolve_symbol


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
    p2, np2, u, nu = (
        sp.Symbol(s) if isinstance(s, str) else s for s in (p2, np2, u, nu)
    )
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


def _multiply(a, b, n):
    """Product of two series in e and exp(i E), through order e^n.

    Series are ``{(power of e, power of exp(i E)): coefficient}`` dictionaries.
    """
    out = {}
    for (i, p), c in a.items():
        for (j, q), d in b.items():
            if i + j <= n:
                out[i + j, p + q] = out.get((i + j, p + q), 0) + c * d
    return out


def _sum_powers(a, coefficients, n):
    """Series of sum_k c_k a^k, where a is of order e."""
    out, power = {}, {(0, 0): Fraction(1)}
    for c in coefficients:
        for key, value in power.items():
            out[key] = out.get(key, 0) + c * value
        power = _multiply(power, a, n)
    return out


def _harmonic(a, p, n):
    """Coefficients of e^0, ..., e^n in the harmonic p of a series."""
    return [a.get((i, p), Fraction(0)) for i in range(n + 1)]


def nonlocal_coefficients(nu="nu", max_power=6):
    r"""Contribution of the 4PN nonlocal-in-time Hamiltonian to the potentials.

    The nonlocal Hamiltonian cannot be mapped with a canonical transformation.
    Following arXiv:1502.07245, its average over a Newtonian orbit,

    .. math::

        \frac{4 \nu}{5} \sum_{p > 0} (p n)^6 |I_p|^2
        \left[\ln(2 p n s) + \gamma_E\right],

    with :math:`n` the mean motion and :math:`I_p` the harmonics of the
    quadrupole moment, is matched to that of the corrections to A, D and Q, as a
    series in the eccentricity. The scale s is set to one, as in
    :func:`adm_hamiltonian`. The result holds for bound orbits only.

    Parameters
    ----------
    nu : str or sympy.Symbol, optional
        Symmetric mass ratio.
    max_power : int, optional
        Highest power of p_r in Q: an even number, at least 4. The result is
        accurate through the same power of the eccentricity. Default is 6, as
        in the reference.

    Returns
    -------
    dict[str, sympy.Expr]
        Corrections to :attr:`EOB.coefficients`.
    """
    if max_power < 4 or max_power % 2:
        raise ValueError("The highest power of p_r must be even, and at least 4.")
    nu = sp.Symbol(nu) if isinstance(nu, str) else nu
    n, half = max_power, Fraction(1, 2)

    # Newtonian ellipse with a = 1 and eccentric anomaly E. The mean anomaly is
    # E - e sin(E), with dl = r dE, and i sin(E) is used to have real numbers
    e_cos = {(1, 1): half, (1, -1): half}
    i_sin = {(0, 1): half, (0, -1): -half}
    sin2 = {key: -c for key, c in _multiply(i_sin, i_sin, n).items()}
    r = {(0, 0): Fraction(1), (1, 1): -half, (1, -1): -half}
    log_r = _sum_powers(e_cos, [0] + [Fraction(-1, k) for k in range(1, n + 1)], n)

    def average(k, log=False):
        """Average of p_r^(2 k) u^(5 - k), with p_r = e sin(E) / r."""
        power = k + 4  # of 1 / r, including dl = r dE
        binomials = [comb(power + i - 1, i) for i in range(n + 1)]
        integrand = _sum_powers(e_cos, binomials, n)
        for _ in range(k):
            integrand = _multiply(integrand, sin2, n)
        if log:
            integrand = _multiply(integrand, log_r, n)
        return ([Fraction(0)] * (2 * k) + _harmonic(integrand, 0, n))[: n + 1]

    averages = [average(k) for k in range(n // 2 + 1)]

    def match(series):
        """Combination of the averages that is equal to a series in e^2."""
        out = []
        for k, basis in enumerate(averages):
            out.append(series[2 * k] / basis[2 * k])
            series = [a - out[-1] * b for a, b in zip(series, basis)]
        return out

    # Harmonics of the quadrupole, x = cos(E) - e and y = sqrt(1 - e^2) sin(E)
    x = {(0, 1): half, (0, -1): half, (1, 0): Fraction(-1)}
    one_minus_e2 = {(0, 0): Fraction(1), (2, 0): Fraction(-1)}
    xx, xy = _multiply(x, x, n), _multiply(x, i_sin, n)
    yy, rr = _multiply(sin2, one_minus_e2, n), _multiply(r, r, n)
    power_spectrum = {}
    for p in range(1, n // 2 + 3):  # the others are of higher order
        phase = {(1, 1): half * p, (1, -1): -half * p}
        weight = _sum_powers(
            phase, [Fraction(1, factorial(k)) for k in range(n + 1)], n
        )
        weight = _multiply(weight, r, n)
        squares = []
        for component in (xx, yy, xy, rr):
            harmonic = _harmonic(_multiply(component, weight, n), p, n)
            harmonic = {(i, 0): c for i, c in enumerate(harmonic) if c}
            squares.append(_multiply(harmonic, harmonic, n))
        squares[2] = _multiply(squares[2], one_minus_e2, n)
        xx2, yy2, xy2, rr2 = (_harmonic(square, 0, n) for square in squares)
        power_spectrum[p] = [
            p**6 * (a + b + 2 * c - d / 3) for a, b, c, d in zip(xx2, yy2, xy2, rr2)
        ]

    def total(weights):
        """Sum over harmonics, times 8 / 5 as H_eff is half of the corrections."""
        return [
            Fraction(8, 5) * sum(weights[p] * s[i] for p, s in power_spectrum.items())
            for i in range(n + 1)
        ]

    # ln(n) = -3/2 ln(a) fixes the logarithms, which only appear in A and D
    unit = dict.fromkeys(power_spectrum, 1)
    logs = [-Fraction(3, 2) * c for c in match(total(unit))]
    assert not any(logs[2:])
    from_logs = [
        -logs[0] * a - logs[1] * d for a, d in zip(average(0, True), average(1, True))
    ]
    pieces = [(sp.Integer(1), match(from_logs)), (sp.EulerGamma, match(total(unit)))]
    exponents = {p: sp.factorint(2 * p) for p in power_spectrum}
    for prime in sorted(set().union(*exponents.values())):
        weights = {p: factors.get(prime, 0) for p, factors in exponents.items()}
        pieces.append((sp.log(prime), match(total(weights))))

    def rational(c):
        return sp.Rational(c.numerator, c.denominator)

    values = [
        nu * sp.Add(*[rational(c[k]) * constant for constant, c in pieces])
        for k in range(n // 2 + 1)
    ]
    # The matching gives the expansion of 1 / D, and logarithms of r = 1 / u
    out = {
        "a5": values[0],
        "a5_log": -rational(logs[0]) * nu,
        "d4": -values[1],
        "d4_log": rational(logs[1]) * nu,
    }
    out.update({f"q_{2 * k}_{5 - k}": values[k] for k in range(2, n // 2 + 1)})
    return out


# In the canonical transformation, the series in 1/c^2 are lists of coefficients
# that belong to a polynomial ring in all the unknowns. This is much faster than
# working with symbolic expressions.


def _mul(a, b):
    """Product of two PN series of the same length."""
    return [sum(a[i] * b[k - i] for i in range(k + 1)) for k in range(len(a))]


def _pow(a, exponent):
    """Power of a PN series that starts with 1 (J.C.P. Miller's recurrence)."""
    out = [a[0]]
    for k in range(1, len(a)):
        out.append(
            sum(
                a[i]
                * out[k - i]
                * sp.QQ.from_sympy(sp.Rational(exponent * i - k + i, k))
                for i in range(1, k + 1)
            )
        )
    return out


def _shift(a, n=1):
    """Multiply a PN series by 1/c^(2 n), keeping its length."""
    return ([a[0] * 0] * n + a)[: len(a)]


# ---------------------------------------------------------------------------
# Factors of the circular waveform modes, arXiv:0811.2069:
# h_lm = newtonian * source * tail * residual, with residual = f_lm e^(i delta_lm)
# ---------------------------------------------------------------------------
FACTORS = ("newtonian", "source", "tail")


def effective_energy(energy, nu):
    r"""Effective energy per unit reduced mass, from the EOB energy map.

    Parameters
    ----------
    energy : object
        Binding energy :math:`E - M` in units of the total mass, i.e. including
        the overall factor :math:`\nu`.
    nu : object
        Symmetric mass ratio.

    Returns
    -------
    object
        :math:`1 + \hat E + \nu \hat E^2 / 2`, with
        :math:`\hat E = (E - M)/\mu`.
    """
    e_hat = energy / nu
    return 1 + e_hat + nu * e_hat**2 / 2


def tail_factor(ell, emm, omega, energy=1, r0=2 / sp.sqrt(sp.E)):
    r"""Tail factor :math:`T_{\ell m}`, Eq. (19) of arXiv:0811.2069.

    Parameters
    ----------
    ell, emm : int
        Mode indices.
    omega : object
        Orbital frequency in units of the total mass.
    energy : object, optional
        Total energy of the system in units of the total mass. Default is 1.
    r0 : object, optional
        Scale entering the phase. Default is :math:`2/\sqrt{e}`; the original
        paper uses 2.

    Returns
    -------
    sympy.Expr
        Unexpanded, complex tail factor.
    """
    k = emm * sp.sympify(omega)
    khat = k * sp.sympify(energy)
    return (
        sp.gamma(ell + 1 - 2 * sp.I * khat)
        / sp.factorial(ell)
        * sp.exp(sp.pi * khat)
        * sp.exp(2 * sp.I * khat * sp.log(2 * k * r0))
    )


def tail_factor_squared(ell, emm, omega, energy=1):
    r"""Squared modulus of the tail factor, :math:`|T_{\ell m}|^2`.

    Unlike the modulus of :func:`tail_factor`, it contains elementary
    functions only.

    Parameters
    ----------
    ell, emm : int
        Mode indices.
    omega : object
        Orbital frequency in units of the total mass.
    energy : object, optional
        Total energy of the system in units of the total mass. Default is 1.

    Returns
    -------
    sympy.Expr
        Unexpanded squared modulus.
    """
    khat = emm * sp.sympify(omega) * sp.sympify(energy)
    z = 4 * sp.pi * khat
    product = sp.prod([s**2 + 4 * khat**2 for s in range(1, ell + 1)])
    return product * z / (1 - sp.exp(-z)) / sp.factorial(ell) ** 2


def newtonian_prefactor(ell, emm, x="x", nu="nu", delta="delta", include_delta=True):
    r"""Leading-order nonspinning mode, in the phase convention of PNPedia.

    Parameters
    ----------
    ell, emm : int
        Mode indices.
    x, nu, delta : str or sympy.Symbol, optional
        Frequency variable, symmetric mass ratio, and mass difference
        :math:`(m_1 - m_2) / M`.
    include_delta : bool, optional
        If False, leave out the factor ``delta`` that appears when ``emm`` is
        odd. This is useful with spins, as spin terms do not vanish for equal
        masses. Default is True.

    Returns
    -------
    AnalyticExpression
        Newtonian prefactor, without the phase factor :math:`e^{-i m \psi}`.
    """
    _check_mode(ell, emm)
    x, nu, delta = (sp.Symbol(s) if isinstance(s, str) else s for s in (x, nu, delta))
    parity = (ell + emm) % 2
    n = ell + parity

    # X_1^(n - 1) + (-1)^n X_2^(n - 1), using delta^2 = 1 - 4 nu
    d = sp.Dummy("d")
    masses = sp.expand(((1 + d) / 2) ** (n - 1) + (-1) ** n * ((1 - d) / 2) ** (n - 1))
    masses = sum(
        c * (1 - 4 * nu) ** (k // 2) * (d if k % 2 else 1)
        for (k,), c in sp.Poly(masses, d).terms()
    )
    masses = sp.factor(sp.expand(masses.subs(d, delta if include_delta else 1)))

    double_factorial = sp.factorial2(2 * ell + 1)
    if parity == 0:
        number = (8 * sp.pi / double_factorial) * sp.sqrt(
            sp.Rational((ell + 1) * (ell + 2), ell * (ell - 1))
        )
    else:
        number = (-16 * sp.pi * sp.I / double_factorial) * sp.sqrt(
            sp.Rational(
                (2 * ell + 1) * (ell + 2) * (ell**2 - emm**2),
                (2 * ell - 1) * (ell + 1) * ell * (ell - 1),
            )
        )
    theta = sp.Symbol("theta", real=True)
    harmonic = sp.Ynm(ell - parity, -emm, theta, 0).expand(func=True)
    harmonic = sp.simplify(harmonic.subs(theta, sp.pi / 2))
    phase = sp.expand((sp.I * emm) ** ell * (-1) ** (emm + 1))
    prefactor = sp.simplify(phase * number * harmonic)
    return AnalyticExpression(prefactor * nu * masses * x ** sp.Rational(n, 2))


def _check_mode(ell, emm):
    """Raise if the mode indices are not supported."""
    if ell < 2 or not 0 < emm <= ell:
        raise ValueError("Modes must have ell >= 2 and 0 < emm <= ell.")


def _check_order(order):
    """Raise if a PN order is not a non-negative multiple of 1/2."""
    order = sp.sympify(order)
    if not (2 * order).is_Integer or order < 0:
        raise ValueError("The PN order must be a non-negative multiple of 1/2.")
    return order


def tail_series(ell, emm, energy=0, order=3, x="x"):
    r"""PN expansion of the tail factor, for use with PN-expanded modes.

    Unlike :func:`tail_factor`, it does not contain the logarithm of the
    frequency. PN modes are given with respect to a phase that absorbs it,
    :math:`\psi = \varphi - 2 E \Omega \ln(\Omega / \Omega_0)` with
    :math:`\Omega_0 = e^{11/12 - \gamma_E} / (4 r_0)`. These logarithms, and the
    scale :math:`r_0`, cancel with those of the tail factor.

    Parameters
    ----------
    ell, emm : int
        Mode indices.
    energy : object, optional
        Binding energy :math:`E - M` in units of the total mass, as a series
        in ``x``.
    order : int or sympy.Rational, optional
        PN order. Default is 3.
    x : str or sympy.Symbol, optional
        Frequency variable.

    Returns
    -------
    AnalyticExpression
        Complex series in ``x``.
    """
    _check_mode(ell, emm)
    order = _check_order(order)
    energy = AnalyticExpression(getattr(energy, "expr", energy))
    x = _resolve_symbol(x, energy.expr)

    # z = -2 i khat, with khat = m Omega E
    z = ((1 + energy) * -2 * sp.I * emm * x ** sp.Rational(3, 2)).expand()

    # log[Gamma(ell + 1 + z) / Gamma(ell + 1)] = sum_k psi^(k - 1)(ell + 1) z^k / k!
    linear = (
        sp.harmonic(ell)
        - sp.EulerGamma
        + sp.pi * sp.I / 2
        - (sp.Rational(11, 12) - sp.EulerGamma + sp.log(sp.Rational(emm, 2)))
    )
    exponent = z * linear
    for k in range(2, int(2 * order) // 3 + 1):
        polygamma = sp.zeta(k) - sp.harmonic(ell, k)
        term = z.series_pow(k, x, order) * polygamma / k
        exponent += term * sp.Integer(-1) ** k
    return exponent.expand().series_exp(x, order)


def _divide_mode(hlm, factors, order=3, x="x"):
    r"""Divide a PN-expanded waveform mode by a set of factors.

    Parameters
    ----------
    hlm : AnalyticExpression or sympy.Expr
        PN-expanded mode, or a part of it (e.g. its tidal corrections), without
        the phase factor :math:`e^{-i m \psi}` and in geometric units.
    factors : sequence
        Expressions to divide by. They can be exact functions of ``x`` or
        series, but each must be a power of ``x`` times a series in
        ``sqrt(x)``.
    order : int or sympy.Rational, optional
        PN order of the result, relative to the leading order of the product
        of the factors. Default is 3.
    x : str or sympy.Symbol, optional
        PN expansion variable, :math:`x = (M\Omega)^{2/3}`.

    Returns
    -------
    AnalyticExpression
        Complex residual, expanded in ``x``. It cannot be more accurate than
        the mode and the factors. A warning is issued if the mode has no terms
        at the requested order, as it is then probably not known that far.
    """
    order = _check_order(order)
    hlm = AnalyticExpression(getattr(hlm, "expr", hlm))
    x = _resolve_symbol(x, hlm.expr)
    factors = [AnalyticExpression(getattr(f, "expr", f)) for f in factors]
    start = sum(min(f.series_coefficients(x), default=0) for f in factors)

    known = hlm.series_coefficients(x)
    if known and min(known) < start:
        raise ValueError("The factors are of higher order than the mode.")
    if known and max(known) < start + order:
        warnings.warn(
            f"The mode has no terms beyond relative {max(known) - start}PN order: "
            "the residual is incomplete at higher orders, unless they vanish.",
            stacklevel=2,
        )

    # Divide by the leading terms first, so that all series start from x^0
    residual = hlm
    for factor in factors:
        lead = min(factor.series_coefficients(x), default=0)
        inverse = (factor / x**lead).expand().series_pow(-1, x, order)
        residual = (residual / x**lead).expand().series_mul(inverse, x, order)

    # The mass ratio can appear in the denominator (e.g. 1 - 3 nu)
    terms = []
    for power, coefficient in residual.series_coefficients(x).items():
        if sp.fraction(sp.together(coefficient))[1].free_symbols:
            coefficient = sp.cancel(sp.together(coefficient))
            numerator, denominator = sp.fraction(coefficient)
            if not denominator.free_symbols:
                coefficient = sp.expand(numerator / denominator)
        terms.append(coefficient * x**power)
    return AnalyticExpression(sp.Add(*terms), var=None if terms else x)


class EOB:
    r"""Nonspinning effective-one-body Hamiltonian, derived from PN theory.

    The effective Hamiltonian is

    .. math::

        \hat H_{\rm eff}^2 = A \left(1 + p_\varphi^2 u^2 + \frac{p_r^2}{B}
                             + Q\right), \qquad D = A B,

    with :math:`u = 1/r`, and is related to the real one by a general energy
    map. All the coefficients, as well as the canonical transformation between
    ADM and EOB coordinates, are found by matching the two Hamiltonians order
    by order.

    The arbitrariness in the map is fixed as usual: D has no term linear in u,
    and Q (which starts at 3PN) depends on the radial momentum only.

    At 4PN, the Hamiltonian has a nonlocal-in-time part due to tails. It is
    included as an expansion in the eccentricity, valid for bound orbits, see
    :func:`nonlocal_coefficients`.

    Parameters
    ----------
    order : int, optional
        PN order. Default is 2.
    nu : str or sympy.Symbol, optional
        Symmetric mass ratio.
    hamiltonian : list[sympy.Expr] or None, optional
        PN contributions to the ADM Hamiltonian (H - M) / mu, as polynomials
        in symbols named ``p2``, ``np2`` and ``u``. The highest order can also
        be linear in ``log(u)``. The default is :func:`adm_hamiltonian`,
        available through 4PN.
    include_nonlocal : bool, optional
        Whether to add the 4PN nonlocal contributions to the default
        Hamiltonian. Without them, the 4PN coefficients depend on an arbitrary
        scale, which is set to one. Default is True.
    nonlocal_power : int, optional
        Highest power of p_r in the nonlocal contributions to Q. Default is 6.

    Examples
    --------
    >>> eob = EOB(order=2)
    >>> eob.A("u")                          # 1 - 2 u + 2 nu u^3
    >>> eob.D("u")                          # 1 - 6 nu u^2
    >>> eob.circular_energy("x")            # PN-expanded binding energy
    """

    def __init__(
        self,
        order=2,
        nu="nu",
        hamiltonian=None,
        include_nonlocal=True,
        nonlocal_power=6,
    ):
        self.nu = sp.Symbol(nu) if isinstance(nu, str) else nu
        if not isinstance(order, int) or order < 0:
            raise ValueError("The PN order must be a non-negative integer.")
        self.order = order
        self.include_nonlocal = include_nonlocal and hamiltonian is None and order > 3
        self.nonlocal_power = nonlocal_power
        if hamiltonian is None:
            hamiltonian = adm_hamiltonian(order, nu=self.nu)
        if len(hamiltonian) <= order:
            raise ValueError(f"The Hamiltonian must contain {order + 1} PN orders.")
        self.hamiltonian_adm = [sp.sympify(h) for h in hamiltonian[: order + 1]]

    # ------------------------------------------------------------------
    # Mapping
    # ------------------------------------------------------------------
    @staticmethod
    def _generating_terms(n):
        """Exponents (of P^2, n.P, u) of the nPN terms of G / (q.P)."""
        # Without any 1/q, only the isotropic term is allowed
        terms = [(n, 0, 0)]
        for k in range(1, n + 1):
            terms += [(n - k - b, 2 * b, k) for b in range(n - k + 1)]
        return terms

    @staticmethod
    def _q_terms(n):
        """Exponents (of p_r, u) of the nPN terms of Q."""
        return [(2 * k, n + 1 - k) for k in range(2, n)]

    @cached_property
    def coefficients(self):
        """Solution of the matching, as a ``{name: value}`` dictionary.

        Names are ``a<k>`` and ``d<k>`` for the coefficients of u^k in A and D,
        ``alpha<k>`` for the energy map, ``q_<i>_<j>`` for the coefficients of
        p_r^i u^j in Q, and ``g_<i>_<j>_<k>`` for the coefficients of
        (P^2)^i (n.P)^j / q^k in the generating function. The suffix ``_log``
        denotes the coefficient of the same term, times log(u) or log(1 / q).
        """
        known = {"a1": sp.Integer(-2)}
        if self.order >= 1:
            known["d1"] = sp.Integer(0)
        for n in range(1, self.order + 1):
            known.update(self._match(n, known))
        if self.include_nonlocal:
            corrections = nonlocal_coefficients(self.nu, self.nonlocal_power)
            for name, value in corrections.items():
                known[name] = known.get(name, sp.Integer(0)) + value
        return known

    def _match(self, n, known):
        """Solve for the nPN coefficients, given those of lower order."""
        logs = [h.has(sp.log) for h in self.hamiltonian_adm[: n + 1]]
        if any(logs[:-1]):
            raise ValueError("Logarithms are only supported at the highest PN order.")
        names = [f"a{n + 1}"] + ([f"d{n}"] if n > 1 else [])
        names += ["q_{}_{}".format(*t) for t in self._q_terms(n)]
        names += ["g_{}_{}_{}".format(*t) for t in self._generating_terms(n)]
        if logs[-1]:
            names += [f"{name}_log" for name in names]
        names.append(f"alpha{n}")
        unknowns = [sp.Dummy(name) for name in names]

        P2, nP, u, log_u = (sp.Dummy(s) for s in ("P2", "nP", "u", "log_u"))
        parameters = set().union(*[h.free_symbols for h in self.hamiltonian_adm])
        parameters = sorted(
            {s for s in parameters if s.name not in ("p2", "np2", "u")} | {self.nu},
            key=lambda s: s.name,
        )
        # Constants such as pi are generators of the ring too
        constants = sorted(
            set().union(*[h.atoms(sp.NumberSymbol) for h in self.hamiltonian_adm]),
            key=str,
        )
        ring = sp.QQ[tuple([P2, nP, u, log_u] + unknowns + parameters + constants)]
        elem = ring.from_sympy
        value = {name: elem(sp.expand(v)) for name, v in known.items()}
        value.update({name: elem(s) for name, s in zip(names, unknowns)})
        P2, nP, u, log_u = elem(P2), elem(nP), elem(u), elem(log_u)
        zero, one = ring.zero, ring.one
        size = n + 2  # the matching is done on H_eff^2, at order 1/c^(2 n + 2)

        def coefficient(name):
            """Coefficient of a term, including its logarithm.

            At the only order where they appear, log(1 / q) = log(1 / R).
            """
            return value[name] + value.get(f"{name}_log", zero) * log_u

        def pad(series):
            return (list(series) + [zero] * size)[:size]

        # G = (q.P) F(P^2, n.P, 1/q), with (n.P) = (q.P) / q
        F, P2_F_P2, nP_F_nP, u_F_u = ([zero] * size for _ in range(4))
        F_P2 = [zero] * size
        F[0] = one
        for k in range(1, n + 1):
            for i, j, m in self._generating_terms(k):
                name = f"g_{i}_{j}_{m}"
                monomial = P2**i * nP**j * u**m
                term = coefficient(name) * monomial
                F[k] += term
                P2_F_P2[k] += term * i
                nP_F_nP[k] += term * j
                u_F_u[k] += term * m + value.get(f"{name}_log", zero) * monomial
                if i:
                    F_P2[k] += coefficient(name) * i * P2 ** (i - 1) * nP**j * u**m

        # p = dG/dq = Gs P + Gq n,  Q = dG/dP = q (Gs n + 2 F_P2 (n.P) P)
        Gs = [a + b for a, b in zip(F, nP_F_nP)]
        Gq = [-nP * (a + b) for a, b in zip(nP_F_nP, u_F_u)]
        p2 = [
            P2 * a + 2 * nP * b + c
            for a, b, c in zip(_mul(Gs, Gs), _mul(Gs, Gq), _mul(Gq, Gq))
        ]
        np_adm = [nP * a + b for a, b in zip(Gs, Gq)]
        np2 = _mul(np_adm, np_adm)
        nP2 = nP**2
        Q2 = [
            a + 4 * nP2 * b + 4 * nP2 * P2 * c
            for a, b, c in zip(_mul(Gs, Gs), _mul(Gs, F_P2), _mul(F_P2, F_P2))
        ]
        Q_dot_P = [nP * (a + 2 * b) for a, b in zip(Gs, P2_F_P2)]
        U = [u * a for a in _pow(Q2, -sp.Rational(1, 2))]
        pr2 = _mul(_mul(Q_dot_P, Q_dot_P), _pow(Q2, -1))

        # Powers of 1/R carry as many powers of 1/c^2 in the potentials
        U_powers = [pad([one])]
        for _ in range(n + 1):
            U_powers.append(_mul(U_powers[-1], U))

        def potential(letter, last):
            out = pad([one])
            for k in range(1, last + 1):
                term = _shift(U_powers[k], k)
                out = [o + coefficient(f"{letter}{k}") * t for o, t in zip(out, term)]
            return out

        A = potential("a", n + 1)
        D = potential("d", n)

        # Effective side: A [1 + p_phi^2 u^2 + (A / D) p_r^2 + Q]
        pphi2_u2 = [P2 * o - p for o, p in zip(pad([one]), pr2)]
        kinetic = _mul(_mul(A, _pow(D, -1)), pr2)
        bracket = [a + b for a, b in zip(pphi2_u2, kinetic)]
        for order in range(3, n + 1):
            for i, j in self._q_terms(order):
                term = U_powers[j]
                for _ in range(i // 2):
                    term = _mul(term, pr2)
                term = _shift(term, order)
                bracket = [
                    b + coefficient(f"q_{i}_{j}") * t for b, t in zip(bracket, term)
                ]
        effective = _mul(A, [o + b for o, b in zip(pad([one]), _shift(bracket))])

        # Real side: (1 + H + alpha_1 H^2 + alpha_2 H^3 + ...)^2
        H = [zero] * size
        for k, contribution in enumerate(self.hamiltonian_adm[: n + 1]):
            symbols = [
                _resolve_symbol(name, contribution) for name in ("p2", "np2", "u")
            ]
            log_symbol = sp.Dummy("log_u")
            contribution = contribution.subs(sp.log(symbols[2]), log_symbol)
            polynomial = sp.Poly(contribution, *symbols, log_symbol)
            for (i, j, m, l), c in polynomial.terms():
                term = pad([elem(sp.expand(c)) * u**m * log_u**l])
                for factor, times in ((p2, i), (np2, j)):
                    for _ in range(times):
                        term = _mul(term, factor)
                H = [a + b for a, b in zip(H, _shift(term, k))]
        H = _shift(H)
        mapped, H_power = [o + h for o, h in zip(pad([one]), H)], H
        for k in range(1, n + 1):
            H_power = _mul(H_power, H)
            mapped = [a + value[f"alpha{k}"] * b for a, b in zip(mapped, H_power)]

        mismatch = [a - b for a, b in zip(effective, _mul(mapped, mapped))]
        if any(m != zero for m in mismatch[:-1]):
            raise ValueError("The Hamiltonian cannot be mapped at lower PN orders.")
        generators = [ring.to_sympy(g) for g in (P2, nP, u, log_u)]
        equations = sp.Poly(ring.to_sympy(mismatch[-1]), *generators).coeffs()
        solution = sp.solve(equations, unknowns, dict=True)
        if len(solution) != 1:
            raise ValueError(f"The {n}PN Hamiltonian cannot be mapped to an EOB one.")
        solution = solution[0]
        return {
            name: sp.factor(solution.get(s, sp.Symbol(name)))
            for name, s in zip(names, unknowns)
        }

    @property
    def energy_map(self):
        """Coefficients of the energy map, ``[alpha1, alpha2, ...]``.

        They are defined by H_eff = 1 + H (1 + alpha1 H + alpha2 H^2 + ...),
        with H = (H_real - M) / mu. The first one is nu / 2 and the others
        vanish, i.e. H_real = M sqrt(1 + 2 nu (H_eff - 1)).
        """
        return [self.coefficients[f"alpha{k}"] for k in range(1, self.order + 1)]

    def generating_function(self, q="q", P2="P2", nP="nP"):
        """Generating function G(q, P) of the canonical transformation.

        The ADM momentum is p = dG/dq and the EOB position is Q = dG/dP, with
        P the EOB momentum.

        Parameters
        ----------
        q, P2, nP : str or sympy.Symbol, optional
            Symbols for the ADM separation, the square of P, and its component
            along q.

        Returns
        -------
        AnalyticExpression
            G, including the leading identity term q (n.P).
        """
        q, P2, nP = (sp.Symbol(s) if isinstance(s, str) else s for s in (q, P2, nP))
        bracket = sp.Integer(1)
        for n in range(1, self.order + 1):
            for i, j, k in self._generating_terms(n):
                coefficient = self._coefficient(f"g_{i}_{j}_{k}", -sp.log(q))
                bracket += coefficient * P2**i * nP**j / q**k
        return AnalyticExpression(q * nP * bracket)

    # ------------------------------------------------------------------
    # Effective one-body dynamics
    # ------------------------------------------------------------------
    def _coefficient(self, name, log_u):
        """Coefficient of a term, including the one of its logarithm."""
        log_part = self.coefficients.get(f"{name}_log", sp.Integer(0))
        return self.coefficients[name] + log_part * log_u

    def _potential(self, letter, last, u):
        """Taylor-expanded metric potential."""
        u = sp.Symbol(u) if isinstance(u, str) else sp.sympify(u)
        terms = [
            self._coefficient(f"{letter}{k}", sp.log(u)) * u**k
            for k in range(1, last + 1)
        ]
        expr = 1 + sum(terms)
        return AnalyticExpression(expr)

    def A(self, u="u"):
        """Potential A(u), Taylor expanded."""
        return self._potential("a", self.order + 1, u)

    def D(self, u="u"):
        """Potential D(u) = A(u) B(u), Taylor expanded."""
        return self._potential("d", self.order, u)

    def Q(self, u="u", p_r="p_r"):
        """Non-geodesic term Q(u, p_r), which vanishes below 3PN."""
        u, p_r = (sp.Symbol(s) if isinstance(s, str) else s for s in (u, p_r))
        expr = sp.Integer(0)
        terms = [t for n in range(3, self.order + 1) for t in self._q_terms(n)]
        if self.include_nonlocal:
            terms += [(i, 5 - i // 2) for i in range(8, self.nonlocal_power + 1, 2)]
        for i, j in terms:
            expr += self._coefficient(f"q_{i}_{j}", sp.log(u)) * p_r**i * u**j
        return AnalyticExpression(expr)

    def effective_hamiltonian(self, u="u", p_r="p_r", p_phi="p_phi", A=None, D=None):
        """Effective Hamiltonian per unit reduced mass.

        Parameters
        ----------
        u, p_r, p_phi : str or sympy.Symbol, optional
            Inverse separation and momenta.
        A, D : object, optional
            Potentials to use in place of the Taylor-expanded ones, for
            instance after a resummation.

        Returns
        -------
        AnalyticExpression
            Unexpanded effective Hamiltonian.
        """
        u, p_r, p_phi = (
            sp.Symbol(s) if isinstance(s, str) else s for s in (u, p_r, p_phi)
        )
        A = sp.sympify(getattr(A, "expr", A)) if A is not None else self.A(u).expr
        D = sp.sympify(getattr(D, "expr", D)) if D is not None else self.D(u).expr
        bracket = 1 + p_phi**2 * u**2 + A / D * p_r**2 + self.Q(u, p_r).expr
        return AnalyticExpression(sp.sqrt(A * bracket))

    def hamiltonian(self, u="u", p_r="p_r", p_phi="p_phi", A=None, D=None):
        """EOB Hamiltonian per unit reduced mass, H_EOB / mu.

        Takes the same parameters as :meth:`effective_hamiltonian`.
        """
        h_eff = self.effective_hamiltonian(u, p_r, p_phi, A=A, D=D).expr
        return AnalyticExpression(sp.sqrt(1 + 2 * self.nu * (h_eff - 1)) / self.nu)

    @cached_property
    def _circular(self):
        """Series in x of (E - M) / mu and p_phi sqrt(x), and the symbol x."""
        n, half = self.order, sp.Rational(1, 2)
        u, x = sp.Symbol("u", positive=True), sp.Symbol("x", positive=True)

        # p_phi^2 u = -A' / (2 A + u A'). A is known to one order more than what
        # is needed here, and this is just enough for the energy
        A = self.A(u)
        dA = A.diff(u)
        denominator = (A + dA * u / 2).expand().series_pow(-1, u, n)
        j2u = (dA / -2).expand().series_mul(denominator, u, n)

        # H_eff^2 = A (1 + p_phi^2 u^2), then the energy map
        h_eff = A.series_mul((1 + j2u * u).expand(), u, n + 1)
        h_eff = h_eff.series_pow(half, u, n + 1)
        h = (1 + 2 * self.nu * (h_eff - 1)).expand().series_pow(half, u, n + 1)
        energy = ((h - 1) / self.nu).expand()

        # Omega = A p_phi u^2 / (h H_eff), hence x / u = (...)^(1/3)
        ratio = A.series_mul(A, u, n).series_mul(j2u, u, n)
        for factor in (h, h_eff):
            ratio = ratio.series_mul(factor.series_pow(-2, u, n), u, n)
        ratio = ratio.series_pow(sp.Rational(1, 3), u, n)

        def compose(series, t, order):
            """Series in x of a series in u, with u = x t(x).

            Logarithms appear at the last order only, where log(u) = log(x).
            """
            out, power, last = AnalyticExpression(0), AnalyticExpression(1), 0
            for k, c in series.series_coefficients(u, order).items():
                for _ in range(last, int(k)):
                    power = power.series_mul(t, x, n)
                last = int(k)
                out += (power * c.subs(sp.log(u), sp.log(x)) * x**k).expand()
            return out.truncate(x, order)

        # Invert x = u ratio(u). Each iteration gains one order
        t = AnalyticExpression(1)
        for _ in range(n):
            t = compose(ratio, t, n).series_pow(-1, x, n)

        momentum = compose(j2u, t, n).series_mul(t.series_pow(-1, x, n), x, n)
        return compose(energy, t, n + 1), momentum.series_pow(half, x, n), x

    def circular_energy(self, x="x"):
        r"""Binding energy along circular orbits, PN expanded.

        Parameters
        ----------
        x : str or sympy.Symbol, optional
            Frequency variable, :math:`x = (M \Omega)^{2/3}`.

        Returns
        -------
        AnalyticExpression
            E - M in units of the total mass, as in PNPedia.
        """
        x = sp.Symbol(x) if isinstance(x, str) else x
        energy, _, symbol = self._circular
        return (energy.subs(symbol, x) * self.nu).expand()

    def circular_angular_momentum(self, x="x"):
        r"""Orbital angular momentum along circular orbits, PN expanded.

        Parameters
        ----------
        x : str or sympy.Symbol, optional
            Frequency variable, :math:`x = (M \Omega)^{2/3}`.

        Returns
        -------
        AnalyticExpression
            J in units of the total mass squared, as in PNPedia.
        """
        x = sp.Symbol(x) if isinstance(x, str) else x
        _, momentum, symbol = self._circular
        return (momentum.subs(symbol, x) * self.nu / sp.sqrt(x)).expand()

    # ------------------------------------------------------------------
    # Waveform
    # ------------------------------------------------------------------
    def newtonian(self, ell, emm, x="x", delta="delta", include_delta=True):
        """Newtonian prefactor of a waveform mode along circular orbits.

        See :func:`PyART.analytic.eob.newtonian_prefactor`.
        """
        return newtonian_prefactor(
            ell, emm, x, nu=self.nu, delta=delta, include_delta=include_delta
        )

    def source(self, ell, emm, x="x"):
        r"""Effective source of a waveform mode along circular orbits.

        Parameters
        ----------
        ell, emm : int
            Mode indices.
        x : str or sympy.Symbol, optional
            Frequency variable.

        Returns
        -------
        AnalyticExpression
            The effective energy if ``ell + emm`` is even, and the angular
            momentum normalized to its Newtonian value, :math:`p_\varphi
            \sqrt{x}`, if it is odd. PN expanded, through the order of the
            model.
        """
        x = sp.Symbol(x) if isinstance(x, str) else x
        if (ell + emm) % 2:
            momentum = self.circular_angular_momentum(x).expr
            return AnalyticExpression(sp.expand(momentum * sp.sqrt(x) / self.nu))
        energy = effective_energy(self.circular_energy(x).expr, self.nu)
        return AnalyticExpression(energy).truncate(x, self.order)

    def tail(self, ell, emm, x="x"):
        """Tail factor along circular orbits, PN expanded.

        See :func:`PyART.analytic.eob.tail_series`.
        """
        x = sp.Symbol(x) if isinstance(x, str) else x
        return tail_series(ell, emm, self.circular_energy(x), order=self.order, x=x)

    def factorize_mode(
        self, ell, emm, hlm, order=None, x="x", remove=FACTORS, include_delta=True
    ):
        r"""Divide a circular waveform mode by its known factors.

        Nothing is assumed on the resummation of the result, whose amplitude
        and phase can be obtained with :meth:`amplitude_and_phase`.

        Parameters
        ----------
        ell, emm : int
            Mode indices.
        hlm : AnalyticExpression or sympy.Expr
            PN-expanded mode in geometric units, for instance from PNPedia, or
            a part of it such as its tidal corrections.
        order : int or sympy.Rational, optional
            PN order relative to the Newtonian order of the mode. By default,
            and at most, that of the model.
        x : str or sympy.Symbol, optional
            Expansion variable of the mode.
        remove : sequence, optional
            What to divide by: any of ``"newtonian"``, ``"source"`` and
            ``"tail"`` (by default, all of them), as given by the methods with
            the same names, or explicit expressions, for instance a source that
            includes the spins.
        include_delta : bool, optional
            Whether the Newtonian prefactor of the modes with odd ``emm``
            contains the mass difference ``delta``. Use False with spins, to
            avoid dividing by a quantity that vanishes for equal masses.

        Returns
        -------
        AnalyticExpression
            Complex residual, expanded in ``x``.

        Examples
        --------
        >>> residual = eob.factorize_mode(2, 2, h22, order=3)
        >>> f22, delta22 = eob.amplitude_and_phase(residual, order=3)
        >>> rho22 = (f22 ** sp.Rational(1, 2)).truncate("x", 3)
        """
        order = self.order if order is None else order
        if order > self.order:
            raise ValueError(f"The model is only known through {self.order}PN order.")
        expr = sp.sympify(getattr(hlm, "expr", hlm))
        if any(s.name == self.nu.name and s != self.nu for s in expr.free_symbols):
            raise ValueError(
                f"The symbol '{self.nu}' of the mode and that of the model have "
                "different assumptions. Use `rename` in `get_pn_quantity`."
            )
        x = _resolve_symbol(x, expr)
        known = {
            "newtonian": lambda: self.newtonian(
                ell, emm, x, _resolve_symbol("delta", expr), include_delta
            ),
            "source": lambda: self.source(ell, emm, x),
            "tail": lambda: self.tail(ell, emm, x),
        }
        factors = []
        for item in [remove] if isinstance(remove, str) else remove:
            if isinstance(item, str):
                if item not in known:
                    raise ValueError(f"Unknown factor '{item}'; use {FACTORS}.")
                item = known[item]()
            factors.append(item)
        return _divide_mode(expr, factors, order=order, x=x)

    def amplitude_and_phase(self, residual, order=None, x="x"):
        r"""Split the result of :meth:`factorize_mode` into amplitude and phase.

        All symbols are assumed to be real. The amplitude can then be resummed
        as needed: ``(f ** Rational(1, ell)).truncate(x, order)`` gives
        :math:`\rho_{\ell m}`.

        Parameters
        ----------
        residual : AnalyticExpression or sympy.Expr
            Residual of a mode.
        order : int or sympy.Rational, optional
            PN order, which should not exceed that of the residual. By default,
            that of the model.
        x : str or sympy.Symbol, optional
            Expansion variable of the residual.

        Returns
        -------
        tuple[AnalyticExpression, AnalyticExpression]
            :math:`f_{\ell m}` and :math:`\delta_{\ell m}`, such that the
            residual is :math:`f_{\ell m} e^{i\delta_{\ell m}}`.
        """
        order = self.order if order is None else order
        order = _check_order(order)
        residual = AnalyticExpression(getattr(residual, "expr", residual))
        x = _resolve_symbol(x, residual.expr)
        coefficients = residual.series_coefficients(x)
        lead = coefficients.get(0, sp.Integer(0))
        if min(coefficients, default=0) < 0 or lead == 0 or lead.has(sp.I):
            raise ValueError(
                "The leading term of the residual must be real and nonzero."
            )
        logarithm = (residual / lead).expand().series_log(x, order).expand()
        real = logarithm.subs(sp.I, 0)
        phase = ((logarithm - real) / sp.I).expand()
        return (real.series_exp(x, order) * lead).expand(), phase
