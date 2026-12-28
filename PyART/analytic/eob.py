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
from functools import cached_property

import sympy as sp

from .expr import AnalyticExpression, TruncatedSeries, _resolve_symbol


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
    n, half = max_power, sp.Rational(1, 2)

    # Newtonian ellipse with a = 1, as a series in the eccentricity e. With E the
    # eccentric anomaly and z = exp(i E), the mean anomaly is E - e sin(E), so that
    # dl = r dE. Averages are given by the coefficients of z^0
    e, z = sp.symbols("e z", positive=True)
    log_n = sp.Dummy("log_n")

    def series(expr):
        return AnalyticExpression(sp.expand(expr)).to_series(e, n)

    def harmonic(f, p):
        """Series in e of the harmonic exp(i p E) of a function."""
        terms = {
            k: AnalyticExpression(c).series_coefficients(z).get(p, 0)
            for k, c in f.coefficients.items()
        }
        return TruncatedSeries.from_coefficients(terms, e, n)

    cos, i_sin = (z + 1 / z) / 2, (z - 1 / z) / 2
    sin2 = -sp.expand(i_sin**2)
    r = series(1 - e * cos)
    log_r = r.log()

    def average(k, log=False):
        """Average of p_r^(2 k) u^(5 - k), with p_r = e sin(E) / r."""
        integrand = r ** (-k - 4) * (e**2 * sin2) ** k  # including dl = r dE
        return harmonic((integrand * log_r if log else integrand).truncate(n), 0)

    averages = [average(k) for k in range(n // 2 + 1)]

    def match(target):
        """Combination of the averages that is equal to a series in e^2."""
        out = []
        for k, basis in enumerate(averages):
            out.append(target.coefficient(2 * k) / basis.coefficient(2 * k))
            target = target - basis * out[-1]
        return out

    # Harmonics of the quadrupole, x = cos(E) - e and y = sqrt(1 - e^2) sin(E)
    x = cos - e
    components = (x**2, (1 - e**2) * sin2, x * i_sin, r.expr**2)
    power = 0
    for p in range(1, n // 2 + 3):  # the others are of higher order
        weight = series(p * e * i_sin).exp() * r
        xx, yy, xy, rr = (
            harmonic(weight * sp.expand(component), p) ** 2 for component in components
        )
        spectrum = xx + yy + xy * (2 - 2 * e**2) - rr / 3
        logarithm = sp.EulerGamma + log_n
        logarithm += sum(m * sp.log(q) for q, m in sp.factorint(2 * p).items())
        power = spectrum * (p**6 * logarithm) + power

    # H_eff is half of the corrections, hence the factor 8 / 5. ln(n) is equal to
    # -3/2 ln(a): it fixes the logarithms, which only appear in A and D
    target = power * sp.Rational(8, 5)
    logs = [-3 * half * c.coeff(log_n) for c in map(sp.expand, match(target))]
    assert not any(logs[2:])
    from_logs = average(0, True) * -logs[0] - average(1, True) * logs[1]
    values = match(target + from_logs)
    values = [nu * sp.expand(c).coeff(log_n, 0) for c in values]
    # The matching gives the expansion of 1 / D, and logarithms of r = 1 / u
    out = {
        "a5": values[0],
        "a5_log": -logs[0] * nu,
        "d4": -values[1],
        "d4_log": logs[1] * nu,
    }
    out.update({f"q_{2 * k}_{5 - k}": values[k] for k in range(2, n // 2 + 1)})
    return out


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
    """Raise if the mode indices are not supported.

    Parameters
    ----------
    ell, emm : int
        Mode indices.
    """
    if ell < 2 or not 0 < emm <= ell:
        raise ValueError("Modes must have ell >= 2 and 0 < emm <= ell.")


def _check_order(order):
    """Raise if a PN order is not a non-negative multiple of 1/2.

    Parameters
    ----------
    order : object
        PN order.

    Returns
    -------
    sympy.Rational
        The order, as a SymPy number.
    """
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
    z = -2 * sp.I * emm * x ** sp.Rational(3, 2)
    z = (1 + energy).expand().to_series(x) * z

    # log[Gamma(ell + 1 + z) / Gamma(ell + 1)] = sum_k psi^(k - 1)(ell + 1) z^k / k!
    exponent = z * (
        sp.harmonic(ell)
        - sp.EulerGamma
        + sp.pi * sp.I / 2
        - (sp.Rational(11, 12) - sp.EulerGamma + sp.log(sp.Rational(emm, 2)))
    )
    power = z.truncate(order)
    for k in range(2, int(2 * order) // 3 + 1):
        power = power * z
        polygamma = sp.zeta(k) - sp.harmonic(ell, k)
        exponent = exponent + power * ((-1) ** k * polygamma / k)
    return exponent.truncate(order).exp().to_expression()


def _factor_series(factor, x, order):
    """Expand a factor of a mode, through an order relative to its leading one.

    Parameters
    ----------
    factor : AnalyticExpression or sympy.Expr
        Series in ``x``, or exact function to be expanded.
    x : sympy.Symbol
        Expansion variable.
    order : sympy.Rational
        PN order relative to the leading term of the factor.

    Returns
    -------
    TruncatedSeries
        Expanded factor.
    """
    factor = AnalyticExpression(getattr(factor, "expr", factor))
    try:
        series = factor.to_series(x)
    except ValueError:  # not a sum of powers of x
        leading = factor.expr.as_leading_term(x).as_coeff_exponent(x)[1]
        series = factor.truncate(x, leading + order).to_series(x)
    return series.truncate((series.leading_power or 0) + order)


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
    known = hlm.expand().to_series(x)
    product = AnalyticExpression(1).to_series(x)
    for factor in factors:
        product = product * _factor_series(factor, x, order)
    start = product.leading_power

    if known.leading_power is not None and known.leading_power < start:
        raise ValueError("The factors are of higher order than the mode.")
    last = max(known.coefficients, default=start + order)
    if last < start + order:
        warnings.warn(
            f"The mode has no terms beyond relative {last - sp.Rational(start)}PN "
            "order: the residual is incomplete at higher orders, unless they vanish.",
            stacklevel=2,
        )
    residual = (known / product).truncate(order)

    # The mass ratio can appear in the denominator (e.g. 1 - 3 nu)
    terms = []
    for power, coefficient in residual.coefficients.items():
        if sp.fraction(sp.together(coefficient))[1].free_symbols:
            coefficient = sp.cancel(sp.together(coefficient))
            numerator, denominator = sp.fraction(coefficient)
            if not denominator.free_symbols:
                coefficient = sp.expand(numerator / denominator)
        terms.append(coefficient * x**power)
    return AnalyticExpression(sp.Add(*terms), var=None if terms else x)


# ---------------------------------------------------------------------------
# Scattering angle
# ---------------------------------------------------------------------------
def _radial_integral(b, c, k):
    r"""Finite part of the integrals in the PM expansion of the scattering angle.

    Expanding :math:`p_r = (p_\infty^2 - L + W)^{1/2}` in W, where
    :math:`L = j^2 u^2`, a term :math:`u^b L^c` of :math:`W^k` contributes to
    :math:`\chi = -\pi - 2 \int du\, u^{-2}\, \partial_j p_r` with the
    result of this function times :math:`p_\infty^{b + 2 c - 2 k} / j^b`. The
    integrals are defined by analytic continuation, i.e. with Hadamard's finite
    part (Damour and Schaefer 1988).

    Parameters
    ----------
    b, c : int
        Powers of u and L.
    k : int
        Order of the expansion in W.

    Returns
    -------
    sympy.Expr
        Value of the integral, including the binomial coefficient.
    """
    half = sp.Rational(1, 2)
    if b == 1:
        # Limit of (b - 1) Gamma[c + (b - 1) / 2]
        integral = sp.Integer(2 if c == 0 else 0)
    else:
        start, end = c + sp.Rational(b - 1, 2), 3 * half - k
        total = start + end
        if total.is_Integer and total <= 0:
            return sp.Integer(0)
        integral = (b - 1) * sp.gamma(start) * sp.gamma(end) / sp.gamma(total)
    return sp.binomial(half, k) * integral


def _angle_coefficients(p_r2, L, gamma, order):
    r"""PM coefficients of the scattering angle, from the mass-shell condition.

    Parameters
    ----------
    p_r2 : TruncatedSeries
        Squared radial momentum, as a series in u. Its coefficients can contain
        the symbol ``L``, which stands for the zeroth-order term
        :math:`j^2 u^2`.
    L, gamma : sympy.Symbol
        See above, and the effective energy.
    order : int
        PM order.

    Returns
    -------
    list[sympy.Expr]
        Coefficients of :math:`1/j, 1/j^2, \ldots`
    """
    p_inf2 = gamma**2 - 1
    if sp.expand(p_r2.coefficient(0) - (p_inf2 - L)) != 0:
        raise ValueError("The potentials must vanish at infinity.")
    W = (p_r2 - (p_inf2 - L)).truncate(order)
    chi, W_power = [sp.Integer(0)] * (order + 1), 1
    for k in range(1, order + 1):
        W_power = (W * W_power).truncate(order)
        for b, coefficient in W_power.coefficients.items():
            for (c,), value in sp.Poly(coefficient, L).terms():
                integral = _radial_integral(int(b), c, k)
                chi[int(b)] += integral * value * p_inf2 ** (c - k)
    out = []
    for n, value in enumerate(chi[1:], start=1):
        value, power = sp.factor(sp.together(value)), sp.Rational(n, 2)
        # Collect the powers of gamma^2 - 1 = (gamma - 1) (gamma + 1)
        factors = value.as_powers_dict()
        exponent = factors.get(gamma - 1, 0)
        if exponent == factors.get(gamma + 1, 0):
            value = value / ((gamma - 1) * (gamma + 1)) ** exponent
            power += exponent
        out.append(value * p_inf2**power)
    return out


def _read_angle(chi, gamma, j, order):
    """Return the PM coefficients of an angle, checking that there are enough.

    Parameters
    ----------
    chi : AnalyticExpression or sympy.Expr
        Scattering angle, as a series in ``1/j``.
    gamma, j : str or sympy.Symbol
        Effective energy and angular momentum.
    order : int
        PM order that is needed.

    Returns
    -------
    tuple[list[sympy.Expr], sympy.Symbol]
        Coefficients of ``1/j``, ``1/j^2``, etc., and the symbol of the
        effective energy.
    """
    chi = AnalyticExpression(getattr(chi, "expr", chi))
    gamma, j = _resolve_symbol(gamma, chi.expr), _resolve_symbol(j, chi.expr)
    known = {-power: c for power, c in chi.series_coefficients(j).items()}
    if any(power <= 0 for power in known):
        raise ValueError(f"The scattering angle is not a series in 1/{j}.")
    if any(power not in known for power in range(1, order + 1)):
        raise ValueError(f"The scattering angle is needed through 1/{j}^{order}.")
    return [known[power] for power in range(1, order + 1)], gamma


class LEOB:
    r"""Conservative, nonspinning sector of Lagrange EOB (LEOB).

    The dynamics is encoded in an energy-dependent potential
    :math:`A(u, \gamma)`, a PM series, through the mass-shell condition

    .. math:: -\gamma^2 / A + A\, p_r^2 + 1 + p_\varphi^2 u^2 = 0 .

    This class relates the potential to the scattering angle, following
    arXiv:2603.22467 (nonspinning limit of the LJBL gauge). The equations of
    motion, spins, resummations, radiation reaction and waveform of the full
    model of arXiv:2503.05487 are not implemented.

    Parameters
    ----------
    potential : AnalyticExpression or sympy.Expr
        The potential, through the PM order of interest.
    u, gamma : str or sympy.Symbol, optional
        Its variables: the inverse separation, and the effective energy per unit
        reduced mass.
    """

    def __init__(self, potential, u="u", gamma="gamma"):
        """Store the potential, and find its variables.

        Parameters
        ----------
        potential : AnalyticExpression or sympy.Expr
            The potential, through the PM order of interest.
        u, gamma : str or sympy.Symbol, optional
            Inverse separation and effective energy.
        """
        self.A = AnalyticExpression(getattr(potential, "expr", potential))
        self.u = _resolve_symbol(u, self.A.expr)
        self.gamma = _resolve_symbol(gamma, self.A.expr)

    @classmethod
    def from_scattering_angle(cls, chi, order, gamma="gamma", j="j", u="u"):
        r"""Find the potential that gives a scattering angle.

        Parameters
        ----------
        chi : AnalyticExpression or sympy.Expr
            Scattering angle, as a series in ``1/j``. The coefficients can be
            any functions of ``gamma``, or symbols.
        order : int
            PM order of the potential.
        gamma, j, u : str or sympy.Symbol, optional
            Effective energy, angular momentum in units of :math:`G M \mu`, and
            inverse separation.

        Returns
        -------
        LEOB
            Model whose potential reproduces the angle.
        """
        target, gamma = _read_angle(chi, gamma, j, order)
        u = sp.Symbol(u) if isinstance(u, str) else u
        unknown = sp.Dummy("a")
        potential = sp.Integer(1)
        for n, value in enumerate(target, start=1):
            trial = cls(potential + unknown * u**n, u, gamma)
            # The unknown appears linearly
            angle = sp.expand(trial._angle(n)[-1])
            slope = sp.factor(sp.together(angle.coeff(unknown, 1)))
            rest = value - sp.factor(sp.together(angle.coeff(unknown, 0)))
            potential += sp.together(sp.expand(rest / slope)) * u**n
        return cls(potential, u, gamma)

    def _angle(self, order):
        """Compute the PM coefficients of the scattering angle.

        Parameters
        ----------
        order : int
            PM order.

        Returns
        -------
        list[sympy.Expr]
            Coefficients of ``1/j``, ``1/j^2``, etc.
        """
        L = sp.Dummy("L")
        A = self.A.truncate(self.u, order).to_series(self.u, order)
        p_r2 = self.gamma**2 / A**2 - (1 + L) / A
        return _angle_coefficients(p_r2, L, self.gamma, order)

    def scattering_angle(self, order, j="j"):
        r"""Scattering angle, as a PM expansion.

        Parameters
        ----------
        order : int
            PM order, i.e. highest power of 1/j.
        j : str or sympy.Symbol, optional
            Angular momentum in units of :math:`G M \mu`.

        Returns
        -------
        AnalyticExpression
            Scattering angle.
        """
        j = sp.Symbol(j) if isinstance(j, str) else j
        terms = [c / j**n for n, c in enumerate(self._angle(order), start=1)]
        return AnalyticExpression(sp.Add(*terms))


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
        """Store the options and the ADM Hamiltonian.

        The matching is only done when the coefficients are first needed. See
        the class for the description of the parameters.
        """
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
    @classmethod
    def from_scattering_angle(cls, chi, order=2, nu="nu", gamma="gamma", j="j"):
        r"""Find the potentials that give a scattering angle.

        The angle is gauge invariant, so that no canonical transformation is
        needed: the potentials follow from matching the PN expansion of each
        coefficient of its PM expansion (https://arxiv.org/abs/1609.00354).

        Parameters
        ----------
        chi : AnalyticExpression or sympy.Expr
            Conservative scattering angle, as a series in ``1/j`` through
            ``1/j^(order + 1)``. It can be exact in ``gamma``, or PN expanded.
        order : int, optional
            PN order, at most 3. From 4PN on, tails make the dynamics
            nonlocal in time: the potentials for scattering would not be valid
            for bound orbits, and conversely. Default is 2.
        nu, gamma, j : str or sympy.Symbol, optional
            Symmetric mass ratio, effective energy per unit reduced mass
            (equal to the relative Lorentz factor of the incoming bodies), and
            angular momentum in units of :math:`G M \mu`.

        Returns
        -------
        EOB
            Model with the potentials found, in the same gauge as the others.
        """
        if order not in range(1, 4):
            raise ValueError("The PN order must be 1, 2 or 3.")
        target, gamma = _read_angle(chi, gamma, j, order + 1)
        model = cls(order=order, nu=nu)
        model.hamiltonian_adm = None

        # p_inf^n chi_n is a series in p_inf^2, i.e. in PN orders
        p = sp.Dummy("p", positive=True)
        size = 2 * order
        expanded = []
        for n, value in enumerate(target, start=1):
            value = sp.powdenest(value.subs(gamma, sp.sqrt(1 + p**2)), force=True)
            value = AnalyticExpression(sp.expand(value * p**n), var=p)
            value = value.truncate(p, size).to_series(p, size)
            if any(power < 0 or power % 2 for power in value.coefficients):
                raise ValueError("The angle has terms that are not conservative.")
            expanded.append(value)

        # Unknown potentials. In our gauge there is no 1PN term in D
        names = {0: ["a1"], 1: ["a2"]}
        for n in range(2, order + 1):
            names[n] = [f"a{n + 1}", f"d{n}"]
            names[n] += ["q_{}_{}".format(*t) for t in cls._q_terms(n)]
        unknowns = {name: sp.Dummy(name) for n in names for name in names[n]}
        model.coefficients = {**unknowns, "d1": sp.Integer(0)}
        L = sp.Dummy("L")
        angle = _angle_coefficients(
            model._mass_shell(order + 1, L, gamma), L, gamma, order + 1
        )
        equations = {n: [] for n in names}
        for n, (value, known) in enumerate(zip(angle, expanded), start=1):
            value = value * p**n / (gamma**2 - 1) ** sp.Rational(n, 2)
            value = sp.expand(
                sp.cancel(value.subs(gamma, sp.sqrt(1 + p**2)) * p ** (2 * n))
            )
            value = sp.expand(value / p**n)
            mismatch = AnalyticExpression(value, var=p).to_series(p, size) - known
            for k in names:
                equations[k].append(mismatch.coefficient(2 * k))

        solution = {}
        for n in names:
            symbols = [unknowns[name] for name in names[n]]
            system = [sp.expand(e.subs(solution)) for e in equations[n]]
            found = sp.solve([e for e in system if e != 0], symbols, dict=True)
            if len(found) != 1 or set(found[0]) != set(symbols):
                raise ValueError(f"No EOB model gives this angle at {n}PN order.")
            solution.update({k: sp.factor(sp.expand(v)) for k, v in found[0].items()})
        model.coefficients = {
            **{name: solution[symbol] for name, symbol in unknowns.items()},
            "d1": sp.Integer(0),
            # The energy map is part of the definition of the angle
            **{f"alpha{n}": sp.Integer(0) for n in range(2, order + 1)},
            "alpha1": model.nu / 2,
        }
        return model

    def _mass_shell(self, order, L, gamma):
        """Squared radial momentum as a series in u, with L = p_phi^2 u^2.

        Parameters
        ----------
        order : int
            PM order, i.e. highest power of u.
        L : sympy.Symbol
            Symbol for p_phi^2 u^2.
        gamma : sympy.Symbol
            Effective energy.

        Returns
        -------
        TruncatedSeries
            Squared radial momentum.
        """
        u, p_r = sp.Dummy("u", positive=True), sp.Dummy("p_r")
        A = self.A(u).truncate(u, order).to_series(u, order)
        D = self.D(u).truncate(u, order).to_series(u, order)
        Q = sp.Poly(self.Q(u, p_r).expr, p_r)
        geodesic = gamma**2 / A - 1 - L
        p_r2 = geodesic * D / A
        # Q starts at u^2, so that each iteration gains two orders
        for _ in range(order // 2):
            correction = 0
            for (power,), coefficient in Q.terms():
                correction = p_r2 ** (power // 2) * coefficient + correction
            p_r2 = (geodesic - correction) * D / A
        return p_r2.truncate(order)

    def scattering_angle(self, order=None, gamma="gamma", j="j"):
        r"""Scattering angle, as a PM expansion.

        Parameters
        ----------
        order : int, optional
            PM order, i.e. highest power of 1/j. By default, the highest one
            to which all the terms of the potentials contribute, n + 1 for a
            nPN model. The n-th PM coefficient is only accurate
            through the PN order of the model.
        gamma, j : str or sympy.Symbol, optional
            Effective energy per unit reduced mass, and angular momentum in
            units of :math:`G M \mu`.

        Returns
        -------
        AnalyticExpression
            Scattering angle of the model, exact in ``gamma``.
        """
        if any(name.endswith("_log") for name in self.coefficients):
            raise ValueError("Logarithms are not supported: use at most 3PN order.")
        order = self.order + 1 if order is None else order
        gamma, j = (sp.Symbol(s) if isinstance(s, str) else s for s in (gamma, j))
        L = sp.Dummy("L")
        angle = _angle_coefficients(self._mass_shell(order, L, gamma), L, gamma, order)
        return AnalyticExpression(sp.Add(*[c / j**n for n, c in enumerate(angle, 1)]))

    @staticmethod
    def _generating_terms(n):
        """Exponents (of P^2, n.P, u) of the nPN terms of G / (q.P).

        Parameters
        ----------
        n : int
            PN order.

        Returns
        -------
        list[tuple[int, int, int]]
            Exponents of each term.
        """
        # Without any 1/q, only the isotropic term is allowed
        terms = [(n, 0, 0)]
        for k in range(1, n + 1):
            terms += [(n - k - b, 2 * b, k) for b in range(n - k + 1)]
        return terms

    @staticmethod
    def _q_terms(n):
        """Exponents (of p_r, u) of the nPN terms of Q.

        Parameters
        ----------
        n : int
            PN order.

        Returns
        -------
        list[tuple[int, int]]
            Exponents of each term. Empty below 3PN.
        """
        return [(2 * k, n + 1 - k) for k in range(2, n)]

    @cached_property
    def coefficients(self):
        """Solution of the matching, as a ``{name: value}`` dictionary.

        Names are ``a<k>`` and ``d<k>`` for the coefficients of u^k in A and D,
        ``alpha<k>`` for the energy map, ``q_<i>_<j>`` for the coefficients of
        p_r^i u^j in Q, and ``g_<i>_<j>_<k>`` for the coefficients of
        (P^2)^i (n.P)^j / q^k in the generating function. The suffix ``_log``
        denotes the coefficient of the same term, times log(u) or log(1 / q).

        Returns
        -------
        dict[str, sympy.Expr]
            Coefficients of the potentials, the energy map and the generating
            function.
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
        """Solve for the nPN coefficients, given those of lower order.

        Parameters
        ----------
        n : int
            PN order.
        known : dict[str, sympy.Expr]
            Coefficients of lower order.

        Returns
        -------
        dict[str, sympy.Expr]
            Coefficients at nPN order.
        """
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
        value = {**known, **dict(zip(names, unknowns))}
        P2, nP, u, log_u, eps = (
            sp.Dummy(s) for s in ("P2", "nP", "u", "log_u", "1/c^2")
        )

        def coefficient(name):
            """Coefficient of a term, including its logarithm.

            At the only order where they appear, log(1 / q) = log(1 / R).
            """
            return value[name] + value.get(f"{name}_log", 0) * log_u

        def series(expr):
            return AnalyticExpression(sp.expand(expr)).to_series(eps, n)

        # G = (q.P) F(P^2, n.P, 1/q), with (n.P) = (q.P) / q
        F = 1 + sum(
            eps**k * coefficient(f"g_{i}_{j}_{m}") * P2**i * nP**j * u**m
            for k in range(1, n + 1)
            for i, j, m in self._generating_terms(k)
        )
        nP_F_nP = nP * sp.diff(F, nP)
        u_F_u = u * sp.diff(F, u) + sp.diff(F, log_u)
        F_P2 = series(sp.diff(F, P2))

        # p = dG/dq = Gs P + Gq n,  Q = dG/dP = q (Gs n + 2 F_P2 (n.P) P)
        Gs, Gq = series(F + nP_F_nP), series(-nP * (nP_F_nP + u_F_u))
        p2 = Gs**2 * P2 + Gs * Gq * (2 * nP) + Gq**2
        np2 = (Gs * nP + Gq) ** 2
        Q2 = Gs**2 + Gs * F_P2 * (4 * nP**2) + F_P2**2 * (4 * nP**2 * P2)
        Q_dot_P = (Gs + F_P2 * (2 * P2)) * nP
        U = Q2 ** sp.Rational(-1, 2) * u
        pr2 = Q_dot_P**2 / Q2

        # Powers of 1/R carry as many powers of 1/c^2 in the potentials
        one = AnalyticExpression(1).to_series(eps)
        U_powers = [one]
        for _ in range(n + 1):
            U_powers.append(U_powers[-1] * U * eps)

        # Effective side: A [1 + p_phi^2 u^2 + (A / D) p_r^2 + Q]
        A, D = (
            sum((U_powers[k] * coefficient(f"{letter}{k}") for k in terms), one)
            for letter, terms in (("a", range(1, n + 2)), ("d", range(1, n + 1)))
        )
        bracket = P2 - pr2 + A.truncate(n) / D * pr2
        for order in range(3, n + 1):
            for i, j in self._q_terms(order):
                term = U_powers[j] * coefficient(f"q_{i}_{j}") * eps ** (order - j)
                bracket = bracket + term * pr2 ** (i // 2)
        effective = A * (1 + bracket * eps)

        # Real side: (1 + H + alpha_1 H^2 + alpha_2 H^3 + ...)^2
        p2_powers, np2_powers = [one], [one]
        for _ in range(n + 1):
            p2_powers.append(p2_powers[-1] * p2)
            np2_powers.append(np2_powers[-1] * np2)
        H = 0
        for k, contribution in enumerate(self.hamiltonian_adm[: n + 1]):
            symbols = [
                _resolve_symbol(name, contribution) for name in ("p2", "np2", "u")
            ]
            contribution = contribution.subs(sp.log(symbols[2]), log_u)
            for (i, j, m), c in sp.Poly(contribution, *symbols).terms():
                term = p2_powers[i].truncate(n) * np2_powers[j]
                H = term * (c * u**m * eps ** (k + 1)) + H
        H = H.truncate(n + 1)
        mapped, H_power = 1 + H, H
        for k in range(1, n + 1):
            H_power = H_power * H
            mapped = mapped + H_power * value[f"alpha{k}"]

        # The matching is done on H_eff^2, at order 1/c^(2 n + 2)
        mismatch = (effective - mapped.truncate(n + 1) ** 2).truncate(n + 1)
        if mismatch.leading_power is not None and mismatch.leading_power <= n:
            raise ValueError("The Hamiltonian cannot be mapped at lower PN orders.")
        equations = sp.Poly(mismatch.coefficient(n + 1), P2, nP, u, log_u).coeffs()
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

        Returns
        -------
        list[sympy.Expr]
            One coefficient per PN order.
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
        if self.hamiltonian_adm is None:
            raise ValueError("Models without ADM input have no generating function.")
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
        """Coefficient of a term, including the one of its logarithm.

        Parameters
        ----------
        name : str
            Name of the coefficient, as in :attr:`coefficients`.
        log_u : sympy.Expr
            Logarithm that multiplies the ``_log`` coefficient.

        Returns
        -------
        sympy.Expr
            Total coefficient.
        """
        log_part = self.coefficients.get(f"{name}_log", sp.Integer(0))
        return self.coefficients[name] + log_part * log_u

    def _potential(self, letter, last, u):
        """Taylor-expanded metric potential.

        Parameters
        ----------
        letter : str
            ``"a"`` or ``"d"``.
        last : int
            Highest power of u.
        u : str or sympy.Expr
            Inverse separation.

        Returns
        -------
        AnalyticExpression
            Potential.
        """
        u = sp.Symbol(u) if isinstance(u, str) else sp.sympify(u)
        terms = [
            self._coefficient(f"{letter}{k}", sp.log(u)) * u**k
            for k in range(1, last + 1)
        ]
        expr = 1 + sum(terms)
        return AnalyticExpression(expr)

    def A(self, u="u"):
        """Potential A(u), Taylor expanded.

        Parameters
        ----------
        u : str or sympy.Symbol, optional
            Inverse separation.

        Returns
        -------
        AnalyticExpression
            Potential, through u^(n + 1) at nPN order.
        """
        return self._potential("a", self.order + 1, u)

    def D(self, u="u"):
        """Potential D(u) = A(u) B(u), Taylor expanded.

        Parameters
        ----------
        u : str or sympy.Symbol, optional
            Inverse separation.

        Returns
        -------
        AnalyticExpression
            Potential, through u^n at nPN order.
        """
        return self._potential("d", self.order, u)

    def Q(self, u="u", p_r="p_r"):
        """Non-geodesic term Q(u, p_r), which vanishes below 3PN.

        Parameters
        ----------
        u, p_r : str or sympy.Symbol, optional
            Inverse separation and radial momentum.

        Returns
        -------
        AnalyticExpression
            Non-geodesic term.
        """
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

        Parameters
        ----------
        u, p_r, p_phi : str or sympy.Symbol, optional
            Inverse separation and momenta.
        A, D : object, optional
            Potentials to use in place of the Taylor-expanded ones, see
            :meth:`effective_hamiltonian`.

        Returns
        -------
        AnalyticExpression
            Unexpanded Hamiltonian, including the rest mass.
        """
        h_eff = self.effective_hamiltonian(u, p_r, p_phi, A=A, D=D).expr
        return AnalyticExpression(sp.sqrt(1 + 2 * self.nu * (h_eff - 1)) / self.nu)

    @cached_property
    def _circular(self):
        """Series in x of (E - M) / mu and p_phi sqrt(x), and the symbol x.

        Returns
        -------
        tuple[AnalyticExpression, AnalyticExpression, sympy.Symbol]
            Energy, angular momentum, and their variable.
        """
        n, half = self.order, sp.Rational(1, 2)
        u, x = sp.Symbol("u", positive=True), sp.Symbol("x", positive=True)

        # p_phi^2 u = -A' / (2 A + u A'). A is known to one order more than what
        # is needed here, and this is just enough for the energy
        A = self.A(u).to_series(u, n + 1)
        dA = self.A(u).diff(u).to_series(u, n)
        j2u = -dA / (2 * A + dA * u)

        # H_eff^2 = A (1 + p_phi^2 u^2), then the energy map
        h_eff = (A * (1 + j2u * u)) ** half
        h = (1 + (h_eff - 1) * 2 * self.nu) ** half

        # Omega = A p_phi u^2 / (h H_eff), hence x / u = (...)^(1/3)
        ratio = (A**2 * j2u / (h * h_eff) ** 2) ** sp.Rational(1, 3)

        def compose(series, t):
            """Series in x of a series in u, with u = x t(x).

            Logarithms appear at the last order only, where log(u) = log(x).
            """
            out, power, last = 0, AnalyticExpression(1).to_series(x), 0
            for k, c in series.coefficients.items():
                for _ in range(last, int(k)):
                    power = power * t * x
                last = int(k)
                out = power * c.subs(sp.log(u), sp.log(x)) + out
            return out.truncate(series.order)

        # Invert x = u ratio(u). Each iteration gains one order
        t = AnalyticExpression(1).to_series(x)
        for k in range(1, n + 1):
            t = 1 / compose(ratio.truncate(k), t)

        energy = compose((h - 1) / self.nu, t)
        momentum = (compose(j2u, t) / t) ** half
        return energy.to_expression(), momentum.to_expression(), x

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

        Parameters
        ----------
        ell, emm : int
            Mode indices.
        x, delta : str or sympy.Symbol, optional
            Frequency variable and mass difference.
        include_delta : bool, optional
            Whether the modes with odd ``emm`` contain ``delta``. Default is
            True.

        Returns
        -------
        AnalyticExpression
            Newtonian prefactor.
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

        Parameters
        ----------
        ell, emm : int
            Mode indices.
        x : str or sympy.Symbol, optional
            Frequency variable.

        Returns
        -------
        AnalyticExpression
            Complex series in ``x``, through the order of the model.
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
        residual = residual.to_series(x, order)
        lead = residual.coefficients.get(0, sp.Integer(0))
        if residual.leading_power != 0 or lead.has(sp.I):
            raise ValueError(
                "The leading term of the residual must be real and nonzero."
            )
        logarithm = (residual / lead).log().to_expression()
        real = logarithm.subs(sp.I, 0)
        phase = ((logarithm - real) / sp.I).expand()
        amplitude = real.to_series(x, order).exp() * lead
        return amplitude.to_expression(), phase
