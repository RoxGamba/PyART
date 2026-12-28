r"""Factorization of circular PN waveform modes.

Following Damour, Iyer and Nagar (https://arxiv.org/abs/0811.2069), a mode is
written as

.. math::

    h_{\ell m} = h_{\ell m}^{N}\,\hat S_{\rm eff}\,T_{\ell m}\,
                 \times \mathrm{residual}, \qquad
    \mathrm{residual} = f_{\ell m}\,e^{i\delta_{\ell m}} .

:func:`factorize_mode` divides a PN-expanded mode by any subset of the known
factors, and returns what is left. How to resum the residual is up to the
user, as conventions differ among modes (odd m, spins, tides) and models.
Geometric units (G = c = M = 1) are used throughout.
"""

import warnings

import sympy as sp

from .expr import AnalyticExpression, _resolve_symbol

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


# Series are handled below as lists of coefficients of v^0, v^1, ..., v^n, with
# v = sqrt(x). This is much faster than general purpose series expansions.


def _series_mul(a, b):
    """Product of two series of the same length."""
    return [
        sp.expand(sp.Add(*[a[i] * b[k - i] for i in range(k + 1)]))
        for k in range(len(a))
    ]


def _series_pow(a, exponent):
    """Power of a series that starts with 1 (J.C.P. Miller's recurrence)."""
    out = [sp.Integer(1)]
    for k in range(1, len(a)):
        total = sp.Add(
            *[(exponent * i - k + i) * a[i] * out[k - i] for i in range(1, k + 1)]
        )
        out.append(sp.expand(total / k))
    return out


def _series_exp(a):
    """Exponential of a series without constant term."""
    out = [sp.Integer(1)]
    for k in range(1, len(a)):
        total = sp.Add(*[i * a[i] * out[k - i] for i in range(1, k + 1)])
        out.append(sp.expand(total / k))
    return out


def _series_log(a):
    """Logarithm of a series that starts with 1."""
    out = [sp.Integer(0)]
    for k in range(1, len(a)):
        total = sp.Add(*[i * out[i] * a[k - i] for i in range(1, k)])
        out.append(sp.expand(a[k] - total / k))
    return out


def _tail_series(ell, emm, energy):
    r"""Series of the tail factor, relative to the phase used in PN modes.

    PN modes are given with respect to a phase that absorbs the logarithms of
    the frequency, :math:`\psi = \varphi - 2 E \Omega \ln(\Omega / \Omega_0)`
    with :math:`\Omega_0 = e^{11/12 - \gamma_E} / (4 r_0)`. These logarithms, and
    the scale :math:`r_0`, then cancel with those of the tail factor.
    """
    n = len(energy) - 1
    khat = ([sp.Integer(0)] * 3 + [emm * e for e in energy])[: n + 1]
    z = [-2 * sp.I * k for k in khat]

    # log[Gamma(ell + 1 + z) / Gamma(ell + 1)] = sum_k psi^(k - 1)(ell + 1) z^k / k!
    linear = (
        sp.harmonic(ell)
        - sp.EulerGamma
        + sp.pi * sp.I / 2
        - (sp.Rational(11, 12) - sp.EulerGamma + sp.log(sp.Rational(emm, 2)))
    )
    exponent = [sp.expand(linear * zi) for zi in z]
    power, k = z, 1
    while 3 * (k + 1) <= n:
        power, k = _series_mul(power, z), k + 1
        polygamma = sp.zeta(k) - sp.harmonic(ell, k)
        exponent = [
            sp.expand(e + sp.Integer(-1) ** k * polygamma * p / k)
            for e, p in zip(exponent, power)
        ]
    return _series_exp(exponent)


class _HalfPowerSeries:
    """Conversion between expressions in ``x`` and series in ``sqrt(x)``."""

    def __init__(self, x):
        self.x = x
        self.v = sp.Dummy("v", positive=True)
        self.log_x = sp.Dummy("log_x", real=True)

    def read(self, expr, label, n=None):
        """Return the ``{power of v: coefficient}`` map of an expression.

        If ``n`` is given, return the list of coefficients through ``v^n``.
        """
        expr = sp.sympify(getattr(expr, "expr", expr))
        # Expand logarithms of products, such as log(16 x)
        expr = expr.replace(
            lambda e: isinstance(e, sp.log) and e.has(self.x),
            lambda e: sp.expand_log(e, force=True),
        )
        expr = sp.expand(expr).subs(sp.log(self.x), self.log_x)
        coefficients = {}
        for term in sp.Add.make_args(sp.expand(expr.subs(self.x, self.v**2))):
            coefficient, power = term.as_independent(self.v)
            exponent = power.as_base_exp()[1] if power != 1 else sp.Integer(0)
            if not exponent.is_Integer or power != self.v**exponent:
                raise ValueError(f"The {label} is not a series in sqrt({self.x}).")
            exponent = int(exponent)
            coefficients[exponent] = coefficients.get(exponent, 0) + coefficient
        coefficients = {k: c for k, c in coefficients.items() if sp.expand(c) != 0}
        if n is None:
            return coefficients
        if any(k < 0 for k in coefficients):
            raise ValueError(f"The {label} contains negative powers of {self.x}.")
        return [coefficients.get(k, sp.Integer(0)) for k in range(n + 1)]

    def write(self, coefficients):
        """Return the expression in ``x`` of a list of coefficients."""
        expr = sp.Add(
            *[c * self.x ** sp.Rational(k, 2) for k, c in enumerate(coefficients)]
        )
        expr = expr.subs(self.log_x, sp.log(self.x))
        return AnalyticExpression(expr, var=None if expr.free_symbols else self.x)


def _half_orders(order):
    """Number of powers of ``sqrt(x)`` in a PN order."""
    n = 2 * sp.sympify(order)
    if not n.is_Integer or n < 0:
        raise ValueError("The PN order must be a non-negative multiple of 1/2.")
    return int(n)


def tail_series(ell, emm, energy=0, order=3, x="x"):
    r"""PN expansion of the tail factor, for use with PN-expanded modes.

    Unlike :func:`tail_factor`, it does not contain the logarithm of the
    frequency, which PN modes absorb in the phase :math:`\psi`.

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
    n = _half_orders(order)
    energy = sp.sympify(getattr(energy, "expr", energy))
    series = _HalfPowerSeries(_resolve_symbol(x, energy))
    total = series.read(1 + energy, "energy", n)
    return series.write(_tail_series(ell, emm, total))


def factorize_mode(hlm, factors, order=3, x="x"):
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
    n = _half_orders(order)
    hlm = sp.sympify(getattr(hlm, "expr", hlm))
    series = _HalfPowerSeries(_resolve_symbol(x, hlm))

    start, prefactor, inverse = 0, sp.Integer(1), None
    for i, factor in enumerate(factors):
        label = f"factor number {i + 1}"
        known = series.read(factor, label)
        if not known:
            raise ValueError(f"The {label} vanishes.")
        lead = min(known)
        start += lead
        prefactor *= known[lead]
        relative = [
            sp.expand(sp.cancel(known.get(lead + k, 0) / known[lead]))
            for k in range(n + 1)
        ]
        power = _series_pow(relative, -1)
        inverse = power if inverse is None else _series_mul(inverse, power)

    known = series.read(hlm, "mode")
    if known and min(known) < start:
        raise ValueError("The factors are of higher order than the mode.")
    if known and max(known) < start + n:
        warnings.warn(
            f"The mode has no terms beyond relative "
            f"{sp.Rational(max(known) - start, 2)}PN order: the residual is "
            "incomplete at higher orders, unless they vanish.",
            stacklevel=2,
        )
    coefficients = [known.get(start + k, sp.Integer(0)) for k in range(n + 1)]
    if inverse is not None:
        coefficients = _series_mul(coefficients, inverse)

    # The mass ratio can appear in the denominator (e.g. 1 - 3 nu)
    residual = []
    for coefficient in coefficients:
        coefficient = sp.expand(coefficient / prefactor)
        if sp.fraction(sp.together(coefficient))[1].free_symbols:
            coefficient = sp.cancel(sp.together(coefficient))
            numerator, denominator = sp.fraction(coefficient)
            if not denominator.free_symbols:
                coefficient = sp.expand(numerator / denominator)
        residual.append(coefficient)
    return series.write(residual)


def amplitude_and_phase(residual, order=3, x="x"):
    r"""Split a residual into its amplitude and its phase, both PN expanded.

    All symbols are assumed to be real. The amplitude can then be resummed as
    needed; for instance, ``(f ** Rational(1, ell)).truncate(x, order)`` gives
    :math:`\rho_{\ell m}`.

    Parameters
    ----------
    residual : AnalyticExpression or sympy.Expr
        Series in ``x`` with a real, nonzero leading term of order zero.
    order : int or sympy.Rational, optional
        PN order. Default is 3.
    x : str or sympy.Symbol, optional
        PN expansion variable.

    Returns
    -------
    tuple[AnalyticExpression, AnalyticExpression]
        :math:`f` and :math:`\delta`, such that the residual is
        :math:`f e^{i\delta}`.
    """
    n = _half_orders(order)
    residual = sp.sympify(getattr(residual, "expr", residual))
    series = _HalfPowerSeries(_resolve_symbol(x, residual))
    coefficients = series.read(residual, "residual", n)
    lead = coefficients[0]
    if lead == 0 or lead.has(sp.I):
        raise ValueError("The leading term of the residual must be real and nonzero.")
    logarithm = _series_log(
        [sp.expand(sp.cancel(c / lead)) if c != 0 else c for c in coefficients]
    )
    real = [c.subs(sp.I, 0) for c in logarithm]
    phase = [sp.expand((c - r) / sp.I) for c, r in zip(logarithm, real)]
    amplitude = [sp.expand(lead * c) for c in _series_exp(real)]
    return series.write(amplitude), series.write(phase)
