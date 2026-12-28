r"""Factorization of circular, nonspinning PN waveform modes.

Following Damour, Iyer and Nagar (https://arxiv.org/abs/0811.2069), each mode
is written as

.. math::

    h_{\ell m} = h_{\ell m}^{N}\,\hat S_{\rm eff}\,T_{\ell m}\,
                 e^{i\delta_{\ell m}}\,(\rho_{\ell m})^\ell .

This module works with the amplitudes; the residual phases
:math:`\delta_{\ell m}` are not computed. Geometric units (G = c = M = 1) are
used throughout.
"""

from dataclasses import dataclass

import sympy as sp

from .expr import AnalyticExpression, _resolve_symbol


@dataclass(frozen=True)
class FactorizedMode:
    r"""Factors of the amplitude of a waveform mode, as series in ``x``.

    Attributes
    ----------
    ell, emm : int
        Mode indices.
    newtonian : AnalyticExpression
        Leading-order term of the mode (it can be complex).
    amplitude : AnalyticExpression
        PN-expanded amplitude, normalized to the leading order.
    source : AnalyticExpression
        Effective source: the effective energy if ``ell + emm`` is even, the
        angular momentum normalized to its Newtonian value if it is odd.
    tail_squared : AnalyticExpression
        Squared modulus of the tail factor.
    f : AnalyticExpression
        Residual amplitude.
    rho : AnalyticExpression
        Residual amplitude to the power ``1 / ell``.
    """

    ell: int
    emm: int
    newtonian: AnalyticExpression
    amplitude: AnalyticExpression
    source: AnalyticExpression
    tail_squared: AnalyticExpression
    f: AnalyticExpression
    rho: AnalyticExpression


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


# Series are handled below as lists of coefficients of v^0, v^1, ..., v^n, with
# v = sqrt(x). This is much faster than general purpose series expansions.


def _tidy(coefficient):
    """Bring a coefficient, rational in the mass ratio, to a normal form."""
    coefficient = sp.cancel(sp.together(sp.expand(coefficient)))
    numerator, denominator = sp.fraction(coefficient)
    if denominator.free_symbols:
        return coefficient
    return sp.expand(numerator / denominator)


def _series_mul(a, b):
    """Product of two series of the same length."""
    return [
        _tidy(sp.Add(*[a[i] * b[k - i] for i in range(k + 1)])) for k in range(len(a))
    ]


def _series_pow(a, exponent):
    """Power of a series that starts with 1 (J.C.P. Miller's recurrence)."""
    out = [sp.Integer(1)]
    for k in range(1, len(a)):
        total = sp.Add(
            *[(exponent * i - k + i) * a[i] * out[k - i] for i in range(1, k + 1)]
        )
        out.append(_tidy(total / k))
    return out


def _tail_squared_series(ell, emm, energy):
    """Series of the squared modulus of the tail factor."""
    n = len(energy) - 1
    khat = ([sp.Integer(0)] * 3 + [emm * e for e in energy])[: n + 1]

    # z / (1 - exp(-z)) = 1 + z / 2 + sum_i B_i z^i / i!
    z = [4 * sp.pi * k for k in khat]
    one = [sp.Integer(1)] + [sp.Integer(0)] * n
    out = [o + zi / 2 for o, zi in zip(one, z)]
    power, i = z, 1
    while 3 * (i + 1) <= n:
        power, i = _series_mul(power, z), i + 1
        out = [o + sp.bernoulli(i) / sp.factorial(i) * p for o, p in zip(out, power)]

    khat2 = _series_mul(khat, khat)
    for s in range(1, ell + 1):
        factor = [o + sp.Rational(4, s**2) * k for o, k in zip(one, khat2)]
        out = _series_mul(out, factor)
    return out


class _HalfPowerSeries:
    """Conversion between expressions in ``x`` and series in ``sqrt(x)``."""

    def __init__(self, x):
        self.x = x
        self.v = sp.Dummy("v", positive=True)
        self.log_x = sp.Dummy("log_x", real=True)

    def read(self, expr, label):
        """Return the ``{power of v: coefficient}`` map of an expression."""
        expr = sp.expand(expr).subs(sp.log(self.x), self.log_x)
        coefficients = {}
        for term in sp.Add.make_args(sp.expand(expr.subs(self.x, self.v**2))):
            coefficient, power = term.as_independent(self.v)
            exponent = power.as_base_exp()[1] if power != 1 else sp.Integer(0)
            if not exponent.is_Integer or power != self.v**exponent:
                raise ValueError(f"The {label} is not a series in sqrt({self.x}).")
            exponent = int(exponent)
            coefficients[exponent] = coefficients.get(exponent, 0) + coefficient
        return {k: c for k, c in coefficients.items() if sp.expand(c) != 0}

    def write(self, coefficients):
        """Return the expression in ``x`` of a list of coefficients."""
        expr = sp.Add(
            *[c * self.x ** sp.Rational(k, 2) for k, c in enumerate(coefficients)]
        )
        return AnalyticExpression(expr.subs(self.log_x, sp.log(self.x)))


def factorize_mode(
    ell, emm, hlm, energy, angular_momentum=None, order=3, x="x", nu="nu"
):
    r"""Factorize the amplitude of a circular, nonspinning waveform mode.

    Parameters
    ----------
    ell, emm : int
        Mode indices, with ``emm > 0``.
    hlm : AnalyticExpression or sympy.Expr
        PN-expanded mode, without the phase factor
        :math:`e^{-i m \psi}`, in geometric units.
    energy : AnalyticExpression or sympy.Expr
        Binding energy :math:`E - M` along circular orbits, in units of the
        total mass.
    angular_momentum : AnalyticExpression or sympy.Expr, optional
        Orbital angular momentum along circular orbits. Its normalization is
        irrelevant. Needed only if ``ell + emm`` is odd.
    order : int or sympy.Rational, optional
        PN order, relative to the leading order of the mode. Default is 3.
    x : str or sympy.Symbol, optional
        PN expansion variable, :math:`x = (M\Omega)^{2/3}`.
    nu : str or sympy.Symbol, optional
        Symmetric mass ratio.

    Returns
    -------
    FactorizedMode
        The factors, all expanded in ``x`` through the requested order.

    Raises
    ------
    ValueError
        If the inputs are not known to the requested order, or if the angular
        momentum is needed and missing.

    Examples
    --------
    >>> pn = PNPedia("./PNPedia", download=True)
    >>> get = lambda name: pn.get_pn_quantity(name, geometric_units=True)
    >>> mode = factorize_mode(
    ...     2, 2,
    ...     get("h_2_2_circular_nonspinning_without_waveform"),
    ...     get("energy_circular_nonspinning_binding"),
    ... )
    >>> mode.rho.series_to_latex("x")
    """
    if not 0 < emm <= ell:
        raise ValueError("Modes must have 0 < emm <= ell.")
    n = 2 * sp.sympify(order)
    if not n.is_Integer or n < 0:
        raise ValueError("The PN order must be a non-negative multiple of 1/2.")
    n = int(n)

    hlm, energy, angular_momentum = (
        None if q is None else sp.sympify(getattr(q, "expr", q))
        for q in (hlm, energy, angular_momentum)
    )
    x = _resolve_symbol(x, energy)
    nu = _resolve_symbol(nu, energy)
    series = _HalfPowerSeries(x)

    def normalized(expr, label):
        """Leading term of a series, and its coefficients relative to it."""
        known = series.read(expr, label)
        if not known:
            raise ValueError(f"The {label} vanishes.")
        start = min(known)
        if max(known) - start < n:
            raise ValueError(
                f"The {label} is known only through relative "
                f"{sp.Rational(max(known) - start, 2)}PN order."
            )
        lead = known[start]
        relative = [_tidy(known.get(start + k, 0) / lead) for k in range(n + 1)]
        return lead * x ** sp.Rational(start, 2), relative

    # Amplitude, normalized to the leading order
    newtonian, h_hat = normalized(hlm, f"({ell},{emm}) mode")
    real = [c.subs(sp.I, 0) for c in h_hat]
    imag = [sp.expand((c - r) / sp.I) for c, r in zip(h_hat, real)]
    modulus2 = [a + b for a, b in zip(_series_mul(real, real), _series_mul(imag, imag))]

    # Effective source
    known_energy = series.read(energy, "energy")
    if max(known_energy, default=0) < n:
        raise ValueError(
            f"The energy is known only through x^{max(known_energy, default=0) // 2}."
        )
    e_series = [known_energy.get(k, sp.Integer(0)) for k in range(n + 1)]
    if (ell + emm) % 2 == 0:
        e_hat = [_tidy(e / nu) for e in e_series]
        source = [e + nu * e2 / 2 for e, e2 in zip(e_hat, _series_mul(e_hat, e_hat))]
        source[0] += 1
    elif angular_momentum is None:
        raise ValueError("Modes with odd ell + emm need the angular momentum.")
    else:
        _, source = normalized(angular_momentum, "angular momentum")

    # Tail factor: it depends on the total energy
    total_energy = [sp.Integer(1) + e_series[0]] + e_series[1:]
    tail2 = _tail_squared_series(ell, emm, total_energy)

    # Residual amplitude
    source2 = _series_mul(source, source)
    f2 = _series_mul(modulus2, _series_pow(_series_mul(source2, tail2), -1))

    return FactorizedMode(
        ell=ell,
        emm=emm,
        newtonian=AnalyticExpression(newtonian),
        amplitude=series.write(_series_pow(modulus2, sp.Rational(1, 2))),
        source=series.write(source),
        tail_squared=series.write(tail2),
        f=series.write(_series_pow(f2, sp.Rational(1, 2))),
        rho=series.write(_series_pow(f2, sp.Rational(1, 2 * ell))),
    )
