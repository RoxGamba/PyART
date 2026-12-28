r"""Algorithmic construction of nonspinning EOB models from PN results.

The class :class:`EOB` maps a PN-expanded ADM Hamiltonian to an effective
one-body Hamiltonian, and factorizes waveform modes accordingly. The mapping
follows Buonanno and Damour (https://arxiv.org/abs/gr-qc/9811091) and Damour,
Jaranowski and Schaefer (https://arxiv.org/abs/gr-qc/0005034).

Variables are rescaled: distances are in units of the total mass M, linear
momenta in units of the reduced mass mu, angular momenta in units of M * mu,
with G = c = 1.
"""

from functools import cached_property

import sympy as sp

from .expr import AnalyticExpression, _resolve_symbol
from .factorization import _series_mul, _series_pow, factorize_mode


def adm_hamiltonian(order=3, p2="p2", np2="np2", u="u", nu="nu"):
    """Nonspinning ADM Hamiltonian in the center-of-mass frame.

    Parameters
    ----------
    order : int, optional
        PN order, from 0 to 3. Default is 3.
    p2, np2, u, nu : str or sympy.Symbol, optional
        Symbols for the squared momentum, the squared radial momentum, the
        inverse separation, and the symmetric mass ratio.

    Returns
    -------
    list[sympy.Expr]
        Contributions to (H - M) / mu at each PN order, Eqs. (4.27) of
        gr-qc/0005034 with vanishing static ambiguity parameter.
    """
    if order not in range(4):
        raise ValueError("The ADM Hamiltonian is available for PN orders 0 to 3.")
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
    return [newtonian, first, second, third][: order + 1]


# PN series are lists of coefficients of 1/c^0, 1/c^2, ... Their coefficients
# belong to a polynomial ring, which makes the matching very fast.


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

    Parameters
    ----------
    order : int, optional
        PN order. Default is 2.
    nu : str or sympy.Symbol, optional
        Symmetric mass ratio.
    hamiltonian : list[sympy.Expr] or None, optional
        PN contributions to the ADM Hamiltonian (H - M) / mu, as polynomials
        in symbols named ``p2``, ``np2`` and ``u``. The default is
        :func:`adm_hamiltonian`, available through 3PN.

    Examples
    --------
    >>> eob = EOB(order=2)
    >>> eob.A("u")                          # 1 - 2 u + 2 nu u^3
    >>> eob.D("u")                          # 1 - 6 nu u^2
    >>> eob.circular_energy("x")            # PN-expanded binding energy
    """

    def __init__(self, order=2, nu="nu", hamiltonian=None):
        self.nu = sp.Symbol(nu) if isinstance(nu, str) else nu
        if not isinstance(order, int) or order < 0:
            raise ValueError("The PN order must be a non-negative integer.")
        self.order = order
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
        (P^2)^i (n.P)^j / q^k in the generating function.
        """
        known = {"a1": sp.Integer(-2)}
        if self.order >= 1:
            known["d1"] = sp.Integer(0)
        for n in range(1, self.order + 1):
            known.update(self._match(n, known))
        return known

    def _match(self, n, known):
        """Solve for the nPN coefficients, given those of lower order."""
        names = [f"a{n + 1}", f"alpha{n}"] + ([f"d{n}"] if n > 1 else [])
        names += ["q_{}_{}".format(*t) for t in self._q_terms(n)]
        names += ["g_{}_{}_{}".format(*t) for t in self._generating_terms(n)]
        unknowns = [sp.Dummy(name) for name in names]

        P2, nP, u = (sp.Dummy(s) for s in ("P2", "nP", "u"))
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
        ring = sp.QQ[tuple([P2, nP, u] + unknowns + parameters + constants)]
        elem = ring.from_sympy
        value = {name: elem(sp.expand(v)) for name, v in known.items()}
        value.update({name: elem(s) for name, s in zip(names, unknowns)})
        P2, nP, u = elem(P2), elem(nP), elem(u)
        zero, one = ring.zero, ring.one
        size = n + 2  # the matching is done on H_eff^2, at order 1/c^(2 n + 2)

        def pad(series):
            return (list(series) + [zero] * size)[:size]

        # G = (q.P) F(P^2, n.P, 1/q), with (n.P) = (q.P) / q
        F, P2_F_P2, nP_F_nP, u_F_u = ([zero] * size for _ in range(4))
        F_P2 = [zero] * size
        F[0] = one
        for k in range(1, n + 1):
            for i, j, m in self._generating_terms(k):
                term = value[f"g_{i}_{j}_{m}"] * P2**i * nP**j * u**m
                F[k] += term
                P2_F_P2[k] += term * i
                nP_F_nP[k] += term * j
                u_F_u[k] += term * m
                if i:
                    F_P2[k] += (
                        value[f"g_{i}_{j}_{m}"] * i * P2 ** (i - 1) * nP**j * u**m
                    )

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
                out = [o + value[f"{letter}{k}"] * t for o, t in zip(out, term)]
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
                bracket = [b + value[f"q_{i}_{j}"] * t for b, t in zip(bracket, term)]
        effective = _mul(A, [o + b for o, b in zip(pad([one]), _shift(bracket))])

        # Real side: (1 + H + alpha_1 H^2 + alpha_2 H^3 + ...)^2
        H = [zero] * size
        for k, contribution in enumerate(self.hamiltonian_adm[: n + 1]):
            symbols = [
                _resolve_symbol(name, contribution) for name in ("p2", "np2", "u")
            ]
            for (i, j, m), c in sp.Poly(contribution, *symbols).terms():
                term = pad([elem(sp.expand(c)) * u**m])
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
        generators = [ring.to_sympy(g) for g in (P2, nP, u)]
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
                bracket += self.coefficients[f"g_{i}_{j}_{k}"] * P2**i * nP**j / q**k
        return AnalyticExpression(q * nP * bracket)

    # ------------------------------------------------------------------
    # Effective one-body dynamics
    # ------------------------------------------------------------------
    def _potential(self, letter, last, u):
        """Taylor-expanded metric potential."""
        u = sp.Symbol(u) if isinstance(u, str) else sp.sympify(u)
        expr = 1 + sum(
            self.coefficients[f"{letter}{k}"] * u**k for k in range(1, last + 1)
        )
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
        for n in range(3, self.order + 1):
            for i, j in self._q_terms(n):
                expr += self.coefficients[f"q_{i}_{j}"] * p_r**i * u**j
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
        """Coefficients, in powers of x, of (E - M) / mu and p_phi sqrt(x)."""
        # Series in u. A is known to one order more than what is needed for the
        # angular momentum, and this is just enough for the energy.
        n = self.order
        a = [sp.Integer(1)] + [self.coefficients[f"a{k}"] for k in range(1, n + 2)]
        # p_phi^2 u = -A' / (2 A + u A')
        dA = [(k + 1) * a[k + 1] / a[1] for k in range(n + 1)]
        denominator = [(2 + k) * a[k] / 2 for k in range(n + 1)]
        j2u = [sp.expand(c) for c in _series_mul(dA, _series_pow(denominator, -1))]

        # H_eff^2 = A (1 + p_phi^2 u^2), then the energy map
        h_eff = _series_pow(_series_mul(a, [sp.Integer(1)] + j2u), sp.Rational(1, 2))
        h2 = [sp.Integer(1)] + [2 * self.nu * c for c in h_eff[1:]]
        h = _series_pow(h2, sp.Rational(1, 2))
        energy = [c / self.nu for c in h]  # the constant term is not used

        # Omega = A p_phi u^2 / (h H_eff), hence x / u = (...)^(1/3)
        ratio = _series_mul(_series_mul(a[: n + 1], a[: n + 1]), j2u)
        for factor in (h[: n + 1], h_eff[: n + 1]):
            ratio = _series_mul(ratio, _series_pow(factor, -2))
        ratio = _series_pow(ratio, sp.Rational(1, 3))

        def compose(coefficients, t):
            """Series in x of sum_k c_k u^k, with u = x t(x)."""
            out = [sp.Integer(0)] * (n + 1)
            power = [sp.Integer(1)] + [sp.Integer(0)] * n
            for k, c in enumerate(coefficients):
                for i in range(n + 1 - k):
                    out[i + k] += c * power[i]
                power = _series_mul(power, t)
            return [sp.expand(o) for o in out]

        # Invert x = u ratio(u). Each iteration gains one order
        t = [sp.Integer(1)] + [sp.Integer(0)] * n
        for _ in range(n):
            t = _series_pow(compose(ratio, t), -1)

        # Pull out one power of u, so that no order is lost
        e_x = _series_mul(compose(energy[1:], t), t)
        j_x = _series_pow(
            _series_mul(compose(j2u, t), _series_pow(t, -1)), sp.Rational(1, 2)
        )
        return e_x, j_x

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
        terms = [
            sp.expand(self.nu * c) * x ** (k + 1)
            for k, c in enumerate(self._circular[0])
        ]
        return AnalyticExpression(sp.Add(*terms))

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
        terms = [
            sp.expand(self.nu * c) * x ** sp.Rational(2 * k - 1, 2)
            for k, c in enumerate(self._circular[1])
        ]
        return AnalyticExpression(sp.Add(*terms))

    # ------------------------------------------------------------------
    # Waveform
    # ------------------------------------------------------------------
    def factorize_mode(self, ell, emm, hlm, order=None, x="x"):
        """Factorize a circular waveform mode, with the energetics of this model.

        Parameters
        ----------
        ell, emm : int
            Mode indices.
        hlm : AnalyticExpression or sympy.Expr
            PN-expanded mode in geometric units, for instance from PNPedia.
        order : int or sympy.Rational, optional
            PN order relative to the leading order of the mode. By default,
            and at most, that of the model.
        x : str or sympy.Symbol, optional
            Expansion variable of the mode.

        Returns
        -------
        FactorizedMode
            See :func:`PyART.analytic.factorization.factorize_mode`.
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
        return factorize_mode(
            ell,
            emm,
            expr,
            energy=self.circular_energy(x),
            angular_momentum=self.circular_angular_momentum(x),
            order=order,
            x=x,
            nu=self.nu,
        )
