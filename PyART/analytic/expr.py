import warnings
from fractions import Fraction
from math import gcd, inf, lcm

import numpy as np
import sympy as sp
from sympy.polys.orderings import lex
from sympy.polys.polyutils import parallel_dict_from_expr
from sympy.polys.rings import PolyRing


# ---------------------------------------------------------------------------
# Module-level utilities
# ---------------------------------------------------------------------------
def _is_sympy(x):
    """Return whether an object contains SymPy-compatible symbolic values.

    Parameters
    ----------
    x : object
        Object or nested container to inspect.

    Returns
    -------
    bool
        ``True`` when ``x`` or one of its elements is symbolic.
    """
    if isinstance(x, (sp.Basic, sp.Expr, AnalyticExpression)):
        return True
    if isinstance(x, (list, tuple, np.ndarray)):
        return any(_is_sympy(i) for i in x)
    return False


def _resolve_symbol(var, expr=None):
    """Return the symbol that ``var`` refers to within an expression.

    SymPy symbols that share a name but not their assumptions are different
    objects: ``Symbol("x")`` never matches ``Symbol("x", positive=True)``.
    Names given as strings are therefore looked up among the free symbols of
    ``expr``, rather than converted to a new symbol.

    Parameters
    ----------
    var : str or sympy.Symbol
        Name or symbol to resolve.
    expr : object, optional
        SymPy expression whose free symbols are searched.

    Returns
    -------
    sympy.Symbol
        The matching symbol of ``expr``, or a plain symbol when a name has no
        match. Symbols are returned unchanged.

    Raises
    ------
    ValueError
        If several symbols of ``expr`` have the requested name.
    """
    free_symbols = getattr(expr, "free_symbols", set())
    name = var if isinstance(var, str) else getattr(var, "name", None)
    matches = [symbol for symbol in free_symbols if symbol.name == name]

    if not isinstance(var, str):
        if matches and var not in matches:
            warnings.warn(
                f"The expression contains a symbol named '{name}', but with "
                "assumptions that differ from those of the one requested. "
                "The two are different for SymPy; pass the name as a string "
                "to match by name.",
                stacklevel=3,
            )
        return var

    if len(matches) > 1:
        raise ValueError(
            f"Several symbols named '{name}', with different assumptions, "
            "appear in the expression. Pass the symbol itself."
        )
    return matches[0] if matches else sp.symbols(var)


def _unwrap(obj):
    """Return the SymPy expression of a wrapper, a series or any other object.

    Parameters
    ----------
    obj : object
        :class:`AnalyticExpression`, :class:`TruncatedSeries`, or anything that
        SymPy can convert.

    Returns
    -------
    sympy.Expr
        Unwrapped expression.
    """
    return sp.sympify(getattr(obj, "expr", obj))


def _to_fraction(number):
    """Convert a rational number to a fraction, which is faster to operate on.

    Parameters
    ----------
    number : object
        Python or SymPy number, or string.

    Returns
    -------
    fractions.Fraction
        The same number.
    """
    number = sp.Rational(number)
    return Fraction(int(number.p), int(number.q))


def _split_sign(coefficient):
    """Split a coefficient into a sign and a remainder, for display.

    Parameters
    ----------
    coefficient : sympy.Expr
        Nonzero coefficient.

    Returns
    -------
    tuple[str, sympy.Expr]
        ``"+"`` or ``"-"``, and the coefficient without that sign. Sums whose
        terms are mostly negative absorb it instead.
    """
    number, rest = coefficient.as_coeff_Mul()
    factors = [] if rest == 1 else list(sp.Mul.make_args(rest))
    for i, factor in enumerate(factors):
        if number < 0 and factor.is_Add:
            negative = sum(t.could_extract_minus_sign() for t in factor.args)
            if 2 * negative > len(factor.args):
                factors[i], number = sp.expand(-factor), -number
    if abs(number) != 1 or not factors:
        factors.insert(0, abs(number))
    # Unevaluated, or numerical factors would be distributed over sums
    remainder = factors[0] if len(factors) == 1 else sp.Mul(*factors, evaluate=False)
    return ("-" if number < 0 else "+"), remainder


def _get_x_exponent(term, x_symbol=None):
    """Return the exponent of a variable within a single expression term.

    Parameters
    ----------
    term : sympy.Expr
        Expression term whose power of ``x_symbol`` should be measured.
    x_symbol : str or sympy.Symbol, optional
        Variable whose exponent should be extracted. Defaults to ``x``.

    Returns
    -------
    sympy.Expr
        Exponent of ``x_symbol`` in ``term``.

    Raises
    ------
    TypeError
        If ``x_symbol`` is neither a string nor a SymPy symbol.
    """
    if x_symbol is None:
        x_symbol = sp.symbols("x")
    elif isinstance(x_symbol, str):
        x_symbol = _resolve_symbol(x_symbol, term)
    elif not isinstance(x_symbol, sp.Symbol):
        raise TypeError("x_symbol must be str or sympy.Symbol")

    if term == 0:
        return sp.Integer(0)

    def walk(expr):
        if expr == x_symbol:
            return sp.Integer(1)
        if expr.is_Pow and expr.base == x_symbol:
            return sp.simplify(expr.exp)
        if expr.is_Mul:
            total = sp.Rational(0)
            for arg in expr.args:
                total += walk(arg)
            return total
        if expr.is_Add:
            powers = [walk(arg) for arg in expr.args]
            return max(powers)
        return sp.Integer(0)

    return walk(term)


def _get_x_power_range(expr, x_symbol=None):
    """Return the minimum and maximum powers of a variable in an expression.

    Parameters
    ----------
    expr : sympy.Expr
        Expression to inspect.
    x_symbol : str or sympy.Symbol, optional
        Variable whose exponents should be measured. Defaults to ``x``.

    Returns
    -------
    tuple[sympy.Expr, sympy.Expr]
        Minimum and maximum exponents of ``x_symbol`` across the expanded
        additive terms of ``expr``.
    """
    if x_symbol is None:
        x_symbol = sp.symbols("x")
    elif isinstance(x_symbol, str):
        x_symbol = _resolve_symbol(x_symbol, expr)

    expr = sp.expand(expr)
    if expr.is_Add:
        powers = [_get_x_exponent(arg, x_symbol) for arg in expr.args]
        return min(powers), max(powers)
    else:
        p = _get_x_exponent(expr, x_symbol)
        return p, p


# Stands for sp.I, which SymPy sometimes takes as part of the coefficients
_IMAGINARY_UNIT = sp.Dummy("I")


class TruncatedSeries:
    """Power series in one variable, known through a given order.

    Series are created with :meth:`AnalyticExpression.to_series`, and combined
    with the usual operators. The order of the result is worked out from those
    of the operands: for instance, dividing by ``x`` lowers it by one. Powers
    can be fractional or negative, and coefficients can contain logarithms of
    the expansion variable.

    The coefficients are stored as polynomials with rational coefficients in
    all the symbols, constants and functions that they contain. This makes
    long calculations much faster than with symbolic expressions. Floating
    point numbers are converted to rational ones.

    Attributes
    ----------
    var : sympy.Symbol
        Expansion variable.
    order : fractions.Fraction or float
        Highest power that is known. It is infinite for exact expressions.
    """

    def __init__(self, var, terms, ring, order=inf):
        """Store the terms of a series. Use :meth:`from_coefficients` instead.

        Parameters
        ----------
        var : sympy.Symbol
            Expansion variable.
        terms : dict
            Polynomial coefficients, by power of ``var``.
        ring : sympy.polys.rings.PolyRing
            Ring of the coefficients.
        order : fractions.Fraction or float, optional
            Highest power that is known. Infinite by default.
        """
        self.var = var
        self.order = order
        self._ring = ring
        self._terms = {p: terms[p] for p in sorted(terms) if p <= order and terms[p]}

    # ------------------------------------------------------------------
    # Conversions
    # ------------------------------------------------------------------
    @staticmethod
    def _to_ring(coefficients):
        """Convert expressions to polynomials, and return their ring.

        Parameters
        ----------
        coefficients : iterable
            SymPy expressions, or objects that can be converted to them.

        Returns
        -------
        tuple[list, sympy.polys.rings.PolyRing]
            The polynomials, and their common ring.
        """
        exprs = [sp.sympify(c).xreplace({sp.I: _IMAGINARY_UNIT}) for c in coefficients]
        exprs = [
            sp.nsimplify(c, rational=True) if c.has(sp.Float) else c for c in exprs
        ]
        # The dummy makes sure that there is at least one generator
        polynomials, generators = parallel_dict_from_expr(exprs + [_IMAGINARY_UNIT])
        ring = PolyRing(generators, sp.QQ, lex)
        elements = [
            ring.from_dict({m: sp.QQ.from_sympy(c) for m, c in p.items() if c != 0})
            for p in polynomials[:-1]
        ]
        return elements, ring

    @classmethod
    def from_coefficients(cls, coefficients, var, order=inf):
        """Create a series from a ``{power: coefficient}`` dictionary.

        Parameters
        ----------
        coefficients : dict
            Coefficients, by rational power of ``var``.
        var : sympy.Symbol
            Expansion variable.
        order : fractions.Fraction or float, optional
            Highest power that is known. Infinite by default.

        Returns
        -------
        TruncatedSeries
            Series with the given coefficients.
        """
        elements, ring = cls._to_ring(coefficients.values())
        powers = []
        for power in coefficients:
            if not sp.sympify(power).is_Rational:
                raise ValueError("Only rational powers are supported.")
            powers.append(_to_fraction(power))
        return cls(var, dict(zip(powers, elements)), ring, order)

    @staticmethod
    def _to_expr(element):
        """Convert a polynomial coefficient to an expression.

        Parameters
        ----------
        element : sympy.polys.rings.PolyElement
            Coefficient.

        Returns
        -------
        sympy.Expr
            Coefficient, expanded if its generators are not all symbols.
        """
        expr = element.as_expr()
        # Products of generators such as I, sqrt(2) or 1 / nu can simplify
        if not all(g.is_Symbol and g != _IMAGINARY_UNIT for g in element.ring.symbols):
            expr = sp.expand(expr.xreplace({_IMAGINARY_UNIT: sp.I}))
        return expr

    @property
    def coefficients(self):
        """Nonzero coefficients, as a ``{power: expression}`` dictionary.

        Returns
        -------
        dict[sympy.Rational, sympy.Expr]
            Coefficients, in ascending order of the powers.
        """
        out = {sp.Rational(p): self._to_expr(c) for p, c in self._terms.items()}
        return {p: c for p, c in out.items() if c != 0}

    def coefficient(self, power):
        """Coefficient of a power of the expansion variable.

        Parameters
        ----------
        power : object
            Rational power.

        Returns
        -------
        sympy.Expr
            Coefficient, zero if there is no such term.
        """
        power = _to_fraction(power)
        if power > self.order:
            raise ValueError(f"The series is only known through order {self.order}.")
        return self._to_expr(self._terms.get(power, self._ring.zero))

    @property
    def expr(self):
        """The series, as a SymPy expression.

        Returns
        -------
        sympy.Expr
            Sum of the known terms.
        """
        return sp.Add(*[c * self.var**p for p, c in self.coefficients.items()])

    def to_expression(self):
        """The series, as an :class:`AnalyticExpression`.

        Returns
        -------
        AnalyticExpression
            Sum of the known terms. The order is lost.
        """
        expr = self.expr
        return AnalyticExpression(expr, var=None if expr.free_symbols else self.var)

    # There is no `_sympy_` method on purpose: SymPy would convert the series to
    # an expression in products such as `symbol * series`, and lose its order

    def __repr__(self):
        order = "" if self.order == inf else f", order={self.order}"
        return f"TruncatedSeries({self.expr}, var={self.var}{order})"

    # ------------------------------------------------------------------
    # Arithmetic
    # ------------------------------------------------------------------
    @property
    def leading_power(self):
        """Lowest power with a nonzero coefficient, or None for a zero series.

        Returns
        -------
        fractions.Fraction or None
            Leading power.
        """
        # Relations between generators, e.g. I**2 = -1, sqrt(2)**2 = 2 or
        # nu * (1 / nu) = 1, are not known to the ring: check them here
        return next((p for p, c in self._terms.items() if not self._vanishes(c)), None)

    @classmethod
    def _vanishes(cls, element):
        """Whether a coefficient is zero, also after simplification.

        Parameters
        ----------
        element : sympy.polys.rings.PolyElement
            Coefficient.

        Returns
        -------
        bool
            True if the coefficient is zero.
        """
        if element.is_ground:
            return not element
        numerator = sp.fraction(sp.together(cls._to_expr(element)))[0]
        return sp.expand(numerator) == 0

    def _convert(self, other):
        """Convert an exact operand to a series.

        Parameters
        ----------
        other : AnalyticExpression or object
            Expression, taken to be exact.

        Returns
        -------
        TruncatedSeries
            Series of infinite order.
        """
        expr = _unwrap(other)
        # Most operands are single terms, which do not need to be expanded
        coefficient, power = expr.as_independent(self.var, as_Add=False)
        base, exponent = power.as_base_exp()
        if power == 1:
            exponent = 0
        elif base != self.var or not exponent.is_Rational:
            return AnalyticExpression(expr).to_series(self.var)
        return TruncatedSeries.from_coefficients({exponent: coefficient}, self.var)

    def _common(self, other):
        """Return the terms of two operands in a common ring, and the ring.

        Parameters
        ----------
        other : object
            Second operand: a series or an exact expression.

        Returns
        -------
        tuple
            Terms of the two operands, their ring, and the second operand as a
            series.
        """
        if not isinstance(other, TruncatedSeries):
            other = self._convert(other)
        if other.var != self.var:
            raise ValueError("The series have different expansion variables.")
        if self._ring == other._ring:
            return self._terms, other._terms, self._ring, other
        generators = dict.fromkeys(self._ring.symbols + other._ring.symbols)
        ring = PolyRing(tuple(generators), sp.QQ, lex)
        a, b = (
            {p: c.set_ring(ring) for p, c in s._terms.items()} for s in (self, other)
        )
        return a, b, ring, other

    def truncate(self, order):
        """Lower the order of the series.

        Parameters
        ----------
        order : object
            Highest power to keep. It has no effect if it is above the current
            order.

        Returns
        -------
        TruncatedSeries
            Truncated series.
        """
        order = min(self.order, _to_fraction(order))
        return TruncatedSeries(self.var, self._terms, self._ring, order)

    def __add__(self, other):
        a, b, ring, other = self._common(other)
        terms = dict(a)
        for p, c in b.items():
            terms[p] = terms.get(p, ring.zero) + c
        return TruncatedSeries(self.var, terms, ring, min(self.order, other.order))

    __radd__ = __add__

    def __neg__(self):
        terms = {p: -c for p, c in self._terms.items()}
        return TruncatedSeries(self.var, terms, self._ring, self.order)

    def __sub__(self, other):
        return self + (-other)

    def __rsub__(self, other):
        return (-self) + other

    def __mul__(self, other):
        a, b, ring, other = self._common(other)
        # A series without terms starts beyond its order
        lead_a = next(iter(a), self.order)
        lead_b = next(iter(b), other.order)
        order = min(self.order + lead_b, other.order + lead_a)
        terms = {}
        for p, c in a.items():
            for q, d in b.items():
                if p + q > order:
                    break
                terms[p + q] = terms.get(p + q, ring.zero) + c * d
        return TruncatedSeries(self.var, terms, ring, order)

    __rmul__ = __mul__

    def __truediv__(self, other):
        if isinstance(other, TruncatedSeries):
            return self * other**-1
        return self * (1 / _unwrap(other))

    def __rtruediv__(self, other):
        return self**-1 * other

    def _normalized(self):
        """Return the leading power and coefficient, and the series over them.

        Returns
        -------
        tuple[fractions.Fraction, sympy.Expr, TruncatedSeries]
            Leading power and coefficient, and the series divided by them.
        """
        start = self.leading_power
        if start is None:
            raise ValueError("The series vanishes at the order at which it is known.")
        lead, ring = self._terms[start], self._ring
        order = self.order - start
        known = {p: c for p, c in self._terms.items() if p >= start}
        if lead.is_ground:
            number = 1 / lead.LC
            terms = {p - start: c * number for p, c in known.items()}
            return (
                start,
                self._to_expr(lead),
                TruncatedSeries(self.var, terms, ring, order),
            )
        lead = self._to_expr(lead)
        terms = {
            sp.Rational(p - start): sp.expand(sp.cancel(self._to_expr(c) / lead))
            for p, c in known.items()
        }
        relative = TruncatedSeries.from_coefficients(terms, self.var, order)
        return start, lead, relative

    def _recurrence(self, function):
        """Apply ``function(c, k, out)``, giving the k-th coefficient of the result.

        Here ``c`` and ``out`` are the coefficients of the series and of the
        result, on a regular grid of powers.

        Parameters
        ----------
        function : callable
            Function described above. ``k`` is the index in the grid, and ``out``
            contains the coefficients already found.

        Returns
        -------
        TruncatedSeries
            Result, of the same order as the series.
        """
        powers = [p for p in self._terms if p]
        if self.order == inf and powers:
            raise ValueError("Set the order of the series with `truncate` first.")
        denominator = lcm(*[p.denominator for p in powers])
        step = Fraction(gcd(*[int(p * denominator) for p in powers]), denominator)
        size = int(self.order / step) if powers else 0
        zero = self._ring.zero
        c = [self._terms.get(k * step, zero) for k in range(size + 1)]
        out = []
        for k in range(size + 1):
            out.append(function(c, k, out))
        terms = {k * step: value for k, value in enumerate(out)}
        return TruncatedSeries(self.var, terms, self._ring, self.order)

    def __pow__(self, exponent):
        """Raise the series to any rational power.

        Parameters
        ----------
        exponent : object
            Rational exponent.

        Returns
        -------
        TruncatedSeries
            Power of the series.
        """
        exponent = sp.Rational(exponent)
        if exponent == 0:
            return AnalyticExpression(1).to_series(self.var)
        if exponent.is_Integer and 0 < exponent < 4:
            out = self
            for _ in range(int(exponent) - 1):
                out = out * self
            return out

        start, lead, relative = self._normalized()
        one = relative._ring.one
        value = _to_fraction(exponent)

        def miller(c, k, out):
            """J.C.P. Miller's recurrence."""
            if k == 0:
                return one
            weights = ((value * i - k + i) / k for i in range(1, k + 1))
            return sum(
                c[i] * out[k - i] * sp.QQ(w.numerator, w.denominator)
                for i, w in enumerate(weights, start=1)
            )

        power = relative._recurrence(miller)
        shift = start * value
        terms = {p + shift: c for p, c in power._terms.items()}
        power = TruncatedSeries(self.var, terms, power._ring, power.order + shift)
        return power if lead == 1 else power * lead**exponent

    def exp(self):
        """Exponential of the series.

        Returns
        -------
        TruncatedSeries
            Exponential, of the same order as the series.
        """
        if self.leading_power is not None and self.leading_power < 0:
            raise ValueError("The series contains negative powers.")
        constant = self._to_expr(self._terms.get(0, self._ring.zero))
        ring = self._ring

        def recurrence(c, k, out):
            if k == 0:
                return ring.one
            return sum(c[i] * out[k - i] * sp.QQ(i, k) for i in range(1, k + 1))

        out = self._recurrence(recurrence)
        return out if constant == 0 else out * sp.exp(constant)

    def log(self):
        """Logarithm of the series.

        Returns
        -------
        TruncatedSeries
            Logarithm. It contains ``log(var)`` if the leading power is not zero.
        """
        start, lead, relative = self._normalized()
        ring = relative._ring

        def recurrence(c, k, out):
            if k == 0:
                return ring.zero
            terms = (out[i] * c[k - i] * sp.QQ(i, k) for i in range(1, k))
            return c[k] - sum(terms)

        out = relative._recurrence(recurrence)
        constant = sp.log(lead) + sp.Rational(start) * sp.log(self.var)
        return out if constant == 0 else out + constant


class MathDispatcher:
    """Dispatch basic math operations to SymPy or NumPy.

    Parameters
    ----------
    use_sympy : bool
        If ``True``, symbolic SymPy operations are used. Otherwise NumPy
        numeric operations are used.
    """

    def __init__(self, use_sympy):
        """Initialize the dispatcher for symbolic or numeric evaluation.

        Parameters
        ----------
        use_sympy : bool
            Whether to route operations through SymPy.

        Returns
        -------
        None
            The dispatcher stores the selected backend functions.
        """
        self.use_sympy = use_sympy
        self.sqrt = sp.sqrt if use_sympy else np.sqrt
        self.log = sp.log if use_sympy else np.log
        self.cos = sp.cos if use_sympy else np.cos
        self.sin = sp.sin if use_sympy else np.sin
        self.arctan2 = sp.atan2 if use_sympy else np.arctan2

    def dot(self, a, b):
        """Return the dot product of two vectors.

        Parameters
        ----------
        a : sequence
            First vector.
        b : sequence
            Second vector.

        Returns
        -------
        sympy.Expr or float
            Dot product computed with the configured backend.

        Raises
        ------
        ValueError
            If the input vectors do not have the same length.
        """
        if len(a) != len(b):
            raise ValueError("Vectors must have the same dimension")
        if self.use_sympy:
            return sum(a[i] * b[i] for i in range(len(a)))
        return np.dot(a, b)

    def norm(self, v):
        """Return the Euclidean norm of a vector.

        Parameters
        ----------
        v : sequence
            Vector whose norm should be computed.

        Returns
        -------
        sympy.Expr or float
            Euclidean norm computed with the configured backend.
        """
        if self.use_sympy:
            return self.sqrt(sum(x**2 for x in v))
        return np.linalg.norm(v)


class AnalyticExpression(object):
    """Wrap a SymPy expression with helpers for analysis and evaluation.

    Parameters
    ----------
    expr : object, optional
        Expression that can be converted to a SymPy object.
    var : str, sympy.Symbol, sequence, or None, optional
        Variables used for numerical evaluation. When omitted, free symbols are
        inferred from ``expr``.
    """

    def __init__(self, expr=None, var=None):
        """Create an analytic expression wrapper.

        Parameters
        ----------
        expr : object, optional
            Expression that can be converted to a SymPy object.
        var : str, sympy.Symbol, sequence, or None, optional
            Evaluation variables. Free symbols are inferred when omitted.

        Returns
        -------
        None
            The expression, variables, and internal caches are stored on the
            instance.
        """
        self.expr = None if expr is None else sp.sympify(expr)

        # Auto-infer variables if none are provided
        if var is None and self.expr is not None:
            self.var = tuple(sorted(self.expr.free_symbols, key=lambda s: s.name))
        elif var is not None:
            self.var = tuple(
                _resolve_symbol(v, self.expr) if isinstance(v, str) else v
                for v in (var if isinstance(var, (tuple, list)) else (var,))
            )
        else:
            self.var = tuple()

        self._compiled_func_cache = {}
        # Cache completed truncation results keyed by variable and order.
        self._truncate_result_cache = {}
        # Cache the reusable term decomposition for the fast truncation path.
        self._truncate_term_cache = {}

    @staticmethod
    def _modules_cache_key(modules):
        """Return a hashable cache key for a lambdify backend selection.

        Parameters
        ----------
        modules : object
            Backend specification forwarded to :func:`sympy.lambdify`.

        Returns
        -------
        object
            Hashable representation of ``modules`` suitable for caching.
        """
        if isinstance(modules, list):
            return (
                "list",
                tuple(AnalyticExpression._modules_cache_key(m) for m in modules),
            )
        if isinstance(modules, tuple):
            return (
                "tuple",
                tuple(AnalyticExpression._modules_cache_key(m) for m in modules),
            )
        if isinstance(modules, dict):
            return (
                "dict",
                tuple(
                    sorted(
                        (key, AnalyticExpression._modules_cache_key(value))
                        for key, value in modules.items()
                    )
                ),
            )

        try:
            hash(modules)
        except TypeError:
            return ("repr", repr(modules))
        return modules

    def _get_compiled_function(self, modules="numpy"):
        """Return a cached lambdified function for the requested backend.

        Parameters
        ----------
        modules : str or sequence, optional
            Backend passed to :func:`sympy.lambdify`.

        Returns
        -------
        callable
            Cached compiled function for the requested backend.
        """
        cache_key = self._modules_cache_key(modules)
        compiled_func = self._compiled_func_cache.get(cache_key)
        if compiled_func is None:
            compiled_func = sp.lambdify(self.var, self.expr, modules=modules)
            self._compiled_func_cache[cache_key] = compiled_func
        return compiled_func

    def __call__(self, *args, **kwds):
        """Evaluate the expression numerically using cached lambdification.

        Parameters
        ----------
        *args : tuple
            Positional values corresponding to ``self.var`` in order.
        **kwds : dict
            Keyword values keyed by variable name.

        Returns
        -------
        object
            Numerical result returned by the compiled backend function.

        Raises
        ------
        ValueError
            If the expression has no variables or the wrong number of
            positional arguments is supplied.
        KeyError
            If a required keyword argument is missing.
        """
        if self.expr is None or not self.var:
            raise ValueError("No expression and/or variables set for evaluation")

        if args and not kwds:
            if len(args) != len(self.var):
                raise ValueError(f"Expected {len(self.var)} arguments, got {len(args)}")
            eval_args = args
        else:
            try:
                eval_args = tuple(kwds[v.name] for v in self.var)
            except KeyError as e:
                raise KeyError(f"Missing required variable: {e}")

        compiled_func = self._get_compiled_function(modules="numpy")
        return compiled_func(*eval_args)

    def _result_variables(self, expr):
        """Return an ordered variable tuple for a transformed expression.

        Parameters
        ----------
        expr : object
            Result of a symbolic transformation.

        Returns
        -------
        tuple[sympy.Symbol, ...] or None
            Variables aligned with the transformed expression, or ``None`` to
            trigger automatic inference.
        """
        if not isinstance(expr, sp.Basic):
            return None

        free_symbols = getattr(expr, "free_symbols", None)
        if free_symbols is None:
            return None

        if not self.var:
            return None

        current_vars = tuple(symbol for symbol in self.var if symbol in free_symbols)
        remaining_vars = tuple(
            sorted(
                free_symbols - set(current_vars),
                key=lambda symbol: symbol.name,
            )
        )
        return current_vars + remaining_vars

    def _wrap_result(self, result):
        """Wrap a SymPy result back into ``AnalyticExpression`` when possible.

        Parameters
        ----------
        result : object
            Result returned by a symbolic operation.

        Returns
        -------
        object
            Wrapped analytic expression for SymPy results, otherwise the raw
            result.
        """
        if not isinstance(result, sp.Basic):
            return result
        return AnalyticExpression(result, var=self._result_variables(result))

    def _apply_sympy_method(self, name, *args, **kwargs):
        """Call a SymPy expression method and preserve the wrapper.

        Parameters
        ----------
        name : str
            Name of the SymPy expression method to invoke.
        *args : tuple
            Positional arguments forwarded to the SymPy method.
        **kwargs : dict
            Keyword arguments forwarded to the SymPy method.

        Returns
        -------
        object
            Wrapped analytic expression when the SymPy method returns a
            symbolic expression, otherwise the raw method result.

        Raises
        ------
        ValueError
            If no expression is stored.
        """
        if self.expr is None:
            raise ValueError("No expression set")
        result = getattr(self.expr, name)(*args, **kwargs)
        return self._wrap_result(result)

    def derivative(self, var):
        """Differentiate the expression with respect to one variable.

        Parameters
        ----------
        var : str or sympy.Symbol
            Variable of differentiation.

        Returns
        -------
        AnalyticExpression
            Wrapped derivative of the stored expression.

        Raises
        ------
        ValueError
            If no expression is stored.
        """
        if self.expr is None:
            raise ValueError("No expression set")
        v = _resolve_symbol(var, self.expr)
        return self._wrap_result(self.expr.diff(v))

    def pn_order(self, var):
        """Return the highest power and PN span of an expansion variable.

        Parameters
        ----------
        var : str or sympy.Symbol
            Expansion variable to inspect.

        Returns
        -------
        tuple[sympy.Expr, sympy.Expr]
            Highest exponent of ``var`` and the range between maximum and
            minimum exponents.

        Raises
        ------
        ValueError
            If no expression is stored.
        """
        if self.expr is None:
            raise ValueError("No expression set")
        v = _resolve_symbol(var, self.expr)
        tmp = self.expr.replace(sp.log(v), sp.symbols("logx0"))
        tmp = sp.expand(tmp)
        min_exp, max_exp = _get_x_power_range(tmp, x_symbol=v)
        return max_exp, max_exp - min_exp

    @staticmethod
    def _extract_truncation_terms(expr, variable):
        """Return termwise powers of ``variable`` for fast truncation.

        Parameters
        ----------
        expr : sympy.Expr
            Expression to decompose into additive terms.
        variable : sympy.Symbol
            Expansion variable whose termwise exponent should be tracked.

        The fast truncation path only works when ``expr`` can be treated as a
        sum of terms whose dependence on ``variable`` is a single
        overall power.
        For each additive term, this helper computes that exponent and verifies
        that dividing the term by ``variable**exponent`` removes all remaining
        dependence on ``variable``.

        Returns
        -------
        list[tuple[sympy.Expr, sympy.Expr]] | None
            A list of ``(term, exponent)`` pairs when the expression is safe to
            truncate by exponent filtering, or ``None`` when a term has a
            symbolic exponent or retains non-factorable dependence on
            ``variable``.
        """
        terms = []
        for term in sp.Add.make_args(expr):
            exponent = _get_x_exponent(term, variable)
            if getattr(exponent, "free_symbols", None):
                return None

            try:
                remainder = term / (variable**exponent) if exponent != 0 else term
            except TypeError:
                return None

            if remainder.has(variable):
                return None

            terms.append((term, exponent))

        return terms

    def _build_truncation_terms(self, variable):
        """Prepare and cache the term data used by ``truncate``.

        Parameters
        ----------
        variable : sympy.Symbol
            Expansion variable used for truncation.

        This helper first protects ``log(variable)`` factors with a temporary
        placeholder so logarithms are preserved while powers of
        ``variable`` are analyzed. It then tries to extract termwise
        exponents directly from the stored expression and, if needed,
        from an ``expand_mul`` view that only expands multiplicative
        structure.

        Returns
        -------
        tuple[list[tuple[sympy.Expr, sympy.Expr]], sympy.Symbol] | None
            Cached ``(terms, log_placeholder)`` data for the fast truncation
            path, or ``None`` if the expression must fall back to the slower
            series-based path.
        """
        if variable in self._truncate_term_cache:
            return self._truncate_term_cache[variable]

        # Protect exact log(variable) factors so they survive truncation but
        # do not interfere with power counting.
        log_v = sp.Dummy(f"log_{variable.name}_tmp")
        protected_expr = self.expr.replace(sp.log(variable), log_v)

        terms = self._extract_truncation_terms(protected_expr, variable)
        if terms is None:
            # expand_mul exposes products of sums without the blow-up of a
            # full symbolic expand, which is usually enough for term filtering.
            expanded_expr = sp.expand_mul(protected_expr)
            if expanded_expr != protected_expr:
                terms = self._extract_truncation_terms(expanded_expr, variable)

        cache_entry = None if terms is None else (terms, log_v)
        self._truncate_term_cache[variable] = cache_entry
        return cache_entry

    def truncate(self, var, max_order):
        """
        Truncate the expression by removing terms whose exponent in ``var``
        is strictly greater than ``max_order``.

        When the expression is already a sum of termwise powers in the target
        variable, use cached exponent filtering. Fall back to SymPy series
        expansion plus the same exponent filtering for non-termwise
        expressions.

        In the fast path, exact ``log(var)`` factors are temporarily replaced
        by a placeholder symbol before exponent extraction. This makes
        logarithms behave like coefficients for power counting, so terms such
        as ``x**2 * log(x)`` and ``x**3 * log(x)**2`` are treated as orders
        ``2`` and ``3`` respectively. More complicated logarithmic dependence,
        such as ``log(1 + x)`` or ``log(x**2)``, is not normalized this way and
        will typically force the slower series-based fallback.

        Parameters
        ----------
        var : str or sympy.Symbol
            Variable used to define the truncation order.
        max_order : object
            Maximum power of ``var`` to retain.

        Returns
        -------
        AnalyticExpression
            Truncated analytic expression.

        Raises
        ------
        ValueError
            If no expression is stored.
        """
        if self.expr is None:
            raise ValueError("No expression set")
        v = _resolve_symbol(var, self.expr)
        requested_order = sp.sympify(max_order)
        cache_key = (v, requested_order)

        # Repeated truncations at the same order are common in plotting and
        # benchmarking workflows, so memoize the wrapped result directly.
        if cache_key in self._truncate_result_cache:
            return self._truncate_result_cache[cache_key]

        term_cache = self._build_truncation_terms(v)
        if term_cache is not None:
            terms, log_v = term_cache
            try:
                # Fast path: keep only the terms whose overall power of v stays
                # within the requested cutoff.
                truncated_terms = [
                    term for term, exponent in terms if exponent <= requested_order
                ]
                truncated = (
                    sp.Add(*truncated_terms) if truncated_terms else sp.Integer(0)
                )
            except TypeError:
                term_cache = None

        if term_cache is None:
            # Protect logs before calling series so exact log(v) factors are
            # preserved in the reconstructed expression.
            log_v = sp.Dummy(f"log_{v.name}_tmp")
            tmp = self.expr.replace(sp.log(v), log_v)

            # SymPy's series truncation uses an integer order and rejects
            # negative values. Clamp at zero so Laurent-like negative-power
            # terms can still be generated and filtered below.
            series_order = max(0, int(sp.floor(requested_order)) + 1)
            truncated_series = tmp.series(v, 0, series_order).removeO()

            expanded_terms = self._extract_truncation_terms(
                sp.expand_mul(truncated_series),
                v,
            )
            if expanded_terms is None:
                truncated = truncated_series
            else:
                # Filter once more after the series call so fractional powers
                # above the requested cutoff are removed exactly.
                truncated_terms = [
                    term
                    for term, exponent in expanded_terms
                    if exponent <= requested_order
                ]
                truncated = (
                    sp.Add(*truncated_terms) if truncated_terms else sp.Integer(0)
                )

        # Restore the protected logarithms before wrapping the result.
        final_expr = truncated.replace(log_v, sp.log(v))
        result = self._wrap_result(final_expr)
        self._truncate_result_cache[cache_key] = result
        return result

    def subs(self, *args, **kwargs):
        """Apply SymPy substitution and preserve the wrapper when possible.

        Parameters
        ----------
        *args : tuple
            Positional arguments forwarded to :meth:`sympy.Expr.subs`.
        **kwargs : dict
            Keyword arguments forwarded to :meth:`sympy.Expr.subs`.

        Returns
        -------
        object
            Wrapped analytic expression for symbolic results, otherwise the
            raw substitution result.
        """
        return self._apply_sympy_method("subs", *args, **kwargs)

    def simplify(self, **kwargs):
        """Simplify the stored expression and preserve the wrapper.

        Parameters
        ----------
        **kwargs : dict
            Keyword arguments forwarded to :meth:`sympy.Expr.simplify`.

        Returns
        -------
        object
            Wrapped analytic expression for symbolic results, otherwise the
            raw simplification result.
        """
        return self._apply_sympy_method("simplify", **kwargs)

    def expand(self, *args, **kwargs):
        """Expand the stored expression and preserve the wrapper.

        Parameters
        ----------
        *args : tuple
            Positional arguments forwarded to :meth:`sympy.Expr.expand`.
        **kwargs : dict
            Keyword arguments forwarded to :meth:`sympy.Expr.expand`.

        Returns
        -------
        object
            Wrapped analytic expression for symbolic results, otherwise the
            raw expansion result.
        """
        return self._apply_sympy_method("expand", *args, **kwargs)

    def factor(self, *args, **kwargs):
        """Factor the stored expression and preserve the wrapper.

        Parameters
        ----------
        *args : tuple
            Positional arguments forwarded to :meth:`sympy.Expr.factor`.
        **kwargs : dict
            Keyword arguments forwarded to :meth:`sympy.Expr.factor`.

        Returns
        -------
        object
            Wrapped analytic expression for symbolic results, otherwise the
            raw factorization result.
        """
        return self._apply_sympy_method("factor", *args, **kwargs)

    def collect(self, *args, **kwargs):
        """Collect like terms in the stored expression.

        Parameters
        ----------
        *args : tuple
            Positional arguments forwarded to :meth:`sympy.Expr.collect`.
        **kwargs : dict
            Keyword arguments forwarded to :meth:`sympy.Expr.collect`.

        Returns
        -------
        object
            Wrapped analytic expression for symbolic results, otherwise the raw
            collect result.
        """
        return self._apply_sympy_method("collect", *args, **kwargs)

    def diff(self, *symbols, **kwargs):
        """Differentiate the stored expression and preserve the wrapper.

        Parameters
        ----------
        *symbols : tuple
            Differentiation variables and optional orders, as accepted by
            :meth:`sympy.Expr.diff`.
        **kwargs : dict
            Keyword arguments forwarded to :meth:`sympy.Expr.diff`.

        Returns
        -------
        object
            Wrapped analytic expression for symbolic results, otherwise the
            raw differentiation result.
        """
        normalized_symbols = tuple(
            _resolve_symbol(symbol, self.expr) if isinstance(symbol, str) else symbol
            for symbol in symbols
        )
        return self._apply_sympy_method("diff", *normalized_symbols, **kwargs)

    def to_latex(self):
        """Render the stored expression as a LaTeX string.

        Returns
        -------
        str
            LaTeX representation of the stored expression.

        Raises
        ------
        ValueError
            If no expression is stored.
        """
        if self.expr is None:
            raise ValueError("No expression set")
        return sp.latex(self.expr)

    def truncate_weighted(self, weights, max_order):
        """Expand and truncate according to the weights of several variables.

        Every variable is counted as ``t**weight``, and the result is truncated
        at the power ``max_order`` of ``t``. Logarithms of the variables count
        as coefficients, as in :meth:`truncate`.

        Parameters
        ----------
        weights : dict
            Weights, by name or symbol. Variables that do not appear in the
            expression are ignored.
        max_order : object
            Highest total weight to keep.

        Returns
        -------
        AnalyticExpression
            Truncated expression.

        Examples
        --------
        PN counting with ``u ~ p^2 ~ 1/c^2`` in units where c = 1:

        >>> H.truncate_weighted({"u": 1, "p_r": sp.Rational(1, 2)}, 3)
        """
        if self.expr is None:
            raise ValueError("No expression set")
        weights = {
            _resolve_symbol(v, self.expr): sp.Rational(w) for v, w in weights.items()
        }
        weights = {v: w for v, w in weights.items() if v in self.expr.free_symbols}
        logs = {sp.log(v): sp.Dummy(f"log_{v.name}") for v in weights}
        scale = sp.ilcm(1, 1, *[w.q for w in weights.values()])
        t = sp.Dummy("t", positive=True)
        scaled = self.expr.subs(logs).subs(
            {v: v * t ** (w * scale) for v, w in weights.items()}, simultaneous=True
        )
        scaled = sp.powdenest(sp.expand_power_base(scaled, force=True), force=True)
        truncated = AnalyticExpression(scaled, var=t).truncate(
            t, sp.sympify(max_order) * scale
        )
        restore = {dummy: log for log, dummy in logs.items()}
        return self._wrap_result(sp.expand(truncated.expr.subs(t, 1)).subs(restore))

    def truncate_pm(self, max_order, weights=None):
        """Truncate at a given post-Minkowskian order, i.e. power of G.

        In geometric units G does not appear explicitly, so that its powers are
        counted from those of the other variables. By default, ``G`` and
        ``u = G M / r`` count as G, the dimensionless separation ``r``, impact
        parameter ``b`` and angular momenta ``j``, ``p_phi`` and ``p_varphi``
        as 1/G. In particular, ``j**2 * u**2`` is of order zero, as it has to
        be. Symbols with any other name count as order zero: use ``weights``
        if they scale with G.

        Parameters
        ----------
        max_order : object
            Highest power of G to keep.
        weights : dict or None, optional
            Weights to use instead of the default ones, by name or symbol.

        Returns
        -------
        AnalyticExpression
            Truncated expression.
        """
        if weights is None:
            weights = {"G": 1, "u": 1, "r": -1, "b": -1}
            weights.update({"j": -1, "p_phi": -1, "p_varphi": -1})
        return self.truncate_weighted(weights, max_order)

    def series_coefficients(self, var, order=None):
        """Return the coefficients of a series, by power of ``var``.

        Parameters
        ----------
        var : str or sympy.Symbol
            Expansion variable.
        order : object, optional
            Highest power to keep. By default, all of them.

        Returns
        -------
        dict[sympy.Rational, sympy.Expr]
            Nonzero coefficients, in ascending order. They can contain
            ``log(var)``.

        Raises
        ------
        ValueError
            If the expression is not a sum of powers of ``var``. In that case,
            call :meth:`truncate` first.
        """
        if self.expr is None:
            raise ValueError("No expression set")
        v = _resolve_symbol(var, self.expr)
        # Expand logarithms of products, such as log(16 x)
        expr = self.expr.replace(
            lambda e: isinstance(e, sp.log) and e.args[0] != v and e.has(v),
            lambda e: sp.expand_log(e, force=True),
        )
        term_cache = AnalyticExpression(expr, var=v)._build_truncation_terms(v)
        if term_cache is None:
            raise ValueError(
                f"The expression is not a series in '{v}'. Use `truncate` first."
            )
        terms, log_v = term_cache
        collected = {}
        for term, exponent in terms:
            if order is None or exponent <= order:
                collected.setdefault(exponent, []).append(term / v**exponent)
        coefficients = {}
        for exponent in sorted(collected):
            coefficient = sp.expand(sp.Add(*collected[exponent]))
            if coefficient != 0:
                coefficients[exponent] = coefficient.subs(log_v, sp.log(v))
        return coefficients

    def to_series(self, var, order=None):
        """Convert to a series that can be multiplied, divided, etc. quickly.

        Parameters
        ----------
        var : str or sympy.Symbol
            Expansion variable.
        order : object, optional
            Order through which the expression is known. Higher powers are
            dropped, here and in the operations that follow. By default, the
            expression is taken to be exact.

        Returns
        -------
        TruncatedSeries
            Series, with the operators ``+ - * / **`` and the methods ``exp``
            and ``log``. Use ``expr`` or ``to_expression`` to go back.

        Raises
        ------
        ValueError
            If the expression is not a sum of powers of ``var``. In that case,
            call :meth:`truncate` first.

        Examples
        --------
        >>> h = AnalyticExpression("1 + a*x + b*x**(3/2)").to_series("x", 2)
        >>> (h / (1 - 2 * x)) ** 2      # doctest: +SKIP
        """
        if self.expr is None:
            raise ValueError("No expression set")
        v = _resolve_symbol(var, self.expr)
        if not self.expr.has(v):
            coefficients = {0: self.expr}
        else:
            coefficients = self.series_coefficients(v, order)
        order = inf if order is None else _to_fraction(order)
        return TruncatedSeries.from_coefficients(coefficients, v, order)

    def series_to_latex(self, var, prefactor=1, simplify=sp.factor):
        """Render a series as LaTeX, in ascending powers of ``var``.

        :meth:`to_latex` follows the internal ordering of SymPy, which mixes
        the PN orders. Here each power of ``var`` (integer or not) appears
        once, multiplied by its coefficient. Factors of ``log(var)`` are kept
        inside the coefficients.

        Parameters
        ----------
        var : str or sympy.Symbol
            Expansion variable.
        prefactor : object, optional
            Overall factor to pull out of the series. Default is 1.
        simplify : callable or None, optional
            Function applied to each coefficient. Default is
            :func:`sympy.factor`.

        Returns
        -------
        str
            LaTeX representation of the series.

        Raises
        ------
        ValueError
            If no expression is stored, or if it is not a sum of powers of
            ``var``. In the latter case, call :meth:`truncate` first.
        """
        if self.expr is None:
            raise ValueError("No expression set")
        v = _resolve_symbol(var, self.expr)
        prefactor = _unwrap(prefactor)
        series = AnalyticExpression(sp.expand(self.expr / prefactor), var=v)
        coefficients = series.series_coefficients(v)

        pieces = []
        for exponent in sorted(coefficients):
            coefficient = coefficients[exponent]
            if simplify is not None:
                coefficient = simplify(coefficient)
            if coefficient == 0:
                continue
            sign, coefficient = _split_sign(coefficient)
            power = "" if exponent == 0 else sp.latex(v**exponent)
            if power and coefficient == 1:
                body = power
            else:
                body = sp.latex(coefficient)
                if coefficient.is_Add and (power or sign == "-"):
                    body = rf"\left({body}\right)"
                body = f"{body} {power}".strip()
            pieces.append((sign, body))

        if not pieces:
            return "0"
        latex = ("-" if pieces[0][0] == "-" else "") + pieces[0][1]
        latex += "".join(f" {sign} {body}" for sign, body in pieces[1:])
        if prefactor != 1:
            latex = rf"{sp.latex(prefactor)} \left[{latex}\right]"
        return latex

    def to_function(self, modules="numpy"):
        """Compile the expression into a callable numerical function.

        Parameters
        ----------
        modules : str or sequence, optional
            Backend passed to :func:`sympy.lambdify`.

        Returns
        -------
        tuple[callable, tuple[sympy.Symbol, ...]]
            Compiled callable and the variable ordering it expects.

        Raises
        ------
        ValueError
            If no expression is stored.
        """
        if self.expr is None:
            raise ValueError("No expression set")
        return self._get_compiled_function(modules=modules), self.var

    # -------------
    # SymPy Methods
    # -------------

    def _sympy_(self):
        """Expose the wrapped SymPy expression to SymPy internals.

        Returns
        -------
        sympy.Expr
            Stored SymPy expression.
        """
        return self.expr

    def __getattr__(self, name):
        # Special names must not be forwarded: with `__sympy__`, SymPy would
        # take the wrapper for one of its own objects and not convert it
        if name.startswith("__"):
            raise AttributeError(
                f"'{type(self).__name__}' object has no attribute '{name}'"
            )
        if self.expr is not None and hasattr(self.expr, name):
            return getattr(self.expr, name)
        raise AttributeError(
            f"'{type(self).__name__}' object has no attribute '{name}'"
        )

    def __neg__(self):
        return AnalyticExpression(-self.expr)

    def __add__(self, other):
        if isinstance(other, TruncatedSeries):
            return NotImplemented  # the series handles it, and keeps its order
        other_expr = other.expr if isinstance(other, AnalyticExpression) else other
        return AnalyticExpression(self.expr + other_expr)

    def __radd__(self, other):
        return self.__add__(other)

    def __sub__(self, other):
        if isinstance(other, TruncatedSeries):
            return NotImplemented  # the series handles it, and keeps its order
        other_expr = other.expr if isinstance(other, AnalyticExpression) else other
        return AnalyticExpression(self.expr - other_expr)

    def __rsub__(self, other):
        other_expr = other.expr if isinstance(other, AnalyticExpression) else other
        return AnalyticExpression(other_expr - self.expr)

    def __mul__(self, other):
        if isinstance(other, TruncatedSeries):
            return NotImplemented  # the series handles it, and keeps its order
        other_expr = other.expr if isinstance(other, AnalyticExpression) else other
        return AnalyticExpression(self.expr * other_expr)

    def __rmul__(self, other):
        return self.__mul__(other)

    def __truediv__(self, other):
        if isinstance(other, TruncatedSeries):
            return NotImplemented  # the series handles it, and keeps its order
        other_expr = other.expr if isinstance(other, AnalyticExpression) else other
        return AnalyticExpression(self.expr / other_expr)

    def __rtruediv__(self, other):
        other_expr = other.expr if isinstance(other, AnalyticExpression) else other
        return AnalyticExpression(other_expr / self.expr)

    def __pow__(self, other):
        other_expr = other.expr if isinstance(other, AnalyticExpression) else other
        return AnalyticExpression(self.expr**other_expr)
