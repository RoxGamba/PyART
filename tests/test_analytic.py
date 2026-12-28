import numpy as np
import sympy as sp
import pytest

from PyART.analytic import (
    AnalyticExpression,
    CoordsChange,
    eob_ID_to_ADM,
)


def test_analytic_expression_basic():
    x, y = sp.symbols("x y")
    expr = AnalyticExpression("x**2 + y", var=(x, y))

    value = float(expr(x=3, y=2))
    assert value == 11

    dx = expr.derivative("x")
    assert isinstance(dx, AnalyticExpression)
    assert dx.var == (x,)
    assert sp.simplify(dx.expr - 2 * x) == 0

    order = AnalyticExpression("x**3 + x**2", var="x").pn_order("x")
    assert order == (sp.Integer(3), sp.Integer(1))

    order2 = AnalyticExpression("x**2 + x*log(x)", var="x").pn_order("x")
    assert order2 == (sp.Integer(2), sp.Integer(1))

    truncated = AnalyticExpression("x + x**2 + x**3", var="x").truncate("x", 2)
    assert sp.expand(truncated.expr) == sp.expand(x + x**2)

    func, variables = expr.to_function()
    assert variables == (x, y)
    assert float(func(3, 2)) == 11.0


def test_analytic_expression_common_sympy_transforms_preserve_wrapper():
    x, y, z = sp.symbols("x y z")
    expr = AnalyticExpression((x + y) ** 2, var=(y, x))

    expanded = expr.expand()
    assert isinstance(expanded, AnalyticExpression)
    assert expanded.var == (y, x)
    assert sp.expand(expanded.expr - (x + y) ** 2) == 0

    collected = expanded.collect(x)
    assert isinstance(collected, AnalyticExpression)
    assert collected.var == (y, x)
    assert sp.expand(collected.expr - expanded.expr) == 0

    factored = expanded.factor()
    assert isinstance(factored, AnalyticExpression)
    assert factored.var == (y, x)
    assert sp.expand(factored.expr - (x + y) ** 2) == 0

    substituted = expr.subs(x, z)
    assert isinstance(substituted, AnalyticExpression)
    assert substituted.var == (y, z)
    assert sp.expand(substituted.expr - (y + z) ** 2) == 0

    substituted_numeric = expr.subs(x, 1)
    assert isinstance(substituted_numeric, AnalyticExpression)
    assert substituted_numeric.var == (y,)
    assert float(substituted_numeric(y=2)) == 9.0

    diffed = expr.diff(x)
    assert isinstance(diffed, AnalyticExpression)
    assert diffed.var == (y, x)
    assert sp.simplify(diffed.expr - 2 * (x + y)) == 0

    simplified = AnalyticExpression(
        sp.sin(x) ** 2 + sp.cos(x) ** 2,
        var=x,
    ).simplify()
    assert isinstance(simplified, AnalyticExpression)
    assert simplified.expr == 1
    assert simplified.var == tuple()


def test_analytic_expression_to_function_caches_per_backend():
    x = sp.symbols("x")
    expr = AnalyticExpression(sp.sin(x), var=x)

    numpy_func, numpy_variables = expr.to_function(modules="numpy")
    custom_func, custom_variables = expr.to_function(
        modules=[{"sin": lambda value: value + 10}]
    )

    assert numpy_variables == (x,)
    assert custom_variables == (x,)
    assert np.isclose(numpy_func(np.pi / 2), 1.0)
    assert custom_func(2) == 12


def test_analytic_expression_truncate_preserves_logs_and_fractional_terms():
    x = sp.symbols("x")
    expr = AnalyticExpression(
        x**-1
        + sp.sqrt(x)
        + x * sp.log(x)
        + x**2
        + x ** sp.Rational(5, 2)
        + x ** sp.Rational(7, 2),
        var=x,
    )

    truncated = expr.truncate("x", 2)
    expected = x**-1 + sp.sqrt(x) + x * sp.log(x) + x**2

    rational_truncated = expr.truncate("x", sp.Rational(5, 2))
    expected_rational = (
        x**-1 + sp.sqrt(x) + x * sp.log(x) + x**2 + x ** sp.Rational(5, 2)
    )
    assert sp.simplify(truncated.expr - expected) == 0
    assert sp.simplify(rational_truncated.expr - expected_rational) == 0


def test_analytic_expression_truncate_falls_back_for_series_expansion():
    x = sp.symbols("x")
    expr = AnalyticExpression(1 / (1 - x), var=x)

    truncated = expr.truncate("x", 3)
    expected = 1 + x + x**2 + x**3

    assert sp.expand(truncated.expr) == sp.expand(expected)


def test_coordschange_polar_cartesian_round_trip_numeric():
    x, y, px, py = CoordsChange.Polar2Cartesian(1.0, np.pi / 2, 0.1, 0.2)
    assert np.allclose([x, y], [0.0, 1.0], atol=1e-12)

    r, phi, pr, pphi = CoordsChange.Cartesian2Polar(x, y, px, py)
    assert np.allclose(r, 1.0, atol=1e-12)
    assert np.allclose(phi, np.pi / 2, atol=1e-12)
    assert np.allclose(pr, 0.1, atol=1e-12)
    assert np.allclose(pphi, 0.2, atol=1e-12)


def test_coordschange_symbolic_outputs_are_analytic_expressions():
    r, phi, pr, pphi = sp.symbols("r phi pr pphi")

    x_expr, y_expr, px_expr, py_expr = CoordsChange.Polar2Cartesian(r, phi, pr, pphi)

    assert all(
        isinstance(expr, AnalyticExpression)
        for expr in (x_expr, y_expr, px_expr, py_expr)
    )
    assert sp.simplify(x_expr.expr - r * sp.cos(phi)) == 0
    assert sp.simplify(y_expr.expr - r * sp.sin(phi)) == 0

    x_val = float(x_expr(r=1.0, phi=np.pi / 2, pr=0.1, pphi=0.2))
    y_val = float(y_expr(r=1.0, phi=np.pi / 2, pr=0.1, pphi=0.2))
    assert np.allclose(x_val, 0.0, atol=1e-12)
    assert np.allclose(y_val, 1.0, atol=1e-12)


def test_coordschange_eob_adm_round_trip_and_validation():
    qe = np.array([12.0, 0.3])
    pe = np.array([-0.02, 0.08])
    nu = 0.24

    qa, pa = CoordsChange.Eob2Adm(qe, pe, nu, PN_order=2)
    qe_back, pe_back = CoordsChange.Adm2Eob(qa, pa, nu, PN_order=2)

    assert np.max(np.abs(qe_back - qe)) < 1e-2
    assert np.max(np.abs(pe_back - pe)) < 1e-3

    with pytest.raises(ValueError, match="PN_order must be 0, 1, or 2"):
        CoordsChange.Eob2Adm(qe, pe, nu, PN_order=3)


def test_coordschange_eob_adm_symbolic_returns_wrappers():
    qe1, qe2, pe1, pe2, nu = sp.symbols("qe1 qe2 pe1 pe2 nu")

    qa_exprs, pa_exprs = CoordsChange.Eob2Adm((qe1, qe2), (pe1, pe2), nu, PN_order=1)

    assert len(qa_exprs) == 2
    assert len(pa_exprs) == 2
    assert all(isinstance(expr, AnalyticExpression) for expr in qa_exprs + pa_exprs)
    assert qa_exprs[0].free_symbols
    assert pa_exprs[0].free_symbols


def test_eob_ID_to_ADM_preserved():
    class FakeEobWave:
        def __init__(self):
            self.pars = {"q": 1.0}
            self.dyn = {"r": [1.0], "phi": [0.0], "Pphi": [0.0]}

        def get_Pr(self):
            return np.array([0.0])

    fake = FakeEobWave()
    result = eob_ID_to_ADM(fake, verbose=False, PN_order=0, rotate_on_x_axis=False)
    assert isinstance(result, dict)
    assert set(result) == {
        "D",
        "p_cart",
        "pe",
        "pe_chk",
        "px",
        "py",
        "q_cart",
        "qe",
        "qe_chk",
        "x1",
        "x2",
        "x_offset",
    }
    assert np.allclose(result["q_cart"], np.array([1.0, 0.0]))
    assert np.allclose(result["p_cart"], np.array([0.0, 0.0]))


def test_analytic_expression_matches_symbols_by_name():
    """Names must match symbols that carry assumptions."""
    x = sp.Symbol("x", positive=True)
    a = sp.Symbol("a")
    expr = AnalyticExpression(1 + a * x + x**2 + x**3)

    assert expr.truncate("x", 1).expr == 1 + a * x
    assert expr.pn_order("x") == (3, 3)
    assert sp.expand(expr.derivative("x").expr - (a + 2 * x + 3 * x**2)) == 0
    assert expr.diff("x").expr == expr.derivative("x").expr
    assert AnalyticExpression(expr.expr, var=("x", "a")).var == (x, a)

    # A symbol with other assumptions is a different one: warn about it
    with pytest.warns(UserWarning, match="assumptions"):
        assert expr.truncate(sp.Symbol("x"), 1).expr == expr.expr

    ambiguous = AnalyticExpression(x + sp.Symbol("x") ** 2)
    with pytest.raises(ValueError, match="Several symbols"):
        ambiguous.truncate("x", 1)


def test_analytic_expression_series_to_latex():
    x = sp.Symbol("x", positive=True)
    nu = sp.Symbol("nu")
    third = sp.Rational(3, 2)
    expr = AnalyticExpression(
        -x / 2 * (1 - (nu + 9) * x / 12 + 2 * sp.pi * x**third + x**2 * sp.log(x))
    )
    assert expr.series_to_latex("x", prefactor=-x / 2) == (
        r"- \frac{x}{2} \left[1 - \frac{\nu + 9}{12} x"
        r" + 2 \pi x^{\frac{3}{2}} + \log{\left(x \right)} x^{2}\right]"
    )
    assert AnalyticExpression(x**2 - x).series_to_latex("x") == "-x + x^{2}"
    assert AnalyticExpression(1 - 2 * x).series_to_latex("x") == "1 - 2 x"
    assert AnalyticExpression(x - x, var=x).series_to_latex("x") == "0"
    unsimplified = AnalyticExpression(1 - (nu + 1) * x)
    assert unsimplified.series_to_latex("x", simplify=None).startswith("1 ")
    with pytest.raises(ValueError, match="truncate"):
        AnalyticExpression(sp.sqrt(1 + x)).series_to_latex("x")


def test_sympy_functions_accept_the_wrapper():
    x = sp.Symbol("x", positive=True)
    wrapped = AnalyticExpression(1 + x)
    assert sp.sqrt(wrapped) == sp.sqrt(1 + x)
    assert sp.exp(wrapped) == sp.exp(1 + x)
    assert x * wrapped == x * (1 + x)
    negative = -wrapped
    assert isinstance(negative, AnalyticExpression)
    assert negative.expr == -1 - x


def test_truncated_series():
    x, a = sp.symbols("x a")
    half = sp.Rational(1, 2)
    first = AnalyticExpression(2 * x + a * x ** (5 * half) + x**3 * sp.log(x))
    second = AnalyticExpression(1 - 3 * sp.sqrt(x) + sp.pi * x)
    assert first.series_coefficients("x") == {1: 2, 5 * half: a, 3: sp.log(x)}
    assert first.series_coefficients("x", order=1) == {1: 2}
    f, g = first.to_series("x", 3), second.to_series("x")

    def same(series, expr):
        return sp.simplify(sp.expand(series.expr - expr)) == 0

    # Products keep track of the order
    product = f * g
    assert product.order == 3
    terms = sp.Add.make_args(sp.expand(first.expr * second.expr))
    assert same(product, sum(t for t in terms if t.as_powers_dict()[x] <= 3))
    assert same(f - g + 2 * x, first.expr - second.expr + 2 * x)
    assert (f * x).order == 4 and (f / x).order == 2
    assert (f * f).order == 4 and (1 / f).order == 1 and (f**half).order == 5 * half

    # SymPy operands can be on either side
    for mixed in (a * f, f * a, a + f, f + a, a - f, f - a, a / f, f / a):
        assert type(mixed) is type(f)
    assert same(a * f - f * a, 0) and same((a - f) + (f - a), 0)

    # Inverse and roots, with a leading power
    assert same(f / f, 1) and (f / f).order == 2
    assert same(f**half * f**half, first.expr)
    assert same((1 / f) * f, 1)
    # A coefficient that is not a number can be inverted too
    h = AnalyticExpression(a * x + x**2).to_series("x", 3)
    assert same(1 / h, 1 / (a * x) - 1 / a**2 + x / a**3)

    # Exponential and logarithm, against SymPy
    v = sp.Symbol("v", positive=True)
    for method, function in (("exp", sp.exp), ("log", sp.log)):
        got = getattr(g.truncate(1), method)().expr.subs(x, v**2)
        expected = function(second.expr.subs(x, v**2)).series(v, 0, 3).removeO()
        assert sp.simplify(sp.expand(got - expected)) == 0
    assert same((f / x).log().exp(), first.expr / x)
    complex_series = AnalyticExpression(sp.I * x).to_series("x", 3)
    assert same(complex_series**2, -(x**2))
    assert same(complex_series.exp(), 1 + sp.I * x - x**2 / 2 - sp.I * x**3 / 6)

    with pytest.raises(ValueError, match="truncate"):
        AnalyticExpression(sp.sqrt(1 + x)).to_series("x", 2)
    with pytest.raises(ValueError, match="truncate"):
        g**-1
    with pytest.raises(ValueError, match="vanishes"):
        1 / AnalyticExpression(0, var=x).to_series("x", 2)
    with pytest.raises(ValueError, match="only known"):
        f.coefficient(4)


def test_truncated_series_with_hidden_zeros():
    x, nu = sp.symbols("x nu")
    i, root = sp.I, sp.sqrt(2)

    def series(expr):
        return AnalyticExpression(expr).to_series("x", 4)

    # The leading coefficients vanish because I**2 = -1, sqrt(2)**2 = 2, etc.
    cases = [
        (series(1 + i * x) * series(1 - i * x) - 1 - x**2 + x**3, x**3),
        (series(root + x) ** 2 - 2, 2 * root * x + x**2),
        (series(nu + x) * (1 / nu) - 1, x / nu),
        (series(1 - 3 * nu + x) * (1 / (1 - 3 * nu)) - 1, x / (1 - 3 * nu)),
    ]
    for value, expected in cases:
        assert value.leading_power == min(sp.Poly(expected, x).monoms())[0]
        product = (1 / value) * expected
        assert sp.simplify(product.expr - 1) == 0
        assert not value.log().expr.has(sp.zoo, sp.nan)


def test_analytic_expression_and_series_operands():
    x = sp.Symbol("x")
    expr = AnalyticExpression(1 + x)
    series = AnalyticExpression(1 + 2 * x).to_series("x", 2)
    for mixed, expected in (
        (expr + series, series + expr),
        (expr - series, -(series - expr)),
        (expr * series, series * expr),
        (expr / series, series**-1 * expr),
    ):
        assert type(mixed) is type(series) and mixed.order == 2
        assert sp.expand(mixed.expr - expected.expr) == 0


def test_truncate_pm():
    u, j, p, g = sp.symbols("u j p gamma")
    kinetic = j**2 * u**2
    # The centrifugal term is of order G^0
    expr = AnalyticExpression(1 + kinetic + u + u * kinetic + u**2 + u**2 * sp.log(u))
    assert sp.expand(expr.truncate_pm(1).expr - (1 + kinetic + u + u * kinetic)) == 0
    assert sp.expand(expr.truncate_pm(2).expr - expr.expr) == 0
    # Non-polynomial functions are expanded
    metric = AnalyticExpression(g**2 / (1 - 2 * u) ** 2 - (1 + kinetic) / (1 - 2 * u))
    expected = g**2 * (1 + 4 * u) - (1 + kinetic) * (1 + 2 * u)
    assert sp.expand(metric.truncate_pm(1).expr - expected) == 0
    # Scattering angles are series in 1 / j
    assert AnalyticExpression(1 / j + 2 / j**2).truncate_pm(1).expr == 1 / j
    # All the usual names of the angular momentum
    for name in ("j", "p_phi", "p_varphi"):
        expr = AnalyticExpression(u + u**2 + sp.Symbol(name) ** 2 * u**3)
        assert sp.expand(expr.truncate_pm(1).expr - (expr.expr - u**2)) == 0
    # General weights, here for a PN counting
    hamiltonian = AnalyticExpression(sp.sqrt(1 + p**2) * (1 - u))
    pn = hamiltonian.truncate_weighted({"u": 1, "p": sp.Rational(1, 2)}, 2)
    expected = 1 + p**2 / 2 - u - p**4 / 8 - u * p**2 / 2
    assert sp.expand(pn.expr - expected) == 0
