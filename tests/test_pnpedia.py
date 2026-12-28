import os

import pytest

from PyART.analytic import MathematicaParser, pnpedia
from PyART.analytic.expr import _get_x_exponent, _get_x_power_range

# tests/PNPedia is a bundled clone (3.4M, real content) of the PNPedia repo (https://github.com/davidtrestini/PNpedia).
# download_pnpedia() skips cloning when the path already exists, so pointing
# at it means these tests neither hit the network nor write a fresh clone
# into the repo root (the previous "./PNPedia" was relative to whatever the
# process cwd happened to be when pytest ran).
BUNDLED_PNPEDIA_PATH = os.path.join(os.path.dirname(__file__), "PNPedia")


@pytest.fixture
def pnpedia_instance():
    return pnpedia.PNPedia(path=BUNDLED_PNPEDIA_PATH, download=True)


def test_pnpedia_get_dummy__quantity(tmp_path):
    pnpedia_file = tmp_path / "dummy_energy.txt"
    pnpedia_file.write_text("x^2")

    quantity = pnpedia.PNPedia(str(tmp_path)).get_pn_quantity(
        name="dummy_energy",
        order="2",
        path=str(pnpedia_file),
        variable="x",
    )

    assert isinstance(quantity, pnpedia.AnalyticExpression)
    assert quantity.var == (pnpedia.sp.symbols("x"),)
    assert float(quantity(2.0)) == 4.0


def test_pnpedia_entry_dataclass_and_readme_metadata(tmp_path):
    pnpedia_file = tmp_path / "dummy_entry.txt"
    pnpedia_file.write_text("x^2 + x")

    readme_file = tmp_path / "README.md"
    readme_file.write_text(
        "\n".join(
            [
                "# Dummy quantity",
                "Reference arXiv:1234.56789v2",
                "## Notations",
                "* `x` is the expansion variable",
                "## Endorsers",
                "[Jane Doe](https://example.com)",
            ]
        ),
        encoding="utf-8",
    )

    loader = pnpedia.PNPedia(str(tmp_path))
    entry = loader.get_entry(name="dummy_entry")
    cached_entry = loader.get_entry(path=str(pnpedia_file))

    assert isinstance(entry, pnpedia.PNPediaEntry)
    assert entry["key"] == "dummy_entry"
    assert entry["path"] == str(pnpedia_file)
    x_symbol = pnpedia.sp.Symbol("x")
    assert pnpedia.sp.simplify(entry["expr"] - (x_symbol**2 + x_symbol)) == 0
    assert entry["metadata"]["arxiv_references"] == ["arXiv:1234.56789v2"]
    assert entry["metadata"]["notation"]["x"] == "the expansion variable"
    assert entry["metadata"]["endorsers"] == ["Jane Doe"]
    assert loader.get_metadata(name="dummy_entry") == entry["metadata"]
    assert cached_entry is entry


def test_pnpedia_repeated_numeric_tokens_resolve_exact_mode(tmp_path):
    (tmp_path / "h_2_1.txt").write_text("x")
    target_path = tmp_path / "h_2_2.txt"
    target_path.write_text("x^2")

    loader = pnpedia.PNPedia(str(tmp_path))
    entry = loader.get_entry(name="h_2_2")

    assert entry["key"] == "h_2_2"
    assert entry["path"] == str(target_path)


def test_pnpedia_order_truncation(pnpedia_instance):
    """Test that PNPedia returns a truncated analytic expression."""
    quantity = pnpedia_instance.get_pn_quantity(
        name="energy_circular_nonspinning_binding", order="3"
    )

    assert isinstance(quantity, pnpedia.AnalyticExpression)
    assert quantity.var

    expr = quantity.expr
    x_symbol = pnpedia.sp.symbols("x")

    powers = [term.as_coeff_exponent(x_symbol)[1] for term in expr.as_ordered_terms()]
    assert float(min(powers)) >= 0
    assert float(max(powers)) <= 4


def test_pnpedia_fractional_power_handling():
    expr = (
        pnpedia.sp.symbols("x") ** pnpedia.sp.Rational(3, 2)
        + pnpedia.sp.symbols("x") ** 2
        + pnpedia.sp.symbols("x") ** pnpedia.sp.Rational(5, 2)
    )

    min_order, max_order = _get_x_power_range(expr)
    assert min_order == pnpedia.sp.Rational(3, 2)
    assert max_order == pnpedia.sp.Rational(5, 2)

    term_powers = [_get_x_exponent(term) for term in expr.as_ordered_terms()]
    assert sorted(term_powers) == [
        pnpedia.sp.Rational(3, 2),
        pnpedia.sp.Rational(2),
        pnpedia.sp.Rational(5, 2),
    ]

    target_power = pnpedia.sp.Rational(9, 2)
    selected = sum(
        term
        for term in expr.as_ordered_terms()
        if _get_x_exponent(term) <= target_power
    )
    assert selected == expr


def test_pnpedia_custom_variable_counting():
    v = pnpedia.sp.symbols("v")
    expr = v**2 + v ** pnpedia.sp.Rational(5, 2)

    min_order, max_order = _get_x_power_range(expr, v)
    assert min_order == pnpedia.sp.Rational(2)
    assert max_order == pnpedia.sp.Rational(5, 2)

    term_powers = [_get_x_exponent(term, v) for term in expr.as_ordered_terms()]
    assert sorted(term_powers) == [
        pnpedia.sp.Rational(2),
        pnpedia.sp.Rational(5, 2),
    ]


def test_mathematica_to_python_vars_expanded(pnpedia_instance):
    expr = (
        "x * \\[Nu] + \\[Delta]^2 + \\[Theta] + \\[Lambda]0[e] + "
        "\\[Lambda]0'[e] + Sqrt[x] + Log[x]"
    )
    converted = pnpedia_instance.mathematica_to_python_vars(expr)

    assert "\\[" not in converted
    assert "nu" in converted
    assert "delta" in converted
    assert "theta" in converted
    assert "lambda0e" in converted
    assert "lambda0eprime" in converted

    parsed = MathematicaParser().parse_expression(converted)
    assert parsed.has(pnpedia.sp.symbols("x"))


def test_pnpedia_preserves_x_logs_during_truncation(tmp_path):
    pnpedia_file = tmp_path / "dummy_log_series.txt"
    pnpedia_file.write_text("Log[x] + x*Log[x] + x^2 + x^3")

    quantity = pnpedia.PNPedia(str(tmp_path)).get_pn_quantity(
        name="dummy_log_series",
        order="1",
        path=str(pnpedia_file),
        variable="x",
    )
    x_symbol = pnpedia.sp.symbols("x")
    expected = pnpedia.sp.log(x_symbol) + x_symbol * pnpedia.sp.log(x_symbol)

    assert isinstance(quantity, pnpedia.AnalyticExpression)
    assert pnpedia.sp.simplify(quantity.expr - expected) == 0


def test_pnpedia_high_order_truncation_returns_full_expression(tmp_path):
    pnpedia_file = tmp_path / "dummy_full_log_series.txt"
    pnpedia_file.write_text("Log[x] + x*Log[x] + x^2 + x^3")

    quantity = pnpedia.PNPedia(str(tmp_path)).get_pn_quantity(
        name="dummy_full_log_series",
        order="99",
        path=str(pnpedia_file),
        variable="x",
    )
    x_symbol = pnpedia.sp.symbols("x")
    expected = (
        pnpedia.sp.log(x_symbol)
        + x_symbol * pnpedia.sp.log(x_symbol)
        + x_symbol**2
        + x_symbol**3
    )

    assert isinstance(quantity, pnpedia.AnalyticExpression)
    assert pnpedia.sp.simplify(quantity.expr - expected) == 0


def test_pnpedia_parse_many_files(pnpedia_instance):
    candidates = sorted(pnpedia_instance.pnpedia_structure.items())[:150]

    failures = []
    for key, path in candidates:
        try:
            entry = pnpedia_instance.get_entry(
                name=key,
                path=path,
            )
            quantity = entry["quantity"]
            assert isinstance(quantity, pnpedia.AnalyticExpression)
            assert isinstance(quantity.var, tuple)
        except Exception as exc:
            failures.append((key, path, str(exc)))

    assert not failures, (
        f"PNPedia parse failures in subset: {len(failures)} failures. "
        f"First: {failures[:3]}"
    )


def test_pnpedia_noninteger_order_truncation(pnpedia_instance):
    quantity = pnpedia_instance.get_pn_quantity(
        name="energy_circular_nonspinning_binding", order="2.5"
    )

    assert isinstance(quantity, pnpedia.AnalyticExpression)

    expr = quantity.expr
    x_symbol = pnpedia.sp.symbols("x")
    powers = [term.as_coeff_exponent(x_symbol)[1] for term in expr.as_ordered_terms()]

    assert float(max(powers)) <= 1 + 2.5


def test_pnpedia_units_and_renamed_symbols(tmp_path):
    (tmp_path / "energy.txt").write_text(r"-c^2 m \[Nu] x/2 (1 + x + Log[x] x^2)")
    loader = pnpedia.PNPedia(str(tmp_path))
    sp = pnpedia.sp
    x, nu = sp.symbols("x nu")
    eta, y = sp.symbols("eta y", positive=True)

    geometric = loader.get_pn_quantity("energy", geometric_units=True)
    assert sp.expand(geometric.expr + nu * x / 2 * (1 + x + sp.log(x) * x**2)) == 0

    renamed = loader.get_pn_quantity(
        "energy",
        order=1,
        variable="y",
        geometric_units=True,
        rename={"nu": eta, x: y},
    )
    assert sp.expand(renamed.expr + eta * y / 2 * (1 + y)) == 0

    # The cached entry keeps the symbols of the catalog
    names = {s.name for s in loader.get_pn_quantity("energy").expr.free_symbols}
    assert names == {"c", "m", "nu", "x"}
