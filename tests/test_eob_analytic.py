"""Tests of the EOB mapping and of the waveform factorization."""

import os

import numpy as np
import pytest
import sympy as sp

from PyART.analytic import (
    EOB,
    CoordsChange,
    PNPedia,
    effective_energy,
    factorize_mode,
    tail_factor,
    tail_factor_squared,
)
from PyART.analytic.eob import adm_hamiltonian

R = sp.Rational
nu, x, u = sp.symbols("nu x u")

BUNDLED_PNPEDIA_PATH = os.path.join(os.path.dirname(__file__), "PNPedia")


@pytest.fixture(scope="module")
def pnpedia():
    return PNPedia(path=BUNDLED_PNPEDIA_PATH, download=True)


@pytest.fixture(scope="module")
def eob():
    return EOB(order=3)


def is_zero(expr):
    return sp.simplify(sp.expand(expr)) == 0


def test_mapping_2pn():
    """Potentials of Buonanno and Damour, gr-qc/9811091."""
    model = EOB(order=2)
    assert is_zero(model.A("u").expr - (1 - 2 * u + 2 * nu * u**3))
    assert is_zero(model.D("u").expr - (1 - 6 * nu * u**2))
    assert model.Q().expr == 0
    assert model.energy_map == [nu / 2, 0]


def test_mapping_3pn(eob):
    """Solution of Damour, Jaranowski and Schaefer, gr-qc/0005034, Sec. IV."""
    expected = {
        "a4": (R(94, 3) - R(41, 32) * sp.pi**2) * nu,
        "d3": 2 * (3 * nu - 26) * nu,
        "alpha3": 0,
        "q_4_2": 2 * (4 - 3 * nu) * nu,
        "g_3_0_0": -(1 + 3 * nu + 5 * nu**2) * nu / 16,
        "g_2_0_1": -(1 + 2 * nu - 11 * nu**2) * nu / 16,
        "g_1_2_1": -(12 + 48 * nu + 23 * nu**2) * nu / 24,
        "g_0_4_1": (24 + 7 * nu) * nu**2 / 16,
        # The solution printed in the preprint has 6 nu^2 here, but it does not
        # satisfy the equations it is obtained from (see below)
        "g_1_0_2": -(13 - 16 * nu + 8 * nu**2) * nu / 16,
        "g_0_2_2": -(115 + 116 * nu - 26 * nu**2) * nu / 48,
        "g_0_0_3": -(sp.pi**2 / 64 + R(155, 24)) * nu + R(3, 8) * nu**2 + nu**3 / 8,
    }
    for name, value in expected.items():
        assert is_zero(eob.coefficients[name] - value), name

    # The equations of the paper that involve g_1_0_2
    c2, c5, c7 = (eob.coefficients[f"g_{k}"] for k in ("2_0_1", "1_0_2", "0_0_3"))
    assert is_zero(
        2 * c2 - 2 * c5 - (R(3, 2) * nu - R(9, 4) * nu**2 + R(19, 8) * nu**3)
    )
    assert is_zero(
        c5 - c7 - (R(271, 48) + sp.pi**2 / 64) * nu - R(5, 8) * nu**2 + R(5, 8) * nu**3
    )


def test_mapping_lower_orders_do_not_depend_on_order(eob):
    lower = EOB(order=2).coefficients
    assert all(eob.coefficients[name] == value for name, value in lower.items())


def test_mapping_of_custom_hamiltonian():
    symbol = sp.Symbol("eta", positive=True)
    contributions = adm_hamiltonian(2, nu=symbol)
    model = EOB(order=2, nu=symbol, hamiltonian=contributions)
    assert model.coefficients["a3"] == 2 * symbol

    # A kinetic term that does not come from a relativistic particle
    p2 = sp.Symbol("p2")
    contributions[1] = contributions[1] + p2 * sp.Symbol("np2")
    with pytest.raises(ValueError, match="cannot be mapped"):
        EOB(order=1, nu=symbol, hamiltonian=contributions).coefficients
    with pytest.raises(ValueError, match="must contain"):
        EOB(order=3, nu=symbol, hamiltonian=contributions)


def test_canonical_transformation_agrees_with_coordschange():
    """p = dG/dq, Q = dG/dP reproduce Eob2Adm, up to 3PN differences."""
    model = EOB(order=2)
    q, P2, nP = sp.symbols("q P2 nP")
    G = model.generating_function(q, P2, nP).expr.subs(nu, R(1, 5))
    qx, qy, Px, Py = sp.symbols("qx qy Px Py")
    r = sp.sqrt(qx**2 + qy**2)
    G = G.subs({q: r, P2: Px**2 + Py**2, nP: (qx * Px + qy * Py) / r})
    args = (qx, qy, Px, Py)
    p_adm = sp.lambdify(args, [sp.diff(G, qx), sp.diff(G, qy)])
    q_eob = sp.lambdify(args, [sp.diff(G, Px), sp.diff(G, Py)])

    errors = []
    for scale in (1.0, 4.0):
        # Keep the velocity squared proportional to 1/r
        q_adm = np.array([60.0, 25.0]) * scale
        P = np.array([-0.03, 0.12]) / np.sqrt(scale)
        got_q, got_p = CoordsChange.Eob2Adm(
            np.array(q_eob(*q_adm, *P)), P, 0.2, PN_order=2
        )
        errors.append(
            [
                np.linalg.norm(got_q - q_adm) / np.linalg.norm(q_adm),
                np.linalg.norm(got_p - p_adm(*q_adm, *P)) / np.linalg.norm(P),
            ]
        )
    errors = np.array(errors)
    assert np.all(errors[0] < 1e-4)
    # 3PN differences scale as 1/r^3, i.e. they shrink by 64
    np.testing.assert_allclose(errors[0] / errors[1], 64, rtol=0.2)


def test_circular_invariants(eob, pnpedia):
    names = {
        "energy_circular_nonspinning_binding": eob.circular_energy(),
        "angular_momentum_circular_nonspinning_conservative": (
            eob.circular_angular_momentum()
        ),
    }
    for name, series in names.items():
        expected = pnpedia.get_pn_quantity(name, order=3, geometric_units=True)
        assert is_zero(series.expr - expected.expr), name


def test_hamiltonian_newtonian_limit_and_potential_override():
    model = EOB(order=2)
    values = {"u": 1e-6, "p_r": 1e-4, "p_phi": 900.0, "nu": 0.2}
    energy = float(model.hamiltonian()(**values)) - 1 / values["nu"]
    newtonian = 0.5 * (1e-8 + (900.0 * 1e-6) ** 2) - 1e-6
    assert energy == pytest.approx(newtonian, rel=1e-3)

    p_phi = sp.Symbol("p_phi")
    schwarzschild = model.effective_hamiltonian(p_r=sp.Integer(0), A=1 - 2 * u, D=1)
    assert is_zero(schwarzschild.expr**2 - (1 - 2 * u) * (1 + p_phi**2 * u**2))


def test_factorized_modes(eob, pnpedia):
    """Residual amplitudes of Damour, Iyer and Nagar, arXiv:0811.2069."""

    def eulerlog(m):
        return sp.EulerGamma + sp.log(2) + sp.log(x) / 2 + sp.log(m)

    def test_mass(expr):
        return expr.subs(nu, 0)

    # Through 2PN with full mass-ratio dependence
    rho_2pn = {
        (2, 1): 1
        + (23 * nu / 84 - R(59, 56)) * x
        + (617 * nu**2 / 4704 - 10993 * nu / 14112 - R(47009, 56448)) * x**2,
        (3, 3): 1
        + (2 * nu / 3 - R(7, 6)) * x
        + (149 * nu**2 / 330 - 1861 * nu / 990 - R(6719, 3960)) * x**2,
        (3, 2): 1
        + (320 * nu**2 - 1115 * nu + 328) / (270 * (3 * nu - 1)) * x
        + (
            3085640 * nu**4
            - 20338960 * nu**3
            - 4725605 * nu**2
            + 8050045 * nu
            - 1444528
        )
        / (1603800 * (1 - 3 * nu) ** 2)
        * x**2,
        (3, 1): 1
        + (-2 * nu / 9 - R(13, 18)) * x
        + (-829 * nu**2 / 1782 - 1685 * nu / 1782 + R(101, 7128)) * x**2,
    }
    # 3PN coefficients in the test-mass limit
    rho_3pn = {
        (2, 1): R(7613184941, 2607897600) - R(107, 105) * eulerlog(1),
        (3, 3): R(3203101567, 227026800) - R(26, 7) * eulerlog(3),
        (3, 1): R(11706720301, 6129723600) - R(26, 63) * eulerlog(1),
    }
    for (ell, emm), expected in rho_2pn.items():
        hlm = pnpedia.get_pn_quantity(
            f"h_{ell}_{emm}_circular_nonspinning_without_waveform",
            geometric_units=True,
        )
        order = 3 if (ell, emm) in rho_3pn else 2
        rho = eob.factorize_mode(ell, emm, hlm, order=order).rho
        assert is_zero(rho.truncate("x", 2).expr - expected), (ell, emm)
        if order == 3:
            third = rho.expr - rho.truncate("x", 2).expr
            difference = test_mass(third / x**3) - rho_3pn[ell, emm]
            assert is_zero(sp.expand_log(difference, force=True)), (ell, emm)

    # The (2, 2) mode, at 3PN with full mass-ratio dependence
    hlm = pnpedia.get_pn_quantity(
        "h_2_2_circular_nonspinning_without_waveform", geometric_units=True
    )
    mode = eob.factorize_mode(2, 2, hlm)
    f22 = (
        1
        + (55 * nu - 86) / 42 * x
        + (2047 * nu**2 - 6745 * nu - 4288) / 1512 * x**2
        + (
            R(114635, 99792) * nu**3
            - R(227875, 33264) * nu**2
            + R(41, 96) * sp.pi**2 * nu
            - R(34625, 3696) * nu
            - R(856, 105) * eulerlog(2)
            + R(21428357, 727650)
        )
        * x**3
    )
    assert is_zero(sp.expand_log(mode.f.expr - f22, force=True))
    assert is_zero(mode.newtonian.expr - 8 * sp.sqrt(sp.pi / 5) * nu * x)
    # The tail is the origin of the half-integer orders
    assert mode.amplitude.expr.coeff(x ** R(3, 2)) == 2 * sp.pi

    # The same, with the energy taken from PNPedia
    energy = pnpedia.get_pn_quantity(
        "energy_circular_nonspinning_binding", geometric_units=True
    )
    assert is_zero(factorize_mode(2, 2, hlm, energy).rho.expr - mode.rho.expr)


def test_factorize_mode_with_renamed_symbols(pnpedia):
    eta, y = sp.Symbol("eta", positive=True), sp.Symbol("x", positive=True)
    name = "h_2_2_circular_nonspinning_without_waveform"
    hlm = pnpedia.get_pn_quantity(
        name, geometric_units=True, rename={"nu": eta, "x": y}
    )
    rho = EOB(order=1, nu=eta).factorize_mode(2, 2, hlm).rho
    assert is_zero(rho.expr - 1 - (55 * eta - 86) / 84 * y)

    with pytest.raises(ValueError, match="different assumptions"):
        EOB(order=1, nu=sp.Symbol("nu", positive=True)).factorize_mode(
            2, 2, pnpedia.get_pn_quantity(name, geometric_units=True)
        )


def test_factorize_mode_validation(eob):
    energy = eob.circular_energy()
    with pytest.raises(ValueError, match="known only through relative 1PN"):
        factorize_mode(2, 2, nu * x * (1 + x), energy, order=2)
    with pytest.raises(ValueError, match="energy is known only"):
        factorize_mode(2, 2, nu * x * (1 + x**5), energy, order=5)
    with pytest.raises(ValueError, match="angular momentum"):
        factorize_mode(2, 1, nu * x * (1 + x), energy, order=1)
    with pytest.raises(ValueError, match="0 < emm <= ell"):
        factorize_mode(2, 0, nu * x * (1 + x), energy, order=1)
    with pytest.raises(ValueError, match="only known through 3PN"):
        eob.factorize_mode(2, 2, nu * x, order=4)


@pytest.mark.parametrize("ell, emm", [(2, 2), (3, 2), (4, 4)])
def test_tail_factor_modulus(ell, emm):
    omega, energy = 0.07, 0.98
    tail = complex(tail_factor(ell, emm, omega, energy).evalf())
    squared = float(tail_factor_squared(ell, emm, omega, energy).evalf())
    assert abs(tail) ** 2 == pytest.approx(squared, rel=1e-12)


def test_effective_energy_inverts_eob_map():
    h_eff = sp.Symbol("h_eff", positive=True)
    energy = sp.sqrt(1 + 2 * nu * (h_eff - 1)) - 1
    assert is_zero(effective_energy(energy, nu) - h_eff)
