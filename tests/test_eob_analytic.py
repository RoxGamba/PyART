"""Tests of the EOB mapping and of the waveform factorization."""

import os

import pytest
import sympy as sp

from PyART.analytic import (
    EOB,
    LEOB,
    PNPedia,
    adm_hamiltonian,
)
from PyART.analytic.eob import (
    effective_energy,
    nonlocal_coefficients,
    newtonian_prefactor,
    tail_factor,
    tail_series,
)

R = sp.Rational
nu, x, u = sp.symbols("nu x u")

BUNDLED_PNPEDIA_PATH = os.path.join(os.path.dirname(__file__), "PNPedia")


@pytest.fixture(scope="module")
def pnpedia():
    return PNPedia(path=BUNDLED_PNPEDIA_PATH, download=True)


@pytest.fixture(scope="module")
def eob():
    return EOB(order=3)


@pytest.fixture(scope="module")
def eob_4pn():
    return EOB(order=4)


def is_zero(expr):
    return sp.simplify(sp.expand(sp.expand_log(expr, force=True))) == 0


def get_mode(catalog, ell, emm, **kwargs):
    name = f"h_{ell}_{emm}_circular_nonspinning_without_waveform"
    return catalog.get_pn_quantity(name, geometric_units=True, **kwargs)


def test_mapping_3pn(eob):
    """Solution of Damour, Jaranowski and Schaefer, gr-qc/0005034."""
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

    assert eob.energy_map == [nu / 2, 0, 0]
    q, P2, nP = sp.symbols("q P2 nP")
    G = eob.generating_function().expr
    assert is_zero(
        G.expand().coeff(nP, 3).coeff(P2, 0).coeff(q, -1) - expected["g_0_2_2"]
    )

    # The Hamiltonian, against Schwarzschild and with other potentials
    p_r, p_phi = sp.symbols("p_r p_phi")
    square = (1 - 2 * u) * (1 + p_phi**2 * u**2 + (1 - 2 * u) * p_r**2)
    assert is_zero(eob.effective_hamiltonian().expr.subs(nu, 0) ** 2 - square)
    h_eff = eob.effective_hamiltonian(A=1 - 2 * u, D=1).expr
    assert is_zero(h_eff**2 - square - (1 - 2 * u) * eob.Q().expr)
    energy = nu * eob.hamiltonian(A=1 - 2 * u, D=1).expr - 1
    assert is_zero(effective_energy(energy, nu) - h_eff)


def test_mapping_4pn_local():
    """Local part of Damour, Jaranowski and Schaefer, arXiv:1502.07245."""
    local = EOB(order=4, include_nonlocal=False).coefficients
    pi2 = sp.pi**2
    dbar4 = (R(7243, 45) - R(23761, 1536) * pi2) * nu
    dbar4 += (R(123, 16) * pi2 - 260) * nu**2
    expected = {
        "alpha4": 0,
        "a5": (-R(4237, 60) + R(2275, 512) * pi2) * nu
        + (R(41, 32) * pi2 - R(221, 6)) * nu**2,
        "a5_log": -R(128, 5) * nu,
        # The paper gives the expansion of 1 / D
        "d4": (6 * nu) ** 2 - dbar4,
        "d4_log": R(1184, 15) * nu,
        "q_4_3": 20 * nu - 83 * nu**2 + 10 * nu**3,
        "q_4_3_log": 0,
        "q_6_2": -R(9, 5) * nu - R(27, 5) * nu**2 + 6 * nu**3,
        "q_6_2_log": 0,
    }
    for name, value in expected.items():
        assert is_zero(local[name] - value), name


def test_nonlocal_coefficients():
    """arXiv:1502.07245, and arXiv:2007.11239 for the p_r^8 term."""
    log, gamma = sp.log, sp.EulerGamma
    expected = {
        "a5": R(128, 5) * (gamma + 2 * log(2)),
        "a5_log": R(192, 5),
        "d4": R(864, 5)
        - R(1184, 15) * gamma
        + R(6496, 15) * log(2)
        - R(2916, 5) * log(3),
        "d4_log": -R(592, 5),
        "q_4_3": -R(5608, 15) + R(496256, 45) * log(2) - R(33048, 5) * log(3),
        "q_6_2": -R(4108, 15)
        - R(2358912, 25) * log(2)
        + R(1399437, 50) * log(3)
        + R(390625, 18) * log(5),
        "q_8_1": -R(35772, 175)
        + R(21668992, 45) * log(2)
        + R(6591861, 350) * log(3)
        - R(27734375, 126) * log(5),
    }
    got = nonlocal_coefficients(nu, max_power=8)
    assert set(got) == set(expected)
    for name, value in expected.items():
        assert is_zero(got[name] - nu * value), name
    # Lower orders do not depend on where the expansion stops
    lower = nonlocal_coefficients(nu)
    assert "q_8_1" not in lower
    assert all(is_zero(got[name] - value) for name, value in lower.items())


def test_4pn_potential_and_circular_invariants(eob_4pn, pnpedia):
    """Tails included, the 4PN dynamics agrees with the literature."""
    a5 = (
        R(2275, 512) * sp.pi**2
        - R(4237, 60)
        + R(128, 5) * sp.EulerGamma
        + R(256, 5) * sp.log(2)
    ) * nu + (R(41, 32) * sp.pi**2 - R(221, 6)) * nu**2
    a5 += R(64, 5) * nu * sp.log(u)
    difference = eob_4pn.A("u").expr - EOB(order=3).A("u").expr
    assert is_zero(difference - a5 * u**5)

    names = {
        "energy_circular_nonspinning_conservative": eob_4pn.circular_energy(),
        "angular_momentum_circular_nonspinning_conservative": (
            eob_4pn.circular_angular_momentum()
        ),
    }
    for name, series in names.items():
        expected = pnpedia.get_pn_quantity(name, geometric_units=True)
        assert is_zero(series.expr - expected.expr), name


def test_newtonian_prefactors(pnpedia):
    for ell in range(2, 7):
        for emm in range(1, ell + 1):
            leading = get_mode(pnpedia, ell, emm, order=0).expr
            ratio = leading / newtonian_prefactor(ell, emm).expr
            assert is_zero(ratio - 1), (ell, emm)
    delta = sp.Symbol("delta")
    for ell, emm in ((2, 1), (3, 3), (4, 3)):
        full = newtonian_prefactor(ell, emm).expr
        bare = newtonian_prefactor(ell, emm, include_delta=False).expr
        assert is_zero(full - delta * bare)


def test_factorized_modes(eob_4pn, pnpedia):
    """Henry, Blanchet and Faye, arXiv:2210.15602.

    For the (2, 1) mode, this corrects the phase of arXiv:0811.2069.
    """

    def log_term(m):
        return sp.EulerGamma + sp.log(2 * m) + sp.log(x) / 2

    pi2, d32 = sp.pi**2, 1 - 3 * nu
    f = {
        (2, 2): (
            -R(43, 21) + R(55, 42) * nu,
            -R(536, 189) - R(6745, 1512) * nu + R(2047, 1512) * nu**2,
            R(21428357, 727650)
            - R(856, 105) * log_term(2)
            + (-R(34625, 3696) + R(41, 96) * pi2) * nu
            - R(227875, 33264) * nu**2
            + R(114635, 99792) * nu**3,
        ),
        (2, 1): (
            -R(59, 28) + R(23, 42) * nu,
            -R(5, 9) - R(269, 126) * nu + R(85, 252) * nu**2,
            R(88404893, 11642400)
            - R(214, 105) * log_term(1)
            + (R(86699, 66528) - R(41, 384) * pi2) * nu
            - R(37241, 66528) * nu**2
            + R(9365, 49896) * nu**3,
        ),
        (3, 3): (
            -R(7, 2) + 2 * nu,
            -R(443, 440) - R(3401, 330) * nu + R(887, 330) * nu**2,
            R(147471561, 2802800)
            - R(78, 7) * log_term(3)
            + (-R(17161, 2860) + R(41, 64) * pi2) * nu
            - R(27409, 1560) * nu**2
            + R(8237, 2860) * nu**3,
        ),
        (3, 2): (
            (-R(164, 45) + R(223, 18) * nu - R(32, 9) * nu**2) / d32,
            (
                R(854, 495)
                - R(23443, 2376) * nu
                + R(31721, 1485) * nu**2
                - R(4943, 1485) * nu**3
            )
            / d32,
        ),
    }
    # Coefficients of omega E, v^5, (omega E)^2 and v^7
    phases = {
        (2, 2): (
            R(7, 3),
            -24 * nu,
            R(428, 105) * sp.pi,
            nu * (R(30995, 1134) + R(3662, 135) * nu),
        ),
        (2, 1): (R(2, 3), -R(25, 2) * nu, R(107, 105) * sp.pi),
        (3, 3): (R(13, 10), -R(80897, 2430) * nu, R(39, 7) * sp.pi),
        (3, 2): (
            (R(2, 3) + R(11, 5) * nu) / d32,
            nu
            * (-R(87893, 5400) + R(66871, 600) * nu - R(28691, 150) * nu**2)
            / d32**2,
        ),
    }
    # omega E through relative 2PN order
    omega_e = 1 + eob_4pn.circular_energy(x).truncate(x, 2).expr
    for (ell, emm), amplitude in f.items():
        order = {(2, 2): R(7, 2), (3, 2): R(5, 2)}.get((ell, emm), 3)
        residual = eob_4pn.factorize_mode(
            ell, emm, get_mode(pnpedia, ell, emm), order=order
        )
        got_f, got_phase = eob_4pn.amplitude_and_phase(residual, order=order)
        expected = 1 + sum(c * x ** (k + 1) for k, c in enumerate(amplitude))
        assert is_zero(got_f.expr - expected), (ell, emm)

        linear, *others = phases[ell, emm]
        expected = linear * sp.expand(x ** R(3, 2) * omega_e)
        for c, power in zip(others, (R(5, 2), 3, R(7, 2))):
            expected += c * x**power
        expected = sum(
            t
            for t in sp.Add.make_args(sp.expand(expected))
            if t.as_coeff_exponent(x)[1] <= order
        )
        assert is_zero(got_phase.expr - expected), (ell, emm)

    # Factors can also be exact functions
    series = eob_4pn.factorize_mode(2, 2, x + 2 * x**2, order=1, remove=[x / (1 - x)])
    assert is_zero(series.expr - (1 + x))


def test_spinning_odd_m_mode(eob, pnpedia):
    """Without delta in the prefactor, nothing is singular for equal masses."""
    h21 = pnpedia.get_pn_quantity(
        "core-post-newtonian-quantities_circular-orbits_spinning_nonprecessing_"
        "without-tidal-effects_waveform_h_2_1",
        geometric_units=True,
    )
    delta, sigma = sp.symbols("delta sigma")
    residual = eob.factorize_mode(2, 1, h21, order=1, include_delta=False)
    assert is_zero(residual.expr.coeff(x, 0) - delta)
    # Leading spin term, -3/2 (X_1 chi_1 - X_2 chi_2) v
    assert is_zero(residual.expr.coeff(sp.sqrt(x)) - R(3, 2) * sigma)
    assert is_zero(residual.expr.coeff(x) - delta * (R(23, 42) * nu - R(59, 28)))


def test_tail_series_agrees_with_exact_tail():
    """Up to the logarithms that PN modes absorb in the phase."""
    ell, emm, value = 3, 2, 1e-4
    omega = value**1.5
    exact = complex(tail_factor(ell, emm, omega, r0=1).evalf(30))
    omega0 = sp.exp(R(11, 12) - sp.EulerGamma) / 4
    shift = -2 * emm * omega * sp.log(omega / omega0)
    exact *= complex(sp.exp(sp.I * shift).evalf(30))
    series = complex(tail_series(ell, emm, order=6).expr.subs(x, value).evalf(30))
    assert series == pytest.approx(exact, rel=1e-14)


def angle_3pm(gamma, j):
    """Conservative 3PM angle, from the LEOB potential given in arXiv:2603.22467."""
    h = sp.sqrt(1 + 2 * nu * (gamma - 1))
    p2 = gamma**2 - 1
    a2 = 3 * (h - 1) * (5 * gamma**2 - 1) / (h * (3 * gamma**2 - 1))
    polynomial = 1 - 14 * gamma**2 + 61 * gamma**4 - 88 * gamma**6 + 40 * gamma**8
    a3 = 9 * h * (1 - h) * polynomial
    polynomial = 50 * gamma - 72 * gamma**3 - 6 * gamma**5 + 28 * gamma**7
    a3 += 2 * nu * (3 * gamma**2 - 1) * polynomial
    logarithm = sp.asinh(sp.sqrt((gamma - 1) / 2)) * sp.sqrt(p2)
    polynomial = 3 + 9 * gamma**2 - 16 * gamma**4 + 4 * gamma**6
    a3 += 24 * nu * (3 * gamma**2 - 1) * polynomial * logarithm
    a3 /= h**2 * p2**2 * (1 - 7 * gamma**2 + 12 * gamma**4)
    return LEOB(1 - 2 * u + a2 * u**2 + a3 * u**3).scattering_angle(3, j=j)


def test_eob_from_published_scattering_angle():
    """No input from the ADM Hamiltonian is used here."""
    gamma, j = sp.symbols("gamma j")
    angle = angle_3pm(gamma, j)
    coefficients = angle.series_coefficients(j)
    h = sp.sqrt(1 + 2 * nu * (gamma - 1))
    expected = 2 * (2 * gamma**2 - 1) / sp.sqrt(gamma**2 - 1)
    assert sp.simplify(coefficients[-1] - expected) == 0
    expected = 3 * sp.pi * (5 * gamma**2 - 1) / (4 * h)
    assert sp.simplify(coefficients[-2] - expected) == 0

    model, reference = EOB.from_scattering_angle(angle, order=2), EOB(order=2)
    for name, value in model.coefficients.items():
        assert is_zero(value - reference.coefficients[name]), name
    assert is_zero(model.circular_energy().expr - reference.circular_energy().expr)
    with pytest.raises(ValueError, match="generating function"):
        model.generating_function()


def test_3pn_scattering_angle_round_trip(eob):
    angle = eob.scattering_angle()
    model = EOB.from_scattering_angle(angle, order=3)
    for name, value in model.coefficients.items():
        assert is_zero(value - eob.coefficients[name]), name


def test_leob_from_scattering_angle():
    """Appendix B of arXiv:2603.22467, for generic angles."""
    gamma, j, c2, c3 = sp.symbols("gamma j chi2 chi3")
    p2 = gamma**2 - 1
    angle = 2 * (2 * gamma**2 - 1) / sp.sqrt(p2) / j + c2 / j**2 + c3 / j**3
    potential = LEOB.from_scattering_angle(angle, 3).A.series_coefficients("u")
    a2 = (4 * c2 / sp.pi + 3 - 15 * gamma**2) / (1 - 3 * gamma**2)
    denominator = p2**2 * (12 * gamma**4 - 7 * gamma**2 + 1)
    a3 = -R(3, 2) * (3 * gamma**2 - 1) * p2 ** R(3, 2) * c3
    a3 += 12 * (8 * gamma**6 - 16 * gamma**4 + 9 * gamma**2 - 1) * c2 / sp.pi
    a3 -= 168 * gamma**8 - 368 * gamma**6 + 249 * gamma**4 - 51 * gamma**2 + 4
    for power, value in {0: 1, 1: -2, 2: a2, 3: a3 / denominator}.items():
        assert sp.simplify(potential[power] - value) == 0


def test_validation(eob, eob_4pn):
    """Wrong input gives an explanation, not a wrong result."""
    j, p2, np2 = sp.symbols("j p2 np2")
    # A kinetic term that does not come from a relativistic particle
    kinetic = adm_hamiltonian(1)
    kinetic[1] += p2 * np2
    logarithms = adm_hamiltonian(4) + [sp.Integer(0)]
    angle = eob.scattering_angle(3).expr
    mode, from_angle = nu * x * (1 + x), EOB.from_scattering_angle
    other_nu = EOB(order=1, nu=sp.Symbol("nu", positive=True))
    errors = {
        "cannot be mapped": lambda: EOB(1, hamiltonian=kinetic).coefficients,
        "must contain": lambda: EOB(3, hamiltonian=kinetic),
        "highest PN order": lambda: EOB(5, hamiltonian=logarithms).coefficients,
        "must be even": lambda: nonlocal_coefficients(max_power=5),
        "0 < emm <= ell": lambda: eob.newtonian(2, 0),
        "Unknown factor": lambda: eob.factorize_mode(2, 2, mode, remove="sauce"),
        "only known through 3PN": lambda: eob.factorize_mode(2, 2, mode, order=4),
        "different assumptions": lambda: other_nu.factorize_mode(2, 2, mode),
        "higher order than": lambda: eob.factorize_mode(2, 2, mode, remove=[x**2]),
        "real and nonzero": lambda: eob.amplitude_and_phase(sp.I * (1 + x)),
        "at most 3PN": lambda: eob_4pn.scattering_angle(),
        "must be 1, 2 or 3": lambda: from_angle(1 / j, order=4),
        "needed through": lambda: from_angle(1 / j, order=2),
        "No EOB model": lambda: from_angle(2 * angle, order=2),
        "not conservative": lambda: from_angle(angle + 1 / j**3, order=2),
    }
    for message, function in errors.items():
        with pytest.raises(ValueError, match=message):
            function()
    with pytest.warns(UserWarning, match="beyond relative 1PN order"):
        eob.factorize_mode(2, 2, mode, order=2)
