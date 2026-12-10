"""Open questions: behaviours that may deserve a closer look.

These points are less certain than those in test_points_to_check.py. Some
depend on modelling choices (how to estimate error bars, whether to
damp the noisy tail of the correlation function), others have a small
practical effect (float32 precision), or concern a case the code does
not claim to support yet (heteronuclear pairs). They are written down to
help the discussion, not as a list of bugs.

Each test describes the behaviour we would expect, what we observe
instead, and a possible explanation. The tests follow the same
conventions as test_points_to_check.py: they are marked
``xfail(strict=True, raises=...)``, so they do not break the test suite.
If the code changes so that a test passes, pytest reports it, and the
marker can be removed. If the current behaviour turns out to be
intended, the test should simply be removed.

To see what each test observes, run:

    uv run pytest tests/test_open_questions.py --runxfail
"""

import numpy as np
import pytest

from nmrdfrommd import NMRD
from nmrdfrommd.constants import GYROMAGNETIC_RATIOS
from nmrdfrommd.fourier import compute_spectral_density


def to_check(reason, raises=AssertionError):
    """Mark a test whose expectation is currently not met (by raising `raises`)."""
    return pytest.mark.xfail(strict=True, raises=raises, reason=reason)


# --- Averaging over atoms -------------------------------------------------


@pytest.fixture
def tumbling_pairs_universe(make_universe):
    """Three molecules of two H atoms 1.5 A apart, randomly oriented at each frame.

    Atoms 2k and 2k+1 form molecule k+1. Within a molecule, both H atoms see
    the same H-H vector (up to its sign), so they are equivalent by symmetry
    and have exactly the same intra-molecular correlation function.
    """
    n_frames, n_molecules, bond = 64, 3, 1.5
    rng = np.random.default_rng(1)

    centers = np.array([[10.0 + 10.0 * k, 25.0, 25.0] for k in range(n_molecules)])
    directions = rng.normal(size=(n_frames, n_molecules, 3))
    directions /= np.linalg.norm(directions, axis=-1, keepdims=True)

    coords = np.zeros((n_frames, 2 * n_molecules, 3))
    coords[:, 0::2] = centers
    coords[:, 1::2] = centers + bond * directions
    resids = [k + 1 for k in range(n_molecules) for _ in range(2)]

    return make_universe(coords, ["H"] * len(resids), resids)


@pytest.fixture
def equivalent_atoms_results(tumbling_pairs_universe):
    """Intra-molecular results for both H of each molecule, and for one H only.

    The two H atoms of a molecule are equivalent by symmetry (see the
    fixture), so both analyses average identical correlation functions and
    must give the same R1.
    """
    u = tumbling_pairs_universe
    both = NMRD(u, u.atoms, type_analysis="intra_molecular")
    one = NMRD(
        u, u.atoms[0::2], neighbor_group=u.atoms, type_analysis="intra_molecular"
    )
    return both.run_analysis(), one.run_analysis()


@to_check("the error bar may treat every atom as an independent sample")
def test_error_bar_does_not_shrink_with_equivalent_atoms(equivalent_atoms_results):
    """We expect the second, equivalent H of each molecule not to shrink
    the error bar.

    The second H atom has the same correlation function as the first, so
    it adds no information. We observe that the error bar shrinks by about
    1.6 when it is included, although R1 is unchanged. A possible
    explanation is that the standard error is computed over atoms, as if
    they were independent. An estimate based on independent units
    (molecules, or blocks of time) would give the same error bar in both
    cases. This may also simply be worth documenting.
    """
    both, one = equivalent_atoms_results

    # rtol=1e-4: R1 is only equal to single precision (see the next test).
    np.testing.assert_allclose(both["R1"], one["R1"], rtol=1e-4)
    np.testing.assert_allclose(both["R1_err"], one["R1_err"], rtol=0.1)


@to_check("correlation functions seem to be accumulated in float32")
def test_equivalent_atoms_give_the_same_R1_to_double_precision(
    equivalent_atoms_results,
):
    """We expect identical correlation functions to give the same R1, up to
    double-precision rounding.

    In exact arithmetic both results are identical, so in double precision
    they would agree to about 1e-15. We observe relative differences of up
    to 2e-6 for 6 atoms. A possible explanation is that correlation
    functions are stored and summed in float32 (relative precision about
    1e-7), so the difference may grow with the number of atoms. The effect
    is probably negligible next to statistical noise.
    """
    both, one = equivalent_atoms_results

    np.testing.assert_allclose(both["R1"], one["R1"], rtol=1e-10)


# --- Heteronuclear pairs --------------------------------------------------


@to_check("the gyromagnetic ratio of 1H seems to be used for both spins")
def test_R1_of_a_heteronuclear_pair(make_rigid_pair):
    """We expect an H-F pair to relax H at (2/3) (gamma_F / gamma_H)^2 times
    the H-H rate.

    The dipolar coupling scales as gamma_I^2 gamma_S^2, and the
    spectral density combination differs for unlike spins. In the extreme
    narrowing limit (here, zero frequency), the Solomon equations give
    R1 = (3/2) c gamma_H^4 for like spins and R1 = c gamma_H^2 gamma_F^2
    for unlike spins, for the same geometry and spin 1/2 (A. Abragam,
    The Principles of Nuclear Magnetism, 1961, chap. VIII). Hence the
    ratio above, about 0.59. We observe the same R1 for both pairs, with
    no warning. The code notes that only 1H is supported for now, so this
    is a known limitation rather than a bug; a warning when the
    neighbours are not hydrogens could still prevent surprises.

    This test assumes the species is read from the atoms' ``elements``
    attribute, which the fixture sets. It only accepts a correct
    heteronuclear result: if unlike spins are instead rejected with an
    error, the test should be rewritten accordingly.
    """
    R1_at_zero_frequency = {}
    for neighbor in ("H", "F"):
        u = make_rigid_pair(names=("H", neighbor))
        nmrd = NMRD(u, atom_group=u.atoms[[0]], neighbor_group=u.atoms[[1]])
        R1_at_zero_frequency[neighbor] = nmrd.run_analysis()["R1"][0]

    gamma_H, gamma_F = GYROMAGNETIC_RATIOS["H"], GYROMAGNETIC_RATIOS["F"]
    expected_ratio = (2 / 3) * (gamma_F / gamma_H) ** 2

    ratio = R1_at_zero_frequency["F"] / R1_at_zero_frequency["H"]
    assert ratio == pytest.approx(expected_ratio, rel=1e-6)


# --- Spectral density -----------------------------------------------------


@to_check("all lags are used, including those averaged over few samples")
def test_spectral_density_is_robust_to_noise_at_the_longest_lags():
    """We expect statistical noise in the last 1 % of lags to barely
    change J.

    From a trajectory of n frames, the correlation at lag k is an
    average over only n - k samples, so its statistical error is about
    G(0) / sqrt(n - k): at the last lag it is as large as G(0) itself.
    Such lags carry little information, and could be discarded or damped
    (truncation, window) before the Fourier transform. Here this noise is
    added to an exact exponential G, and we check that J stays within 1 %
    of J(0) of the noise-free result. We observe a change of about 6 %.
    Whether this matters for real trajectories is an open question.
    """
    tau_ps, dt_ps = 1.0, 0.01
    t = np.arange(0, 50 * tau_ps, dt_ps)
    G_exact = np.exp(-t / tau_ps)

    n_noisy = len(t) // 100
    samples_per_lag = np.arange(n_noisy, 0, -1)  # n - k, for the last n_noisy lags
    noise = np.random.default_rng(0).normal(size=n_noisy) / np.sqrt(samples_per_lag)
    G_noisy = G_exact.copy()
    G_noisy[-n_noisy:] += noise  # G(0) = 1, so the noise is G(0) / sqrt(n - k)

    _, J_exact = compute_spectral_density(t, G_exact[np.newaxis, :], dim=1)
    _, J_noisy = compute_spectral_density(t, G_noisy[np.newaxis, :], dim=1)

    np.testing.assert_allclose(J_noisy[0], J_exact[0], atol=0.01 * J_exact[0, 0])
