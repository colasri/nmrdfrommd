"""Compare the correlation function of NMRD with a naive reference implementation.

The reference below is deliberately simple and independent of the package:
no FFT, no spherical harmonics, no batching, and float64 throughout. It
follows the definition directly,

    G_m(t) = (1 / N_i) sum_i sum_j < F_m(t0 + t) F_m*(t0) >_t0,

with the average over all time origins t0, and with F_m written in
Cartesian coordinates (r = r_i - r_j, using the package's normalisation):

    F_0 = (3 z^2 / r^2 - 1) / r^3
    F_1 = -z (x + i y) / r^5
    F_2 = (x + i y)^2 / r^5

It is only fast enough for tiny systems, which is all it needs: it guards
the result of NMRD while the implementation is optimised.
"""

import numpy as np
import pytest
from synthetic import water_box_universe

from nmrdfrommd import NMRD


def reference_kernels(rij):
    """F_0, F_1, F_2 for displacement vectors rij, shape (..., 3)."""
    x, y, z = rij[..., 0], rij[..., 1], rij[..., 2]
    r2 = x**2 + y**2 + z**2
    r3 = r2**1.5
    xy = x + 1j * y
    return np.stack([(3 * z**2 / r2 - 1) / r3, -z * xy / (r2 * r3), xy**2 / (r2 * r3)])


def reference_gij(
    u,
    atom_group,
    neighbor_group,
    type_analysis="full",
    isotropic=True,
    pbc=True,
    hydrogen_per_atom=1.0,
):
    """Correlation function G_m(t), shape (dim, n_frames), by direct summation."""
    positions = np.array([ts.positions for ts in u.trajectory], dtype=np.float64)
    boxes = np.array([ts.dimensions[:3] for ts in u.trajectory], dtype=np.float64)
    n_frames = len(positions)
    dim = 1 if isotropic else 3

    gij = np.zeros((dim, n_frames))
    for i in atom_group:
        for j in neighbor_group:
            if j.index == i.index:
                continue
            same_molecule = i.resid == j.resid
            if type_analysis == "intra_molecular" and not same_molecule:
                continue
            if type_analysis == "inter_molecular" and same_molecule:
                continue

            rij = positions[:, i.index] - positions[:, j.index]
            if pbc:
                rij -= boxes * np.round(rij / boxes)
            F = reference_kernels(rij)[:dim]  # shape (dim, n_frames)

            for lag in range(n_frames):
                products = F[:, lag:] * np.conj(F[:, : n_frames - lag])
                gij[:, lag] += products.real.mean(axis=1)

    return gij / len(atom_group) * hydrogen_per_atom


def assert_close_to_reference(actual, expected):
    """Equal up to float32 precision, relative to the largest value."""
    scale = np.abs(expected).max()
    np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=1e-5 * scale)


@pytest.fixture(scope="module")
def universe():
    """Eight water-like molecules, crossing the box boundaries, 24 frames."""
    return water_box_universe(n_per_side=2, n_frames=24, seed=3)


@pytest.mark.parametrize("isotropic", [True, False])
@pytest.mark.parametrize("pbc", [True, False])
@pytest.mark.parametrize(
    "type_analysis", ["full", "intra_molecular", "inter_molecular"]
)
def test_gij_matches_reference(universe, type_analysis, isotropic, pbc):
    """All H atoms as targets and neighbours, for each analysis option."""
    hydrogens = universe.select_atoms("name H")

    results = NMRD(
        universe,
        hydrogens,
        type_analysis=type_analysis,
        isotropic=isotropic,
        pbc=pbc,
    ).run_analysis()

    expected = reference_gij(
        universe, hydrogens, hydrogens, type_analysis, isotropic, pbc
    )
    assert_close_to_reference(results["gij"], expected)


@pytest.mark.parametrize("isotropic", [True, False])
def test_gij_matches_reference_with_distinct_groups(universe, isotropic):
    """Targets (H) differ from neighbours (all atoms), with hydrogen_per_atom."""
    hydrogens = universe.select_atoms("name H")

    results = NMRD(
        universe,
        hydrogens,
        neighbor_group=universe.atoms,
        isotropic=isotropic,
        hydrogen_per_atom=2.0,
    ).run_analysis()

    expected = reference_gij(
        universe,
        hydrogens,
        universe.atoms,
        isotropic=isotropic,
        hydrogen_per_atom=2.0,
    )
    assert_close_to_reference(results["gij"], expected)


@pytest.mark.parametrize("n_frames", [7, 8])
def test_gij_matches_reference_for_odd_and_even_frame_counts(n_frames):
    """FFT-based code paths often depend on the parity of the length."""
    u = water_box_universe(n_per_side=2, n_frames=n_frames, seed=4)
    hydrogens = u.select_atoms("name H")

    results = NMRD(u, hydrogens).run_analysis()

    assert_close_to_reference(results["gij"], reference_gij(u, hydrogens, hydrogens))


def test_reference_on_a_rigid_dipole(rigid_dipole_universe):
    """Check of the reference itself: a frozen pair gives G_0 = 4 / r^6."""
    u, group, r = rigid_dipole_universe

    gij = reference_gij(u, group, group)

    np.testing.assert_allclose(gij[0], 4 / r**6)
