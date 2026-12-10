"""Results that must not change when the input is transformed trivially.

Unlike the reference and snapshot tests, these do not depend on any
particular value. They state properties the analysis must keep, however
it is implemented: the order of the atoms, the origin of the coordinates,
and which periodic image an atom is written in carry no physics.
"""

import numpy as np
import pytest
from synthetic import build_universe, water_box_coordinates

from nmrdfrommd import NMRD

N_PER_SIDE, N_FRAMES = 2, 16


@pytest.fixture(scope="module")
def water():
    """Coordinates, box and residue ids of a small water-like system."""
    coords, box = water_box_coordinates(N_PER_SIDE, N_FRAMES, seed=5)
    resids = list(np.repeat(np.arange(1, N_PER_SIDE**3 + 1), 3))
    names = ["O", "H", "H"] * N_PER_SIDE**3
    return coords, box, resids, names


def analyse(coords, box, resids, names, **kwargs):
    u = build_universe(coords, names, resids, box=box)
    return NMRD(u, u.select_atoms("name H"), **kwargs).run_analysis()


def assert_same_results(actual, expected):
    for key in ("gij", "J", "R1", "R2"):
        scale = np.abs(expected[key]).max()
        np.testing.assert_allclose(
            actual[key], expected[key], rtol=1e-5, atol=1e-5 * scale, err_msg=key
        )


@pytest.mark.parametrize("isotropic", [True, False])
@pytest.mark.parametrize("type_analysis", ["full", "intra_molecular"])
def test_order_of_atoms_does_not_matter(water, type_analysis, isotropic):
    """Reversing the order of all atoms (and molecules) gives the same results."""
    coords, box, resids, names = water
    kwargs = {"type_analysis": type_analysis, "isotropic": isotropic}

    reference = analyse(coords, box, resids, names, **kwargs)
    reversed_ = analyse(coords[:, ::-1], box, resids[::-1], names[::-1], **kwargs)

    assert_same_results(reversed_, reference)


@pytest.mark.parametrize("pbc", [True, False])
def test_translating_the_system_does_not_matter(water, pbc):
    """Only relative positions enter the dipolar coupling."""
    coords, box, resids, names = water
    shift = np.array([1.7, -2.3, 0.4], dtype=np.float32)

    reference = analyse(coords, box, resids, names, pbc=pbc, isotropic=False)
    shifted = analyse(coords + shift, box, resids, names, pbc=pbc, isotropic=False)

    assert_same_results(shifted, reference)


def test_periodic_image_of_an_atom_does_not_matter(water):
    """With PBC, moving atoms by whole box vectors changes nothing."""
    coords, box, resids, names = water
    images = coords.copy()
    images[:, 1] += box[0]  # one H atom, one box length along x
    images[:, 4, 1] -= 2 * box[1]  # another, two box lengths along -y
    images[:, 6:9, 2] += box[2]  # a whole molecule, along z

    reference = analyse(coords, box, resids, names, isotropic=False)
    moved = analyse(images, box, resids, names, isotropic=False)

    assert_same_results(moved, reference)
