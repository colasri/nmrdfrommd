"""Synthetic water-like trajectories, shared by the tests and the benchmark.

The molecules are not physical: each one is an O atom that fluctuates around
a site of a cubic lattice, with two H atoms at a fixed H-O-H angle, whose
orientation wobbles over time. This is
enough to give non-trivial, reproducible correlation functions, with:

- molecules (residues), for the intra- and inter-molecular analyses;
- atoms that cross the box boundaries, to exercise periodic boundaries;
- no two atoms ever very close, so that 1/r^3 stays moderate, and the
  intra- and inter-molecular contributions to G are of similar size.
  The tests can then detect an error in either of them.
"""

import MDAnalysis as mda
import numpy as np
from MDAnalysis.coordinates.memory import MemoryReader

# Orthorhombic box: lengths in Angstrom, angles in degrees.
DEFAULT_BOX = (50.0, 50.0, 50.0, 90.0, 90.0, 90.0)


def build_universe(coords, names, resids, dt=1.0, box=DEFAULT_BOX):
    """Build an in-memory universe.

    Parameters
    ----------
    coords : array-like, shape (n_frames, n_atoms, 3)
        Positions in Angstrom.
    names : list of str
        Atom names, also used as elements.
    resids : list of int
        Residue (molecule) id of each atom.
    dt : float
        Time between frames, in ps.
    box : sequence of 6 floats or None
        Box dimensions; None gives a trajectory without box information.
    """
    coords = np.asarray(coords, dtype=np.float32)
    residues = sorted(set(resids))
    u = mda.Universe.empty(
        coords.shape[1],
        n_residues=len(residues),
        atom_resindex=[residues.index(r) for r in resids],
        trajectory=True,
    )
    u.add_TopologyAttr("name", names)
    u.add_TopologyAttr("elements", names)
    u.add_TopologyAttr("resid", residues)
    u.load_new(coords, format=MemoryReader, dt=dt, dimensions=box)
    return u


LATTICE_SPACING = 4.0  # Angstrom, between neighbouring O sites
BOND_LENGTH = 1.0  # Angstrom, O-H
HOH_ANGLE = np.deg2rad(104.5)  # so that H-H stays at about 1.6 Angstrom


def water_box_coordinates(n_per_side, n_frames, seed=0):
    """Positions of n_per_side**3 molecules (O, H, H), wrapped into the box.

    Returns
    -------
    coords : np.ndarray, shape (n_frames, 3 * n_per_side**3, 3)
        Positions in Angstrom, as float32.
    box : np.ndarray, shape (6,)
        Orthorhombic box dimensions (lengths in Angstrom, angles in degrees).
    """
    rng = np.random.default_rng(seed)
    n_molecules = n_per_side**3
    box_length = n_per_side * LATTICE_SPACING

    grid = np.arange(n_per_side) * LATTICE_SPACING
    sites = np.stack(np.meshgrid(grid, grid, grid, indexing="ij"), axis=-1)
    # Sites close to the faces of the box, so that molecules cross them.
    sites = sites.reshape(-1, 3) + 0.3

    # O: Ornstein-Uhlenbeck fluctuations around each site (bounded amplitude).
    offset = np.zeros((n_molecules, 3))
    # Orientation of each molecule: two vectors that wobble over time.
    directions = rng.normal(size=(n_molecules, 2, 3))

    coords = np.empty((n_frames, 3 * n_molecules, 3))
    for frame in range(n_frames):
        offset = 0.9 * offset + 0.15 * rng.normal(size=offset.shape)
        directions = directions + 0.3 * rng.normal(size=directions.shape)
        u1 = _normalize(directions[:, 0])
        v = _normalize(
            directions[:, 1] - np.sum(directions[:, 1] * u1, -1)[:, None] * u1
        )
        u2 = np.cos(HOH_ANGLE) * u1 + np.sin(HOH_ANGLE) * v
        oxygen = sites + offset
        coords[frame, 0::3] = oxygen
        coords[frame, 1::3] = oxygen + BOND_LENGTH * u1
        coords[frame, 2::3] = oxygen + BOND_LENGTH * u2

    coords %= box_length  # wrap, so that molecules cross the boundaries
    box = np.array([box_length] * 3 + [90.0] * 3)
    return coords.astype(np.float32), box


def _normalize(vectors):
    return vectors / np.linalg.norm(vectors, axis=-1, keepdims=True)


def water_box_universe(n_per_side=2, n_frames=32, seed=0, dt=1.0):
    """In-memory universe of water-like molecules; see water_box_coordinates."""
    coords, box = water_box_coordinates(n_per_side, n_frames, seed)
    n_molecules = n_per_side**3
    names = ["O", "H", "H"] * n_molecules
    resids = list(np.repeat(np.arange(1, n_molecules + 1), 3))
    return build_universe(coords, names, resids, dt=dt, box=box)
