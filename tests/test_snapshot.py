"""Compare every result of NMRD with reference values saved from the code.

The reference files in tests/snapshots/ hold all the arrays returned by
run_analysis() (correlation function, spectral density, R1, R2, T1, T2,
error estimates and log-binned values) for a few configurations. They
were computed with the implementation at the time they were written.

Purpose: an optimisation must not change any result, at any stage of the
calculation. The reference implementation test checks the correlation
function against an independent definition; this test also covers
everything computed after it.

When a change is meant to modify the results (for example a physics
fix), regenerate the files on purpose, and review the change:

    uv run pytest tests/test_snapshot.py --update-snapshots
"""

from pathlib import Path
from typing import Any

import numpy as np
import pytest
from synthetic import water_box_universe

from nmrdfrommd import NMRD

SNAPSHOT_DIR = Path(__file__).parent / "snapshots"

# Tolerance for float32 computations: relative to each value, and to the
# largest value of the array (for values close to zero).
RTOL = 1e-5

CASES: dict[str, dict[str, Any]] = {
    "full_isotropic": {},
    "full_anisotropic": {"isotropic": False},
    "intra_isotropic": {"type_analysis": "intra_molecular"},
    "inter_anisotropic": {"type_analysis": "inter_molecular", "isotropic": False},
    "no_pbc": {"pbc": False},
    # number_i picks 5 targets at random (seeded) among the H atoms; the
    # neighbours are all atoms, including O.
    "options": {
        "number_i": 5,
        "seed": 42,
        "all_neighbors": True,
        "hydrogen_per_atom": 2.0,
        "frame_interval": 0.5,
    },
}


def run_case(case, twomol_files):
    if case == "two_molecules_file":
        import MDAnalysis as mda

        u = mda.Universe(*map(str, twomol_files))
        return NMRD(u, u.select_atoms("type 2")).run_analysis()

    options = dict(CASES[case])
    u = water_box_universe(n_per_side=2, n_frames=32, seed=7, dt=0.25)
    if options.pop("all_neighbors", False):
        options["neighbor_group"] = u.atoms
    return NMRD(u, u.select_atoms("name H"), **options).run_analysis()


def flatten(results):
    """All arrays of the results, with the log-binned ones as log_<name>."""
    arrays = {}
    for key, value in results.items():
        if key == "log":
            for log_key, log_value in value.items():
                arrays[f"log_{log_key}"] = np.asarray(log_value)
        else:
            arrays[key] = np.asarray(value)
    return arrays


def comparable(key, arrays):
    """The array to compare for `key`, made robust for relaxation times.

    T = 1/R is very sensitive where R is close to zero, so T1 and T2 are
    compared as 1/T, and their errors as T_err / T^2 (which equals R_err).
    """
    value = arrays[key].astype(np.float64)
    if key in ("T1", "T2"):
        with np.errstate(divide="ignore"):
            return 1 / value
    if key in ("T1_err", "T2_err"):
        T = arrays[key.removesuffix("_err")].astype(np.float64)
        usable = np.isfinite(T) & (T != 0)
        return np.where(usable, value / np.where(usable, T, 1) ** 2, 0.0)
    return value


def scale(key, arrays):
    """Largest finite value of the array `key`, the reference for its tolerance.

    Log-binned arrays leave out f = 0, where R1 and R2 can be the only values
    well above rounding noise (for example when G is nearly constant). They
    are therefore scaled on the full array: log_R1 on R1, log_R2 on R2.
    """
    source = key.removeprefix("log_")
    if source == key or source == "f" or source not in arrays:
        source = key
    values = comparable(source, arrays)
    finite = np.abs(values[np.isfinite(values)])
    return finite.max() if finite.size else 0.0


@pytest.mark.parametrize("case", [*CASES, "two_molecules_file"])
def test_results_match_snapshot(case, twomol_files, update_snapshots):
    arrays = flatten(run_case(case, twomol_files))
    path = SNAPSHOT_DIR / f"{case}.npz"

    if update_snapshots:
        SNAPSHOT_DIR.mkdir(exist_ok=True)
        np.savez(path, **arrays)
        pytest.skip(f"snapshot written to {path}")

    expected = dict(np.load(path))
    missing = set(expected) - set(arrays)
    assert not missing, f"results no longer contain {sorted(missing)}"

    for key in expected:
        actual_value = comparable(key, arrays)
        expected_value = comparable(key, expected)
        assert actual_value.shape == expected_value.shape, key
        np.testing.assert_allclose(
            actual_value,
            expected_value,
            rtol=RTOL,
            atol=RTOL * scale(key, expected),
            err_msg=f"{case}: {key}",
        )
