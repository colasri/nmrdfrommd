"""Benchmark of NMRD: run time and peak memory on synthetic water-like systems.

Each case varies one parameter around a base case, to show how the cost
scales with the number of target atoms, the number of neighbours, the
number of frames, and the analysis options. The trajectories are written
once to XTC files (in benchmarks/.cache/) and read back from disk, as in a
real analysis; the "in memory" case shows the cost without file reading.

Usage, from the repository root:

    uv run python benchmarks/bench.py                         # about a minute
    uv run python benchmarks/bench.py --output before.json    # save the results
    uv run python benchmarks/bench.py --compare before.json   # show the speed-up
    uv run python benchmarks/bench.py --quick                 # tiny smoke test
"""

import argparse
import json
import logging
import platform
import statistics
import sys
import time
import tracemalloc
import warnings
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path

import MDAnalysis as mda
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tests"))
from synthetic import water_box_universe

import nmrdfrommd
from nmrdfrommd import NMRD

CACHE_DIR = Path(__file__).resolve().parent / ".cache"
TIMESTEP_PS = 0.002


@dataclass
class Case:
    name: str
    n_per_side: int  # the system has n_per_side**3 molecules (O, H, H)
    n_frames: int
    number_i: int  # number of target H atoms
    options: dict = field(default_factory=dict)
    in_memory: bool = False


def cases(quick):
    if quick:
        return [
            Case("quick", n_per_side=2, n_frames=50, number_i=2),
            Case("quick, in memory", 2, 50, 2, in_memory=True),
        ]
    base = Case("base", n_per_side=5, n_frames=1000, number_i=8)
    return [
        base,
        replace(base, name="2x targets", number_i=16),
        replace(base, name="2x frames", n_frames=2000),
        # 6**3 / 5**3: 1.7 times more molecules, so neighbours per target.
        replace(base, name="1.7x neighbours", n_per_side=6),
        replace(base, name="anisotropic", options={"isotropic": False}),
        replace(
            base, name="intra-molecular", options={"type_analysis": "intra_molecular"}
        ),
        replace(base, name="in memory", in_memory=True),
    ]


def trajectory_files(n_per_side, n_frames):
    """Topology and XTC files of the synthetic system, written once."""
    stem = CACHE_DIR / f"water_{n_per_side}_{n_frames}"
    topology, trajectory = stem.with_suffix(".pdb"), stem.with_suffix(".xtc")
    if not trajectory.exists():
        CACHE_DIR.mkdir(exist_ok=True)
        u = water_box_universe(n_per_side, n_frames, seed=0, dt=TIMESTEP_PS)
        with warnings.catch_warnings():  # attributes a PDB file has, we don't
            warnings.simplefilter("ignore", UserWarning)
            u.atoms.write(topology)
        with mda.Writer(str(trajectory), u.atoms.n_atoms) as writer:
            for _ in u.trajectory:
                writer.write(u.atoms)
    return topology, trajectory


def load(case):
    if case.in_memory:
        return water_box_universe(
            case.n_per_side, case.n_frames, seed=0, dt=TIMESTEP_PS
        )
    return mda.Universe(*map(str, trajectory_files(case.n_per_side, case.n_frames)))


def run(case):
    u = load(case)
    nmrd = NMRD(
        u, u.select_atoms("name H"), number_i=case.number_i, seed=0, **case.options
    )
    return nmrd.run_analysis()


def measure(case, repeat, memory):
    load(case)  # write the trajectory files outside of the timing
    times = []
    for _ in range(repeat):
        start = time.perf_counter()
        run(case)
        times.append(time.perf_counter() - start)

    peak_mb = None
    if memory:  # separately: tracing allocations slows the run down
        tracemalloc.start()
        run(case)
        peak_mb = tracemalloc.get_traced_memory()[1] / 1e6
        tracemalloc.stop()

    return {
        "time_s": statistics.median(times),
        "times_s": times,
        "peak_memory_mb": peak_mb,
    }


def describe(case):
    n_atoms = 3 * case.n_per_side**3
    return f"{n_atoms} atoms, {case.n_frames} frames, {case.number_i} targets"


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--quick", action="store_true", help="tiny smoke test")
    parser.add_argument("--repeat", type=int, default=3, help="timed runs per case")
    parser.add_argument("--no-memory", action="store_true", help="skip memory runs")
    parser.add_argument("--output", type=Path, help="save the results as JSON")
    parser.add_argument("--compare", type=Path, help="JSON results to compare with")
    args = parser.parse_args()

    logging.getLogger("nmrdfrommd").setLevel(logging.WARNING)
    reference = {}
    if args.compare:
        reference = {
            r["name"]: r for r in json.loads(args.compare.read_text())["cases"]
        }

    header = f"{'case':<18}{'system':<42}{'time (s)':>10}{'memory (MB)':>13}"
    if reference:
        header += f"{'speed-up':>10}"
    print(header)
    print("-" * len(header))

    results = []
    total_start = time.perf_counter()
    for case in cases(args.quick):
        result = {"name": case.name, **asdict(case)}
        result.update(
            measure(case, 1 if args.quick else args.repeat, not args.no_memory)
        )
        results.append(result)

        memory = result["peak_memory_mb"]
        line = f"{case.name:<18}{describe(case):<42}{result['time_s']:>10.2f}"
        line += f"{memory:>13.0f}" if memory is not None else f"{'-':>13}"
        if case.name in reference:
            line += f"{reference[case.name]['time_s'] / result['time_s']:>9.2f}x"
        print(line, flush=True)

    print(f"\nTotal: {time.perf_counter() - total_start:.0f} s")
    if args.output:
        environment = {
            "nmrdfrommd": str(Path(nmrdfrommd.__file__).parent),
            "python": platform.python_version(),
            "numpy": np.__version__,
            "MDAnalysis": mda.__version__,
            "machine": platform.machine(),
            "processor": platform.processor(),
        }
        args.output.write_text(
            json.dumps({"environment": environment, "cases": results}, indent=2)
        )
        print(f"Results saved to {args.output}")


if __name__ == "__main__":
    main()
