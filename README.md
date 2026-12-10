# NMRDfromMD

[![CI](https://github.com/colasri/nmrdfrommd/actions/workflows/python-app.yml/badge.svg)](https://github.com/colasri/nmrdfrommd/actions/workflows/python-app.yml)
[![Powered by MDAnalysis](https://img.shields.io/badge/powered%20by-MDAnalysis-orange.svg?logoWidth=16&logo=data:image/x-icon;base64,AAABAAEAEBAAAAEAIAAoBAAAFgAAACgAAAAQAAAAIAAAAAEAIAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAJD+XwCY/fEAkf3uAJf97wGT/a+HfHaoiIWE7n9/f+6Hh4fvgICAjwAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAACT/yYAlP//AJ///wCg//8JjvOchXly1oaGhv+Ghob/j4+P/39/f3IAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAJH8aQCY/8wAkv2kfY+elJ6al/yVlZX7iIiI8H9/f7h/f38UAAAAAAAAAAAAAAAAAAAAAAAAAAB/f38egYF/noqAebF8gYaagnx3oFpUUtZpaWr/WFhY8zo6OmT///8BAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAgICAn46Ojv+Hh4b/jouJ/4iGhfcAAADnAAAA/wAAAP8AAADIAAAAAwCj/zIAnf2VAJD/PAAAAAAAAAAAAAAAAICAgNGHh4f/gICA/4SEhP+Xl5f/AwMD/wAAAP8AAAD/AAAA/wAAAB8Aov9/ALr//wCS/Z0AAAAAAAAAAAAAAACBgYGOjo6O/4mJif+Pj4//iYmJ/wAAAOAAAAD+AAAA/wAAAP8AAABhAP7+FgCi/38Axf4fAAAAAAAAAAAAAAAAiIiID4GBgYKCgoKogoB+fYSEgZhgYGDZXl5e/m9vb/9ISEjpEBAQxw8AAFQAAAAAAAAANQAAADcAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAjo6Mb5iYmP+cnJz/jY2N95CQkO4pKSn/AAAA7gAAAP0AAAD7AAAAhgAAAAEAAAAAAAAAAACL/gsAkv2uAJX/QQAAAAB9fX3egoKC/4CAgP+NjY3/c3Nz+wAAAP8AAAD/AAAA/wAAAPUAAAAcAAAAAAAAAAAAnP4NAJL9rgCR/0YAAAAAfX19w4ODg/98fHz/i4uL/4qKivwAAAD/AAAA/wAAAP8AAAD1AAAAGwAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAALGxsVyqqqr/mpqa/6mpqf9KSUn/AAAA5QAAAPkAAAD5AAAAhQAAAAEAAAAAAAAAAAAAAAAAAAAAAAAAAAAAADkUFBSuZ2dn/3V1df8uLi7bAAAATgBGfyQAAAA2AAAAMwAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAB0AAADoAAAA/wAAAP8AAAD/AAAAWgC3/2AAnv3eAJ/+dgAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA9AAAA/wAAAP8AAAD/AAAA/wAKDzEAnP3WAKn//wCS/OgAf/8MAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAIQAAANwAAADtAAAA7QAAAMAAABUMAJn9gwCe/e0Aj/2LAP//AQAAAAAAAAAA)](https://www.mdanalysis.org)

NMRDfromMD (Dipolar Nuclear Magnetic Resonance from Molecular Dynamics) is
a Python toolkit for computing dipolar NMR relaxation times, T1 and T2,
directly from molecular dynamics trajectories. Built on top of
[MDAnalysis](https://www.mdanalysis.org/), it works with trajectory files
from any MDAnalysis-compatible simulation engine, including
[LAMMPS](https://www.lammps.org/) and [GROMACS](https://www.gromacs.org/).

Rather than relying on simplified analytical models, NMRDfromMD computes
relaxation times from the actual inter-atomic dipole-dipole correlation
functions sampled during the simulation. This makes it well suited for
systems where bulk relaxation theories break down, such as confined
fluids, interfaces, porous media, and biomolecules.

## Features

- Compute T1 and T2 from any MDAnalysis-readable trajectory.
- Separate intra-molecular and inter-molecular contributions to the
  relaxation rate, or compute the combined signal in one pass.
- Support for both isotropic (bulk) and anisotropic (interfacial or
  confined) systems.
- Adjustable hydrogen-per-atom scaling, for use with coarse-grained
  models.

The current implementation targets spin-1/2 nuclei (1H) and dipolar
relaxation; quadrupolar relaxation is not covered, and simulation boxes
are assumed orthorhombic.

## Installation

NMRDfromMD requires Python 3.12 or later. We recommend
[uv](https://docs.astral.sh/uv/) to install it. In a uv project, add it
with:

```bash
uv add git+https://github.com/colasri/nmrdfrommd.git
```

or install it in the current virtual environment with:

```bash
uv pip install git+https://github.com/colasri/nmrdfrommd.git
```

To work on the code itself, see the developer guide below.

## Usage

```python
import MDAnalysis as mda
from nmrdfrommd import NMRD

u = mda.Universe("topology.data", "trajectory.xtc")
hydrogens = u.select_atoms("type 2")

nmrd = NMRD(u, atom_group=hydrogens, type_analysis="inter_molecular")
results = nmrd.run_analysis()

f = results["f"]  # frequency, in MHz
T1 = results["T1"]  # longitudinal relaxation time, in s
T2 = results["T2"]  # transverse relaxation time, in s
```

`type_analysis` can be `"full"` (the default), `"intra_molecular"` or
`"inter_molecular"`. See the
[tutorial](https://nmrdfrommd.github.io/applications/tutorial.html) for a
complete example.

## Documentation

The documentation, at <https://nmrdfrommd.github.io>, covers the
underlying theory, a tutorial, applications, and common pitfalls of NMR
relaxation calculations.

## Citing

If you use NMRDfromMD in published work, please cite this repository,
<https://github.com/NMRDfromMD/nmrdfrommd>, with the version you used.

## Contributing

See the [developer guide](https://github.com/colasri/nmrdfrommd/blob/main/developers/README.md).

## License

NMRDfromMD is released under the GNU General Public License, version 3
or later. See [LICENSE.txt](https://github.com/NMRDfromMD/nmrdfrommd/blob/main/LICENSE.txt).

## Acknowledgments

This project has received funding from the European Union's Horizon 2020
research and innovation programme under the Marie Skłodowska-Curie grant
agreement No 101065060, and from the French National Research Agency
(ANR) through the MicroSep project (ANR-24-CE06-5671).
