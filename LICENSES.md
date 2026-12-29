# FRReact software and data terms

FRReact 1.0 uses the [MIT License](https://opensource.org/license/mit) for original code cleared for that grant. SPDX-License-Identifier: MIT. See LICENSE for the standard terms. Copyright 2026 Jingbo Xu. Preserve the copyright and permission notice when copying covered software. This scope excludes third-party software, data, research material and separate upstream modifications.

The numerical methods package contains FRReact source, synthetic example results and documentation. It includes no raw sample data, thermodynamic database or third-party binaries. NumPy and SciPy are required for the synthetic checks. The desktop package adds application resources and the synthetic project example. Observational figures, project backups and the manuscript review archive remain under controlled access.

The coupled implementation depends on externally supplied software. Consult the licences shipped with the exact installed versions before any distribution.

| Component | Use |
|---|---|
| Python, NumPy, SciPy | Interpreter, numerical arrays, sparse solvers and optimisation |
| PETSc, petsc4py, SuperLU_DIST, MPI, mpi4py | Grouped transport solves, pressure correction and communication |
| PhreeqcRM and PHREEQC | Native geochemical reaction and aqueous preparation |
| Thermoddem V1.10 | Thermodynamic input obtained separately. Preserve the database terms and attribution to Blanc et al. (2012). |
| PySide6, Qt, VTK, Matplotlib | Optional desktop interface, visualisation and plots |
| OpenLB | Optional lattice Boltzmann workflows outside the paired windows |
| IODP Expedition 376 and other geological records | Verify original source conditions, specimen permissions and permitted use of each image, worksheet and derived product. |

No rights to the third-party components are granted by this file.

## Local native build

The reference is the [PyPI phreeqcrm 0.0.20 sdist](https://pypi.org/project/phreeqcrm/0.0.20/#files). See [archive digests](examples/quickstart/NATIVE_PAIR.md). The distribution identifies original USGS material as public domain in the US, and contributor and CVODE terms include BSD 3-Clause obligations. Consult LICENSE, doc/NOTICE.TXT and the individual components in the exact source before redistribution. Retain applicable copyrights, conditions, disclaimers and no-endorsement restrictions, pass on the notice and access to the original, and prominently identify changes, their authors and dates. Check yaml-cpp and any database separately. This review does not authorize redistribution.

The local build adds the limits header and changes DBL_DIG minus one to std::numeric_limits<double>::max_digits10 in dump_raw in Solution, NameDouble, PPassemblage, PPassemblageComp, cxxKinetics and KineticsComp under src/IPhreeqcPhast/IPhreeqc/phreeqcpp. This changes round-trip precision of serialized doubles. Equations and database contents are unchanged. The generated diff must match SHA-256 0f602cc4eea6e89fa5505997ef73bc4683d11a3ad23b937560ec8fcc5550b326 before any write. No original patch, upstream sources, binary or database is supplied.

## PyGCC diagnostics

Setup retrieves [PyGCC 1.5.4](https://pypi.org/project/pygcc/1.5.4/) from PyPI on the installation computer. The wheel identifies its software licence as GPL-3.0-or-later. The diagnostic builder uses its SPEQ23 input and water and species equations. Preserve upstream data credits and the installed notices. Cite Awolayo and Tutolo (2022), [Chemical Geology](https://doi.org/10.1016/j.chemgeo.2022.120984). Original inputs and the four registered research databases are excluded from the downloadable source and setup files.

## External dependency inventory

The release contains project sources and synthetic exercises. Install external packages separately. Keep the exact upstream distribution's licence files, contributor credits and notices with its installation. No executable dependency, static library, third-party source tree, original patch or database is an approved release attachment.

| External component and version | Reference and terms to check |
|---|---|
| CPython 3.12 | [PSF and included notices](https://docs.python.org/3/license.html) |
| NumPy 2.5.4, SciPy 1.18.1, pandas 2.3.3 | BSD-3-Clause project terms and the separate licences of libraries in each wheel |
| Matplotlib 3.11.2, Pillow 13.0.0 | Matplotlib PSF-based licence and Pillow HPND terms. Check bundled fonts and codecs separately |
| PyVista 0.49.2, VTK 9.7.2, psutil 7.2.2, PyYAML 6.0.5 | PyVista and PyYAML use their own MIT notices. Check VTK and psutil BSD notices and bundled components |
| PySide6 Essentials and Shiboken6 6.10.3 | [Qt for Python](https://doc.qt.io/qtforpython-6/commercial/index.html). Check the installed edition and modules, including LGPLv3/GPLv3 or applicable commercial terms |
| PETSc 3.26.1, SuperLU_DIST 9.2.1, Open MPI 4.1.6 | [PETSc BSD-2-Clause](https://petsc.org/release/install/license/), [SuperLU_DIST release licence](https://github.com/xiaoyeli/superlu_dist/tree/v9.2.1), [Open MPI distribution notices](https://www.open-mpi.org/community/license.php). Retain the full upstream notices and disclaimers, including those of linked components and Python bindings |
| PhreeqcRM 0.0.20, yaml-cpp 0.8.0 | See local build above and [yaml-cpp licence](https://github.com/jbeder/yaml-cpp/blob/0.8.0/LICENSE). Retain the MIT notice of yaml-cpp separately. The example reads phreeqc.dat from the user-supplied archive |
| CMake, SWIG 4, compiler and zlib | External build tools. Review SWIG generated code and runtime exceptions, compiler runtimes and zlib notices before distributing generated files |

The Python versions above refer to the tested environment. See requirements-desktop.txt and requirements-native.txt in the GitHub source tree. The Python package index supplies wheels and the two native input links appear in the native example guide. A locally installed dependency does not become part of the FRReact licence by being named here.

## Han–Latin readings

The optional pinyin input table uses ICU Han–Latin readings and FRReact-specific phrases. The local ICU distribution provides this notice.

Copyright © 1991-2022 Unicode, Inc.
License: MIT
 Permission is hereby granted, free of charge, to any person
 obtaining a copy of this software and associated
 documentation files (the "Software"), to deal in the
 Software without restriction, including without limitation
 the rights to use, copy, modify, merge, publish, distribute,
 sublicense, and/or sell copies of the Software, and to
 permit persons to whom the Software is furnished to do so,
 subject to the following conditions:

 The above copyright notice and this permission notice shall
 be included in all copies or substantial portions of the
 Software.

 THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY
 KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE
 WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR
 PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS
 OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR
 OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR
 OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE
 SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
