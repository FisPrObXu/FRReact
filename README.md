# FRReact

**Software author** Jingbo Xu · Nanjing University, School of Earth Science and Engineering

**MIT License** (SPDX-License-Identifier: MIT) applies only to FRReact code cleared for release under those terms. [LICENSE](LICENSE) uses the official [OSI text](https://opensource.org/license/mit). Copyright 2026 Jingbo Xu. Dependencies, external data and third-party notices retain their own terms. See [AUTHORS.md](AUTHORS.md) and [CITATION.cff](CITATION.cff).

FRReact assembles image-derived material inventories, two water domains and reactive transport with hydraulic feedback. The desktop uses Qt. Local examples use synthetic data only.

Companion manuscript — **FRReact: A multiscale framework for coupled fluid-rock reactive transport**

## Install and check

Use Linux x86-64 or WSL2 with Python 3.12. Use WSLg for the interactive desktop. Work on a Linux filesystem and keep the delivered archive intact. Copy the verified source into a separate working directory. See [installation and exercises](TUTORIAL_CN.md) for dependency sources, expected output and troubleshooting.

```bash
python3.12 -m venv var/runtime/analysis/venv
py=var/runtime/analysis/venv/bin/python
"$py" -I -m pip install -r requirements-desktop.txt -r requirements-native.txt
"$py" -I -m pip check
bin/frreact verify
bin/frreact test
QT_QPA_PLATFORM=offscreen "$py" -I -B tools/check_qt_workflow.py
bin/frreact desktop
```

For a full installation exercise including the native example, start with a fresh working copy and use `tools/check_install.sh /path/to/deps` instead. The builder verifies two upstream archives and reconstructs six serialization precision changes locally. Run `examples/quickstart/check_native_pair.py` with the resulting local runtime and example database. It verifies two daily updates, cold restart and refusal of corrupted or duplicate resumes.

## Scope

The synthetic serial example uses SciPy and PhreeqcRM. Distributed PETSc, SuperLU_DIST and MPI require separate provisioning. A real CT run also needs a qualified local runtime, registered solution inputs, database access and an independent qualification record. No real CT, benchmark initial state, solver binary, thermodynamic database or native patch file is supplied. The optional controlled-input reader cannot start a research history. Synthetic checks do not qualify a production dataset.

See [terms](LICENSES.md), [citation](CITATION.md) and [release notes](RELEASE_NOTES.md). Local verification conveys no public release permission.

## Reproduce a result

The small checks use one CPU process. For a single-threaded run set OMP_NUM_THREADS and OPENBLAS_NUM_THREADS to 1. A display server is needed only for interactive windows. Compilation needs Python development headers, a C++ compiler, CMake, SWIG, Make and zlib. See the [native example](examples/quickstart/NATIVE_PAIR.md) for exact downloads and commands. No production cluster or research account is needed.

1. Run `bin/frreact verify` to check hydraulic conductance, allocation and exchange on synthetic cells.
2. Build the local example runtime. In separate Python processes run the native pair with `start`, `resume` and `verify`. Expect 86,400 s and 172,800 s, followed by a read at the same final clock. The interfacial pH is approximately 9.9183 and 9.9194. The restart checker also rejects a truncated state and duplicate resume.
3. Use a fresh copy for the desktop exercise. With the virtual environment above run `"$py" -I -B tools/check_qt_workflow.py --prepare`. Change stage A from 25 to 26 °C, inspect the generated input and save it. Run the same command with `--interactive`, select QASand and run QA Sandbox once from Compute Manager. Inspect the two stages. After closing the window, use `--inspect` for pressure in Pa and integrated pore volume in cubic metres. Reopen using `--interactive` to verify persistence. No real calculation is submitted.

The [user guide](docs/FRREACT_USER_MANUAL_CN.md) covers the desktop. The teaching sandbox generates demonstration fields independently of the native chemistry example. The separate research configuration uses 30 MPI ranks in five component groups with a 60 GiB memory budget. Those are host settings, not minimum requirements for the tutorials.

### Local chemistry task

The build extracts phreeqc.dat from the separately acquired PhreeqcRM archive. The teaching window registers the verified file in its own catalog. In Compute Manager choose **新建教学计算 · 串行 / MPI 双进程** to create a two-cell task. Select serial or two MPI processes and run the restart check. Missing optional dependencies allow a draft only. The graphical sandbox runs on one process. See [section 6](TUTORIAL_CN.md) for the separate MPI environment and output paths.
