# Reopen a native two-water calculation

This small Linux example uses FRReact's implicit transport, PhreeqcRM reaction module and rolling checkpoint store. It requires no CT, study registration or scheduler. Use Python 3.12, NumPy, SciPy and PyYAML, a C++ compiler, CMake 3.24 or later, Make, SWIG 4, the Python development headers and zlib development files.

## Prepare the runtime

Start at the extracted source root. Activate the Python environment described in the main README. Install the example dependencies with `python -m pip install -r requirements-native.txt`. Obtain these source archives separately under their respective terms. Put both in a local folder named `sources`. The builder checks both digests before compilation.

| File | SHA-256 |
|---|---|
| [phreeqcrm-0.0.20.tar.gz](https://pypi.org/project/phreeqcrm/0.0.20/#files) | `4d165c23c8e1c7223d7d74b82fd1a812431da4ab28ffbd6d4481cd868f9c8623` |
| [0.8.0.tar.gz](https://github.com/jbeder/yaml-cpp/archive/refs/tags/0.8.0.tar.gz) | `fbe74bbdcee21d656715688706da3c8becfd946d92cd44705cc6098bb23b3a16` |

Run the following commands in Bash. Use a fresh runtime directory. If Python.h is outside the normal include tree, pass its directory with `--python-include` and configure the compiler's include search path for the matching system headers.

```bash
python -I -B tools/build_native_example.py sources var/pair-runtime
args=(--database var/pair-runtime/phreeqc.dat --runtime var/pair-runtime)
python -I -B examples/quickstart/check_native_pair.py "${args[@]}"
```

CMake uses the supplied yaml-cpp tree with downloads disabled. The build reconstructs and verifies six local round-trip precision changes from the supplied source and writes a manifest for the extension and wrappers. The example checks the original SHA-256 of the upstream `database/phreeqc.dat` file. Its non-ASCII bytes occur only in comments. A temporary Windows-1252 to UTF-8 conversion preserves the chemistry text. The upstream and loaded file digests are reported separately. No database is included in this source distribution.

## Save, exit and continue

For a retained example, run each action in a separate process. Choose a new output directory for `start`. After restarting the shell, activate the same environment and define the Bash array above again.

```bash
python -I -B examples/quickstart/native_pair.py start  "${args[@]}" --output var/pair-run
python -I -B examples/quickstart/native_pair.py resume "${args[@]}" --output var/pair-run
python -I -B examples/quickstart/native_pair.py verify "${args[@]}" --output var/pair-run
```

The first command saves the static initial equilibrium and advances one day. The second restores the first day's native dump and advances a second day. The third opens the terminal state, compares all aqueous coordinates, pH and the finite mineral stock with the recorded cells, and leaves the clock unchanged. The two references in `var/pair-run/HEAD.json` identify the current and preceding states. Each state includes a hashed manifest, cell rows, a native dump and its identity record. The checker additionally compares with an uninterrupted run, truncates a disposable copy of the latest dump and requests a duplicate resume. Both invalid restarts must be refused.

## Physical and numerical scope

One mobile volume (0.8 mL) exchanges water constituents with an interfacial volume (0.2 mL) at a conductance of 2 × 10⁻¹² m³/s. There is no external flow. Only the film can react with calcite. Its assigned stock before equilibrium is 2 × 10⁻⁷ mol. The two inputs at 25 °C and 101,325 Pa contain 2 and 0.2 mmol/L nominal NaCl, respectively, with 1 µmol/L each of Ca and C, initial pH 7 and pe 4. Chloride balances charge. Each day comprises eight implicit transport substeps and one local equilibrium update. The saved cell indices identify the two water domains in this fixture. Geometry is fixed.

| Clock | Film calcite (mol) | Film pH |
|---|---:|---:|
| 86,400 s | 1.604351818 × 10⁻⁷ | 9.9183 |
| 172,800 s | 1.482583617 × 10⁻⁷ | 9.9194 |

Output includes the coordinate order and the initial and final Ca, C, Na, Cl (mol) and charge (equivalents). The two days test restart consistency for a synthetic system. There is no geological age interpretation, CT feedback, performance comparison or research acceptance claim.

## Optional PETSc check

The default example uses serial SciPy transport. For the optional two-rank path install matching mpi4py, petsc4py, PETSc with SuperLU_DIST and the dependencies above in one Python environment. In an available compute slot run `python -I -B examples/quickstart/check_native_pair.py "${args[@]}" --petsc`. The checker launches MPI itself. For a single saved action use `mpiexec -n 2 python -I -B examples/quickstart/native_pair.py start "${args[@]}" --output var/pair-mpi --petsc` and repeat with `resume` and `verify`. Transport uses the distributed two-row operator. Native chemistry runs on rank zero. Keep serial and MPI output directories separate. The local handoff records which checks ran. The production CT solver has a separate acceptance record.
