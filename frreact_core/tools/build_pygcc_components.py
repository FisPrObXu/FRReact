"""Rebuild the HT component diagnostics with PyGCC 1.5.4 and PhreeqcRM.

Run via bin/frreact python -B with the pinned PyGCC wheel on PYTHONPATH.
Outputs go to a separate directory. Original thermodynamic data are read only.
"""
import argparse
from collections import Counter
from contextlib import chdir
from hashlib import sha256
from importlib.metadata import version
import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory

import numpy as np

from geochemistry import continuous_ht as ht

TEMPS = ht.TEMPS[1:]
PRESSURES = ht.PRESSURES
R = 1.9872041 * 4.184
DENOM = R * np.log(10.) * (np.array(TEMPS) + 273.15)
SHAPE = (len(PRESSURES), len(TEMPS))
PYGCC_FILES = {
    "species_eos.py": "36e41f5a6c44f65afbe29e4eb7a5f8b5455807912670fda6839855a767d91178",
    "water_eos.py": "40c08ab0e8c9048ff88344fb7a836a6802a47d886641f69507fd9705fd620ccb",
    "default_db/speq23.dat": "23556bd9d391708d4b38e84ca89dab2166cbbc2cff7f3f1bba03e745cc979ef7",
}


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def require(ok, message):
    if not ok:
        raise ValueError(message)


def parse_equation(text):
    """Yield signed terms in input order, including both sides of identities."""
    lhs, rhs = text.split("=")
    for sign, side in ((-1, lhs), (1, rhs)):
        tokens = re.split(r"\s+([+-])\s+", " " + side)
        direction = sign
        for chunk in tokens:
            if chunk in ("+", "-"):
                direction = sign if chunk == "+" else -sign
            elif chunk.strip():
                m = re.fullmatch(r"([0-9.]+)?\s*([a-zA-Z(\[].*)", chunk.strip())
                require(m and " " not in m[2], "Unparsed reaction term " + chunk)
                yield m[2], direction * float(m[1] or 1)


def parent_records(path):
    lines = path.read_text(encoding="utf-8-sig" if path.name.startswith("PHREEQC_T") else "latin1").splitlines()
    end = next(i for i, line in enumerate(lines) if line.strip() in (
        "GAS_BINARY_PARAMETERS", "PITZER", "EXCHANGE_MASTER_SPECIES", "References", "END"))
    phases = lines.index("PHASES")
    rows, previous = [], None
    for i in range(lines.index("SOLUTION_SPECIES") + 1, end):
        line = lines[i].partition("#")[0].strip()
        if not line:
            continue
        if "=" in line:
            terms = list(parse_equation(line))
            formula = terms[0][0]
            if i < phases:
                key = re.sub(r"([+-])1$", r"\1", line.split("=")[1].split()[0])
                kind = "basis" if terms == [(key, -1), (key, 1)] else "aqueous"
                formula = key
            else:
                key = previous
                kind = "gas" if key.lower().endswith("(g)") else "condensed"
            rows.append(dict(phase=key, formula=formula, equation=line, kind=kind, line=i+1,
                             law="no temperature law"))
        elif rows:
            for part in line.split(";"):
                args = part.strip().lower().lstrip("-").split()
                if not args:
                    continue
                if args[0].startswith("ana") and any(float(x) for x in args[2:]):
                    rows[-1]["law"] = "analytical"
                elif args[0].startswith("delta") and float(args[1]) and rows[-1]["law"] != "analytical":
                    rows[-1]["law"] = "van't Hoff"
        previous = line.split()[0]
    require(len({(r["kind"], r["phase"]) for r in rows}) == len(rows), "Duplicate parent entry")
    return rows


def native_grid(path, records, pressures, aliases=None, temperatures=TEMPS):
    """Read the parent reaction constants directly, in a disposable NaCl carrier."""
    import phreeqcrm
    node = phreeqcrm.PhreeqcRM(1, 1)
    node.SetErrorHandlerMode(0)
    node.SetScreenOn(False)

    def check(code):
        if code not in (0, None):
            raise ValueError(node.GetErrorString()[:1500] or str(code))

    check(node.LoadDatabase(str(path)))
    check(node.SetPorosity([1.]))
    check(node.SetSaturationUser([1.]))
    check(node.SetRepresentativeVolume([1.]))
    check(node.SetTimeStep(0.))
    check(node.SetSelectedOutputOn(True))
    base = "SOLUTION 0\n temp 25\n units mol/kgw\n pH 5 charge\n pe -4\n Na 0.01\n Cl 0.01\n -water 1\nEND\n"
    check(node.RunString(False, True, False, base))
    require(node.FindComponents() > 0, "Cannot initialize carrier")
    funcs = ["TC", "PRESSURE", "CHARGE_BALANCE", 'TOT("Na")', 'TOT("Cl")']
    for row in records:
        command = "LK_SPECIES" if row["kind"] in ("basis", "aqueous") else "LK_PHASE"
        name = (aliases or {}).get(row["phase"], row["phase"])
        funcs.append(f'{command}("{name}")')
    labels = ["v" + str(i) for i in range(len(funcs))]
    program = ("SELECTED_OUTPUT 1\n -reset false\n -high_precision true\nUSER_PUNCH 1\n -headings "
               + " ".join(labels) + "\n -start\n")
    for i in range(0, len(funcs), 6):
        program += str(i + 10) + " PUNCH " + ", ".join(funcs[i:i+6]) + "\n"
    check(node.RunString(True, False, False, program + " -end\nEND\n"))
    values = []
    for pressure in pressures:
        for temp in temperatures:
            atm = pressure * 1.e6 / 101325
            case = base.replace("temp 25", f"temp {temp}\n pressure {atm:.17g}")
            check(node.RunString(True, False, False, case))
            check(node.RunCells())
            a = np.asarray(node.GetSelectedOutput())
            require(np.isfinite(a).all() and list(node.GetSelectedOutputHeadings()) == labels,
                    "Failed PHREEQC readback")
            np.testing.assert_allclose(a[:5], [temp, atm, 0., .01, .01], rtol=1.e-8, atol=1.e-11)
            require(not (a[5:] == -999.99).any(),
                    "Unavailable " + str([records[i]["phase"] for i in np.where(a[5:] == -999.99)[0]]))
            values.append(a[5:].copy())
    return np.stack(values, axis=0).T.reshape(len(records), len(pressures), len(temperatures))


def active_grid(source, species):
    """Read back every active reaction in its registered temperature band."""
    _, meta, _ = ht.verified(source)
    example = ht.HOME / (source + ".dat")
    require(digest(example) == meta["example_sha256"], "Changed example " + source)
    rows = parent_records(example)
    count = sum(row["kind"] != "basis" for row in rows)
    require(count == meta["reactions"], "Unregistered active reaction " + source)
    for row in rows:
        identity = row["kind"] == "basis"
        require(identity or row["law"] == "analytical", "Missing active temperature relation")
        row["method"] = "basis identity" if identity else "PyGCC / PhreeqcRM readback"
        row["flags"] = ["active subset, numerical verification only"]
        name = row["phase"] if row["kind"] == "condensed" else aqueous_name(row["phase"], species)
        if name in species and species[name]["reason"]:
            row["flags"].append(species[name]["reason"])
        if name in species and "Tmax cutoff" in species[name].get("flags", []):
            row["flags"].append("check independent SPEQ23 Tmax")
    grid = np.empty((len(rows), *SHAPE))
    with TemporaryDirectory() as tmp, chdir(tmp):
        for i, p in enumerate(PRESSURES):
            for start in ht.STARTS:
                temps = [t for t in TEMPS if ht.interval(t)[0] == start]
                file = Path("active.dat")
                file.write_bytes(ht.slice_bytes(source, start, p))
                data = native_grid(file, rows, [p], temperatures=temps)
                grid[:, i, [TEMPS.index(t) for t in temps]] = data[:, 0, :]
    require(np.isfinite(grid).all(), "Incomplete active grid")
    for row, values in zip(rows, grid, strict=True):
        if row["kind"] == "basis":
            require(np.max(abs(values)) < 1.e-10, "Non-zero identity " + row["phase"])
    return rows, grid


def parent_grid(source, path, rows, scratch):
    if source not in ("llnl_HT", "Thermoddem_HT"):
        return native_grid(path, rows, PRESSURES)
    original = path.read_bytes().removeprefix(b"\xef\xbb\xbf")
    # PHREEQC phase identifiers are case insensitive. LLNL contains both
    # hydrogen fluoride and hafnium gas. Relabel only the latter in scratch.
    aliases = {}
    if source == "llnl_HT":
        original, count = re.subn(rb"(?m)^Hf\(g\)(?=\s*$)", b"Hafnium(g)", original)
        require(count == 1, "Unexpected LLNL hafnium phase")
        aliases["Hf(g)"] = "Hafnium(g)"
    start, stop = b"LLNL_AQUEOUS_MODEL_PARAMETERS", b"-co2_coefs"
    grids = []
    for p in PRESSURES:
        carrier = ht.slice_bytes(source, 340, p)
        test = scratch / (source + ".dat")
        test.write_bytes(original[:original.index(start)] + carrier[carrier.index(start):carrier.index(stop)]
                         + original[original.index(stop):])
        grids.append(native_grid(test, rows, [p], aliases))
    return np.concatenate(grids, axis=1)


def collect(directory):
    from geochemistry import mineral_ht as mh
    for source, parent in ht.PARENTS.items():
        meta = mh.catalogue()["sources"][source]
        path, = (ht.HOME.parent / parent / meta["sha256"]).glob("*.dat")
        require(digest(path) == meta["sha256"], "Changed " + source)
        rows = parent_records(path)
        print(source, Counter(x["kind"] for x in rows), flush=True)
        with TemporaryDirectory(dir=directory) as td, chdir(td):
            grid = parent_grid(source, path, rows, Path(td))
        for row, values in zip(rows, grid, strict=True):
            if row["law"] != "no temperature law":
                require(np.max(np.ptp(values, axis=1)) > 1.e-10, "Constant law " + row["phase"])
        # Check every condensed entry against the earlier independent native audit.
        cols = [i for i, r in enumerate(rows) if r["kind"] == "condensed"]
        with np.load(mh.HOME / "phases" / (parent + ".npz"), allow_pickle=False) as prior:
            require(list(prior["phases"]) == [rows[i]["phase"] for i in cols], "Phase order mismatch")
            np.testing.assert_allclose(grid[cols], prior["logk"].transpose(2, 0, 1), rtol=1e-10, atol=1e-8)
        np.savez_compressed(directory / (source + ".native.npz"), rows=json.dumps(rows), grid=grid)


def composition(s):
    """Atom counts in the SPEQ second header, separate from the descriptive name."""
    elements = Counter()
    for element, amount in re.findall(r"([A-Z][a-z]?)\(([0-9.]+)\)", s):
        elements[element] += float(amount)
    return dict(elements)


def speq_solids(lines, tc, pressure, rows, energies):
    """Apply the existing FRReact SPEQ mineral screen directly to the PyGCC wheel."""
    import pygcc
    boundaries = [i for i,s in enumerate(lines) if s.strip().startswith("minerals that ")] + [1587]
    require(len(boundaries) == 5, "Unexpected mineral blocks")
    reasons = {"Quicksilver": "liquid on grid", "Sulfur(s)": "liquid on grid",
               "Alunite": "unresolved reference volume", "Ferrosilite": "transition pressure work",
               "Albite": "missing transition enthalpy", "PD-Oxyannite": "charged solid"}
    missing = {999999., 555555., 555555.5}
    for transitions, (a, b) in enumerate(zip(boundaries, boundaries[1:])):
        for i in range(a+2, b-1, 6+transitions):
            name, *labels = lines[i].split()
            formula = name if name in {"PdS", "PtS", "RuO2"} else labels[-1].removesuffix("(s)")
            vector = lines[i+1].split()[-1].split("+(0)")[0].removesuffix("(s)")
            atoms = composition(vector) or {vector: 1.}
            independent = pygcc.Element_counts(formula + ("1" if formula.endswith(")") else ""))
            numbers = list(map(float, " ".join(lines[i+3:i+6+transitions]).split()))
            require(len(numbers)==8+7*transitions and name not in rows, "Unexpected solid " + name)
            reason = reasons.get(name, "")
            valid = tc + 273.15 <= numbers[-1]
            flags = []
            if atoms != independent:
                reason = "formula vector conflict"
            elif numbers[0] in missing:
                reason = "missing reference G"
            elif numbers[3] <= 0 or numbers[3] in missing:
                reason = "missing reference volume"
            elif not valid.any():
                reason = "temperature range below grid"
            if numbers[1] in missing:
                flags.append("unused reference H unavailable")
            if not valid.all():
                flags.append("Tmax cutoff")
            for j in range(7, len(numbers)-1, 7):
                if numbers[j] < max(tc)+273.15 and numbers[j+2] in missing:
                    flags.append("constant volume across transition")
            rows[name] = dict(kind="condensed", atoms=atoms, charge=0, line=i+1, reason=reason, flags=flags)
            if reason:
                continue
            data = [formula, lines[i+2], *(0. if x == 999999. else x for x in numbers)]
            state = pygcc.heatcap(T=tc, P=pressure, Species_ppt=data, Species=name, method="SUPCRT")
            require(np.isfinite(state.dG).all() and min(state.dCp[valid]) > 0, "Invalid solid " + name)
            energies[name] = np.where(valid, state.dG * 4.184, np.nan).reshape(SHAPE)
    require(len(rows) == 1610 and len(energies) == 1550, "Unexpected SPEQ coverage")


def species_energies(standalone=False):
    import pygcc
    require(version("pygcc") == "1.5.4", "Use PyGCC 1.5.4")
    base = Path(pygcc.__file__).parent
    for name, checksum in PYGCC_FILES.items():
        require(digest(base / name) == checksum, "Unexpected PyGCC file " + name)
    lines = (base / "default_db/speq23.dat").read_text(encoding="latin1").splitlines()
    # Read every six-line source record directly. The dictionary reader collapses
    # some labels. Include the reference point and check the returned energies.
    tc = np.array([25., *TEMPS * len(PRESSURES)])
    p = np.array([1., *(x * 10 for x in PRESSURES for _ in TEMPS)])
    water = pygcc.iapws95(T=tc, P=p)
    require(np.all(p > pygcc.iapws95(T=tc, P="T").P) and water.rho.min() > 500, "Outside liquid grid")
    properties = dict(rho=water.rho, E=pygcc.water_dielec(T=tc, P=p, Dielec_method="JN91").E)
    rows, energies = {}, {}

    def add(name, atoms, charge, values, kind, line, reason="", **kwargs):
        require(name not in rows and atoms and np.all(np.isfinite(values)), "Invalid record " + name)
        rows[name] = dict(kind=kind, atoms=atoms, charge=charge, line=line, reason=reason, **kwargs)
        if not reason:
            energies[name] = np.asarray(values[1:]).reshape(SHAPE) * 4.184

    add("H2O", {"H": 2, "O": 1}, 0, water.G, "solvent", None)
    # The historical file trailer omits the final Mg and Ca silicate ions.
    # Use actual block boundaries, then independently assert the pinned counts.
    gas_start = next(i for i,s in enumerate(lines) if s.strip()=="gases") + 2
    aq_start = next(i for i,s in enumerate(lines) if s.strip()=="aqueous species") + 2
    aq_end = next(i for i in range(aq_start, len(lines)) if not lines[i].strip())
    require((aq_end-aq_start) == 6*1383, "Incomplete SPEQ23 aqueous block")
    for i in [*range(gas_start, aq_start-3, 6), *range(aq_start, aq_end, 6)]:
        gas = i < aq_start
        name = lines[i].split()[0]
        formula = lines[i+1].split()[-1].replace("RU(", "Ru(")
        atoms = composition(formula)
        if not atoms:
            require(name in ("Ce++++", "Pd++", "Rh++", "Rh+++", "Ru++", "Ru+++"), "No atoms " + name)
            atoms = {name.rstrip("+"): 1.}
        if name == "H2O(g)":
            atoms["O"] = 1.
        fields = " ".join(lines[i+3:i+6]).split()
        problem = ""
        # For names that are themselves chemical formulas, independent atom
        # parsing contradicts these five atom vectors in the pinned source.
        if name in {"Al(OH)2F2-", "AlOHF2(aq)", "EuF2(aq)", "LuH2PO4++", "AuHS(aq)"}:
            problem = "SPEQ23 species name conflicts with atom counts"
        if name == "U(Pent)++":
            # The source splits a2 into two fields. Do not guess its value.
            require(fields[4:6] == ["14", ".9410"], "Unexpected split")
            rows[name] = dict(kind="aqueous", atoms=atoms, charge=2, line=i+1,
                              reason="ambiguous a2 in SPEQ23")
            continue
        numbers = list(map(float, fields))
        require(len(numbers) == (8 if gas else 11) and 999999. not in numbers, "Bad fields " + name)
        data = [name, lines[i+2], *numbers]
        if gas:
            require(numbers[-1] >= tc.max()+273.15, "Gas above Tmax " + name)
            values = pygcc.heatcap(T=tc, P=p, Species=name, Species_ppt=data, method="SUPCRT").dG
            charge = 0
        else:
            charge = int(numbers[-1])
            formal = re.search(r"([+-])\((\d+)\)", formula)
            if formal and int(formal[1] + formal[2]) != charge:
                problem = "SPEQ23 charge conflicts with formula"
            values = pygcc.supcrtaq(tc, p, data, Dielec_method="JN91", **properties)
        require(abs(values[0] - numbers[0]) < 1.e-4, "Reference energy mismatch " + name)
        add(name, atoms, charge, values, "gas" if gas else "aqueous", i+1, problem)
    require(len(rows) == 1406, "SPEQ23 inventory mismatch")
    speq_solids(lines, tc[1:], p[1:], rows, energies)
    if standalone:
        return rows, energies
    from geochemistry import mineral_ht as mh
    for file in ("speq/speq23.json", "illite/illite.json", "extra/clays.json"):
        data = json.loads(mh._verified(file, mh.catalogue()["files"][file]))
        if "species" in data:
            for name, phase in data["species"].items():
                require(rows[name]["atoms"] == phase["atoms"], "Archived formula mismatch " + name)
                np.testing.assert_allclose(energies[name], np.asarray(phase["G_J_mol"], dtype=float),
                                           rtol=1e-11, atol=1e-7, equal_nan=True)
        else:
            for name, clay in data["phases"].items():
                # Distinguish alternate models of the same mineral.
                key = "clay/" + name
                rows[key] = dict(kind="clay", atoms=clay["atoms"], charge=0, line=None, reason="")
                nodes = {(r["T_C"], r["P_Pa"]): r["G_J_mol"] for r in clay["nodes"]}
                energies[key] = np.array([[nodes[t, round(p*1e6)] for t in TEMPS] for p in PRESSURES])
    return rows, energies


def basis_set(rows):
    # One primary per element other than H and O. Ti has no SPEQ23 aqueous
    # primary. Use Rutile as its reference and do not infer any Ti mobility.
    names = """Ag+ Al+++ Ar(g) H2AsO4- Au+ B(OH)3(aq) Ba++ Be++ Bi+++ Br- HCO3- Ca++ Cd++
        Ce+++ Cl- Co++ Cr+++ Cs+ Cu++ Dy+++ Er+++ Eu+++ F- Fe++ Fr+ Ga+++ Gd+++ Ge(OH)4(aq)
        He(aq) Hf++++ Hg++ Ho+++ I- In+++ K+ Kr(aq) La+++ Li+ Lu+++ Mg++ Mn++ MoO4-- NO3-
        Na+ NbO3- Nd+++ Ne(aq) Ni++ HPO4-- Pb++ Pd++ Pm+++ Pr+++ Pt++ Ra++ Rb+ ReO4-
        Rh++ Rn(aq) Ru++ SO4-- SbO2- Sc+++ HSe- SiO2(aq) Sm+++ Sn++ Sr++ Tb+++ TcO4- Th++++
        Rutile Tl+ Tm+++ UO2++ VO++ WO4-- Xe(aq) Y+++ Yb+++ Zn++ Zr++++""".split()
    mapping = {}
    for name in names:
        primary = rows[name]
        element, = set(primary["atoms"]) - {"H", "O"}
        require(primary["atoms"][element] == 1 and not primary["reason"], "Invalid primary " + name)
        mapping[element] = name
    return mapping


def closure(terms, rows, energies):
    """Conserve every element and charge. The conventional electron has G = 0."""
    residual = Counter()
    dg = np.zeros(SHAPE)
    for name, amount in terms:
        if name == "e-":
            residual["charge"] -= amount
            continue
        data = rows[name]
        residual.update({e: c*amount for e, c in data["atoms"].items()})
        residual["charge"] += data["charge"] * amount
        dg += amount * energies[name]
    require(max(map(abs, residual.values()), default=0.) <= 1.e-9, "Unbalanced " + str(terms))
    return -dg / DENOM


def build_standards(rows, energies):
    primary = basis_set(rows)
    records, values, gs = [], [], []
    for name, data in rows.items():
        atoms = data["atoms"]
        kind = data["kind"]
        method = {"gas": "SUPCRT standard gas", "aqueous": "HKF / JN91", "clay": "clay estimate",
                  "solvent": "IAPWS95", "condensed": "SUPCRT solid"}[kind]
        info = dict(phase=name, formula="".join(e + (f"{c:g}" if c != 1 else "") for e, c in atoms.items()),
                    kind=kind, method="PyGCC / " + method, line=data["line"], charge=data["charge"],
                    reason=data["reason"], flags=data.get("flags", []))
        records.append(info)
        gs.append(energies.get(name, np.full(SHAPE, np.nan)))
        if data["reason"]:
            values.append(np.full(SHAPE, np.nan))
            continue
        terms = {primary[e]: c for e, c in atoms.items() if e not in ("H", "O")}
        for element, solvent in (("O", "H2O"), ("H", "H+")):
            terms[solvent] = atoms.get(element, 0.) - sum(
                c*rows[species]["atoms"].get(element, 0.) for species, c in terms.items())
        terms["e-"] = sum(c*rows[species]["charge"] for species,c in terms.items()) - data["charge"]
        terms = {k: c for k, c in terms.items() if abs(c) > 1e-10}
        lhs = [name, *(f"{-c:g} {s}" for s, c in terms.items() if c < 0)]
        rhs = [f"{c:g} {s}" for s, c in terms.items() if c > 0]
        info["equation"] = " + ".join(lhs) + " = " + " + ".join(rhs)
        info["terms"] = [(name, -1), *terms.items()]
        info["basis"] = terms == {name: 1}
        values.append(closure([(name, -1), *terms.items()], rows, energies))
    return records, np.asarray(values), np.asarray(gs)


ALIASES = {"CH4": "Methane(aq)", "H3BO3": "B(OH)3(aq)", "HAcetate": "Acetic_acid(aq)",
           "Acetate-": "Acetate", "Cyanide-": "CN-", "Thiocyanate-": "SCN-",
           "Ca(HCO3)+": "CaHCO3+", "Mg(HCO3)+": "MgHCO3+", "Ca(HSiO3)+": "CaHSiO3+",
           "Mg(HSiO3)+": "MgHSiO3+"}


def aqueous_name(key, rows):
    if key == "e-":
        return key
    base = re.sub(r"([+-])(\d+)$", lambda m: m[1] * int(m[2]), key)
    for n in (ALIASES.get(key), base, base+"(aq)"):
        if n in rows and rows[n]["kind"] in ("solvent", "aqueous", "electron"):
            return n
    return None


def match(row, links, rows, energies):
    converted, missing = [], []
    for i, (key, amount) in enumerate(parse_equation(row["equation"])):
        label = row["phase"]
        if i == 0 and row["kind"] == "condensed":
            name = next((k if model=="SPEQ23" else "clay/"+k for model,k in links.get(label, [])
                         if model in ("SPEQ23","Clays","Illite")), None)
        elif i == 0 and row["kind"] == "gas":
            name = label if label in rows and rows[label]["kind"] == "gas" else None
        else:
            name = aqueous_name(key, rows)
        if name not in energies and name != "e-":
            missing.append((label if i == 0 and row["kind"] in ("condensed","gas") else key)
                           + (": " + rows[name]["reason"] if name in rows else ""))
        else:
            converted.append((name, amount))
    if missing:
        row["reason"] = "no validated PyGCC match for " + ", ".join(dict.fromkeys(missing))
        return
    try:
        result = closure(converted, rows, energies)
    except ValueError:
        row["reason"] = "PyGCC reaction fails element or charge balance"
        return
    row["terms"] = converted
    return result


def build_parent(source, work, rows, energies):
    from geochemistry import mineral_ht as mh
    links_file = "phases/links.json"
    links = json.loads(mh._verified(links_file, mh.catalogue()["files"][links_file]))[source]
    with np.load(work / (source+".native.npz"), allow_pickle=False) as data:
        records = json.loads(str(data["rows"]))
        grid = data["grid"]
    for i, row in enumerate(records):
        if row["kind"] == "basis":
            require(np.max(abs(grid[i])) < 1.e-10, "Non-zero identity " + row["phase"])
            row["method"] = "basis identity"
            continue
        result = match(row, links, rows, energies)
        if result is not None:
            # A partial-coverage standard cannot supply the entire window. Keep
            # the parent law over the entire interval when one is available.
            if np.isfinite(result).all() or row["law"] == "no temperature law":
                grid[i] = result
                row["method"] = "PyGCC / SPEQ23 reaction"
                continue
            row["reason"] = "PyGCC coverage limited by source Tmax"
        if row["law"] == "no temperature law":
            grid[i] = np.nan
            row["method"] = "unavailable"
        else:
            row["method"] = "parent / " + row["law"]
    return records, grid


def alternatives(parents, species, energies):
    """Compare independent databases only for identical labels and formulas.

    If the written equations differ, the target minus donor reaction must close
    using verified SPEQ23 aqueous species alone. Never use a derived donor.
    """
    candidates = {}
    for source, (rows, native) in parents.items():
        for i, row in enumerate(rows):
            if row["kind"] != "basis" and row["law"] != "no temperature law":
                key = row["phase"], row["formula"], row["kind"]
                candidates.setdefault(key, []).append((source, row, native[i].copy()))
    for source, (rows, grid) in parents.items():
        for i, row in enumerate(rows):
            if row["method"] != "unavailable":
                continue
            key = row["phase"], row["formula"], row["kind"]
            matches = []
            for donor, other, values in candidates.get(key, []):
                if donor == source or not np.isfinite(values).all():
                    continue
                net = Counter()
                for record, sign in ((row, 1.), (other, -1.)):
                    for j, (name, amount) in enumerate(parse_equation(record["equation"])):
                        if j == 0 and row["kind"] in ("condensed", "gas"):
                            require(amount == -1, "Unexpected phase coefficient")
                            continue
                        net[name] += sign * amount
                terms = [(aqueous_name(name, species), c) for name, c in net.items() if abs(c) > 1.e-10]
                if any(n != "e-" and n not in energies for n, _ in terms):
                    continue
                try:
                    delta = closure(terms, species, energies)
                except ValueError:
                    continue
                matches.append((donor, other, values + delta, terms))
            if matches:
                # Exact equations first, followed by the shortest basis change.
                donor, other, values, terms = min(matches, key=lambda v: len(v[3]))
                row.update(method="alternative + PyGCC cycle" if terms else "alternative / same equation",
                           donor=donor, donor_line=other["line"], donor_equation=other["equation"],
                           terms=terms, donor_method=other["method"])
                grid[i] = values


def publish(dest, datasets):
    dest.mkdir(parents=True, exist_ok=False)
    index = dict(schema="frreact.component-ht/1", scope="diagnostic_only", pygcc="1.5.4",
                 temperature_C=TEMPS, pressure_MPa=PRESSURES, source_hashes=PYGCC_FILES, sources={})
    for source, (rows, values, *fields) in datasets.items():
        require(values.shape == (len(rows), *SHAPE) and not np.isinf(values).any(), "Invalid grid")
        name = dest / (source + ".npz")
        arrays = dict(logk=values, records=json.dumps(rows, allow_nan=False, separators=(",", ":")),
                      source=source, temperature=TEMPS, pressure=PRESSURES)
        if fields:
            arrays["G_J_mol"], = fields
            require(np.array_equal(np.isfinite(values), np.isfinite(fields[0])), "Incomplete energies")
        np.savez_compressed(name, **arrays)
        finite = np.isfinite(values).reshape(len(rows), -1)
        info = dict(rows=len(rows), full=int(finite.all(axis=1).sum()), valid=int(finite.sum()),
                    missing=int((~finite.any(axis=1)).sum()), methods=Counter(r["method"] for r in rows),
                    categories=Counter(r["kind"] for r in rows), sha256=digest(name))
        index["sources"][source] = info
        print(source, info, flush=True)
    file = dest / "index.json"
    file.write_text(json.dumps(index, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    (dest / "index.sha256").write_text(digest(file)+"\n", encoding="ascii")
    print("Index SHA-256", digest(file))


def build(dest, standalone=False):
    dest.parent.mkdir(parents=True, exist_ok=True)
    species, energies = species_energies(standalone)
    datasets = {"PyGCC_SPEQ23": build_standards(species, energies)}
    if not standalone:
        from geochemistry import mineral_ht as mh
        for source in ht.PARENTS:
            datasets[source + "_active"] = active_grid(source, species)
        with TemporaryDirectory(dir=dest.parent) as directory:
            work = Path(directory).resolve()
            collect(work)
            parents = {k: build_parent(k, work, species, energies) for k in ht.PARENTS}
            alternatives(parents, species, energies)
            for source, (records, grid) in parents.items():
                parent_hash = mh.catalogue()["sources"][source]["sha256"]
                for record in records:
                    record["parent_sha256"] = parent_hash
                datasets[source+"_all"] = records, grid
    publish(dest, datasets)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path, help="New output directory")
    parser.add_argument("--speq-only", action="store_true",
                        help="All SPEQ23 entries. No registered databases required.")
    args = parser.parse_args()
    build(args.destination.resolve(), args.speq_only)
