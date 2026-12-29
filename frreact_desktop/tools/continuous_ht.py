"""Calculate a continuous HT state, inspect minerals, or export a PyGCC band."""
import argparse
from contextlib import chdir
import csv
from hashlib import sha256
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

from geochemistry import component_ht, continuous_ht as ht
from geochemistry.mineral_ht import ILLITE_HT

MINERAL_SOURCES = (ht.PRIMARY, ILLITE_HT, *ht.PARENTS, "PyGCC", *component_ht.SOURCES)
MINERAL_FIELDS = ("source", "phase", "method", "T_C", "P_MPa", "logK", "equation",
                  "formula", "G_J_mol", "V_m3_mol", "Cp_J_mol_K", "status")
MINERAL_SCOPE = ("Original temperature expressions, PyGCC recalculations and independent endmembers "
                 "are listed separately. Original expressions and clays above 300 °C are flagged "
                 "as extrapolations. Diagnostic use only. Do not mix values across reactions. "
                 "Queries leave the selected phases of each run unchanged.")


def write_minerals(path, rows):
    """Save the exact query result, retaining method, provenance and status."""
    with path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=MINERAL_FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def calculate(source, tc, mpa, mix=None, recipes=None):
    ht.check_tp(source, tc, mpa)
    if source == ht.PRIMARY:
        from geochemistry.v250.rm_continuous import preview
        if recipes is not None:
            raise ValueError("Use G W N mass fractions with SUPCRTBL_HT")
        return preview(tc, mpa, (0, 1, 0) if mix is None else mix), None
    if mix is not None:
        raise ValueError("G W N mixtures require SUPCRTBL_HT")
    from geochemistry.rc3.fluids import bind_recipes
    data = ht.slice_bytes(source, tc, mpa)
    digest = sha256(data).hexdigest()
    default = recipes is None
    if default:
        recipes = [dict(recipe_id="NaCl", pH=6., pe=4., solution_units="mol/L",
                        analytical_component_totals=dict(Na=.1, Cl=.1, Ca=1e-5, C=2e-5),
                        charge_balance_component="pH")]
    if not isinstance(recipes, list) or not recipes:
        raise ValueError("Expected a nonempty list of aqueous recipes")
    rows = []
    for row in recipes:
        if not isinstance(row,dict) or "prepared_solution_raw" in row:
            raise ValueError("Use analytical totals for new HT inputs")
        expected = dict(database_id=source, temperature_C=tc, absolute_pressure_Pa=mpa*1e6)
        if any(row.get(k, v) != v for k,v in expected.items()):
            raise ValueError("Recipe and selected HT state disagree")
        rows.append({**row, **expected})
    # The Windows PhreeqcRM loader uses narrow filenames. The CLI already
    # runs in private scratch, so pass an ASCII path relative to that folder
    # even if the profile or TEMP contains Chinese or other Unicode text.
    with TemporaryDirectory(dir="." if os.name == "nt" else None) as tmp:
        folder = Path(os.path.relpath(tmp)) if os.name == "nt" else Path(tmp)
        path = folder / (source + ".dat")
        path.write_bytes(data)
        native = bind_recipes(source, rows, database_override=(path, digest))
    return dict(source=source, temperature_C=tc, pressure_MPa=mpa, interval_C=ht.interval(tc),
                source_sha256=ht.catalogue()[source]["sha256"], default_check=default, **native), data


def main(args):
    parser = argparse.ArgumentParser(description=__doc__, prog="bin/frreact chemistry ht")
    parser.add_argument("--source", default=ht.PRIMARY, choices=MINERAL_SOURCES,
                        help="PyGCC and SUPCRTBL_HT+Illite-Al require --minerals. "
                             "Use 225–350 °C in 5 °C steps and 17.70, 18.35, 18.51, 18.60 or "
                             "18.68 MPa. Only clays extend above 340 °C.")
    parser.add_argument("--temperature", type=float, required=True, help="Degrees Celsius")
    parser.add_argument("--pressure-mpa", type=float, required=True, help="Absolute MPa")
    parser.add_argument("--mix", nargs=3, type=float, metavar=("G","W","N"),
                        help="SUPCRTBL_HT recipe water mass fractions. Default is W.")
    parser.add_argument("--recipes", type=Path, help="PyGCC aqueous recipe list in JSON")
    parser.add_argument("--export", type=Path, help="New .dat file for the selected PyGCC band")
    parser.add_argument("--minerals", "--components", nargs="?", const="", metavar="NAME",
                        help="Read-only query by name. PyGCC_SPEQ23 and *_all include aqueous, "
                             "gas and solid entries at 225–340 °C, 17.70–18.68 MPa.")
    parser.add_argument("--csv", type=Path, help="New CSV file for the --minerals result")
    options = parser.parse_args(args)
    try:
        if options.minerals is not None:
            if options.mix is not None or options.recipes or options.export:
                parser.error("--minerals cannot be combined with --mix, --recipes or --export")
            components = options.source in component_ht.SOURCES
            if components:
                query = component_ht.query
            else:
                from geochemistry.mineral_ht import query
            with TemporaryDirectory() as tmp, chdir(tmp):
                rows = query(options.source, options.temperature, options.pressure_mpa, options.minerals.strip())
            report = dict(source=options.source, temperature_C=options.temperature,
                          pressure_MPa=options.pressure_mpa, minerals=rows,
                          scope=component_ht.SCOPE if components else MINERAL_SCOPE)
            if components and options.source != component_ht.CT:
                report["coverage"] = component_ht.catalogue()[options.source]
            text = json.dumps(report, ensure_ascii=False, allow_nan=False, indent=2)
            if options.csv:
                write_minerals(options.csv, rows)
            print(text)
            return
        if options.csv or options.source in ("PyGCC", ILLITE_HT, *component_ht.SOURCES):
            parser.error("Use --components or --minerals for diagnostic data and CSV export")
        recipes = json.loads(options.recipes.read_bytes()) if options.recipes else None
        with TemporaryDirectory() as tmp, chdir(tmp):
            report, data = calculate(options.source, options.temperature, options.pressure_mpa,
                                     options.mix, recipes)
        if options.export:
            report["export"] = str(options.export.resolve())
        text = json.dumps(report, ensure_ascii=False, allow_nan=False, indent=2)
        if options.export:
            if data is None:
                raise ValueError("SUPCRTBL_HT needs its CT adapter. Use native rm-ht prepare.")
            with options.export.open("xb") as f:
                f.write(data)
        print(text)
    except (OSError, KeyError, TypeError, RuntimeError, ValueError, ArithmeticError) as exc:
        parser.error(str(exc))
