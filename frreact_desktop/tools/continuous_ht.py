"""Calculate a continuous HT state or export a pressure-specific PyGCC band."""
import argparse
from contextlib import chdir
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from geochemistry import continuous_ht as ht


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
    with TemporaryDirectory() as tmp:
        path = Path(tmp)/(source+".dat")
        path.write_bytes(data)
        native = bind_recipes(source, rows, database_override=(path, digest))
    return dict(source=source, temperature_C=tc, pressure_MPa=mpa, interval_C=ht.interval(tc),
                source_sha256=ht.catalogue()[source]["sha256"], default_check=default, **native), data


def main(args):
    parser = argparse.ArgumentParser(description=__doc__, prog="bin/frreact chemistry ht")
    parser.add_argument("--source", default=ht.PRIMARY, choices=[ht.PRIMARY, *ht.PARENTS])
    parser.add_argument("--temperature", type=float, required=True, help="Degrees Celsius")
    parser.add_argument("--pressure-mpa", type=float, required=True, help="Absolute MPa")
    parser.add_argument("--mix", nargs=3, type=float, metavar=("G","W","N"),
                        help="SUPCRTBL_HT recipe water mass fractions. Default is W.")
    parser.add_argument("--recipes", type=Path, help="PyGCC aqueous recipe list in JSON")
    parser.add_argument("--export", type=Path, help="New .dat file for the selected PyGCC band")
    options = parser.parse_args(args)
    try:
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
