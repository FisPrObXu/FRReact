"""Reproduce the solid-element and dry-mass calculation with three ideal minerals."""
from fractions import Fraction
import json
from math import isclose
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]/'frreact_core'))
from transport_runtime.dry_mass import split

# Integer g/mol for hand checking. Inventories are synthetic, in mmol.
WEIGHT = dict(Na=23, Al=27, Si=28, O=16, H=1)
FORMULA = {
    'albite': dict(Na=1, Al=1, Si=3, O=8),
    'quartz': dict(Si=1, O=2),
    'diaspore': dict(Al=1, O=2, H=1),
}
STATES = [(4, 1, 1), (3, 2, Fraction(9,5)), (Fraction(13,4), Fraction(3,2), Fraction(3,2))]


def inventory(mmol):
    mmol = tuple(map(Fraction, mmol))
    atoms = {e:sum(n*m.get(e,0) for n,m in zip(mmol, FORMULA.values(), strict=True)) for e in WEIGHT}
    dry_mg = sum(n*WEIGHT[e] for e,n in atoms.items())
    return atoms, dry_mg


def compare(first, last):
    a, da = inventory(STATES[first])
    b, db = inventory(STATES[last])
    rows = {}
    for e, mass in WEIGHT.items():
        result = split(float(a[e])*1e-3, float(b[e])*1e-3, mass, float(da)*1e-6, float(db)*1e-6)
        # Independent rational calculation with mg of the element over mg of dry rock.
        expected = dict(start_wt_pct=100*mass*a[e]/da, end_wt_pct=100*mass*b[e]/db,
                        stock_pp=100*mass*(b[e]-a[e])/db,
                        dry_mass_pp=100*mass*a[e]*(da-db)/(da*db))
        expected['change_pp'] = expected['end_wt_pct']-expected['start_wt_pct']
        if not all(isclose(result[k], float(x), abs_tol=1e-12, rel_tol=1e-12) for k,x in expected.items()):
            raise ValueError('Element fraction mismatch for '+e)
        rows[e] = dict(delta_mmol=float(b[e]-a[e]), **result)
    if not isclose(sum(r['change_pp'] for r in rows.values()),0,abs_tol=1e-12):
        raise ValueError('Mass fractions do not close')
    return dict(dry_start_mg=float(da),dry_end_mg=float(db),
                quartz_delta_mmol=float(STATES[last][1]-STATES[first][1]),Si=rows['Si'],Al=rows['Al'])


if __name__=='__main__':
    print(json.dumps({'first':compare(0,1),'second':compare(1,2),'cumulative':compare(0,2)},indent=2))
