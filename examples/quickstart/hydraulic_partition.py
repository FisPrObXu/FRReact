"""A synthetic, eight-cell example of fixed-discharge hydraulic substitutions.

Run with Python, NumPy and SciPy. Restrict ten contacts on each internal x face.
All external conductances remain fixed. No CT, chemistry or coupled run is used.
"""
import json
from pathlib import Path
from runpy import run_path


def example():
    here = Path(__file__).resolve().parent
    source = here/"checks/check_face_conductance.py"
    fixture = run_path(str(source))
    close = fixture["close"]
    state, flow = fixture["setup"]("parallel")
    k1, k2 = fixture["K1"], fixture["K2"]
    q = 1.e-13
    result = {}
    for label, selected in (("less_conductive", k1), ("more_conductive", k2)):
        solutions = {}
        for name, body, fill in (("start",1.,0.), ("body",1.4,0.),
                                 ("throat",1.,.5), ("end",1.4,.5)):
            # Each internal face has 12 contacts with k1 and 13 with k2.
            # Attenuate ten contacts in the selected set, keeping both halves equal.
            g0 = 12*k1+13*k2
            g = body*(g0-10*selected*(1-(1-fill)**2))
            faces, _ = flow.conductance(state.permeability())
            faces[flow.drive] *= g/g0
            _, qin, qout, info, fields, _ = flow.update(
                state.pore().sum(axis=1), fixed=False, face_conductance=faces)
            # Scale the linear solution at 2 Pa to the prescribed total discharge.
            drop = flow.dp*q/qin
            close(qin, qout)
            close(fields["qx"]*(q/qin), q/4)
            # Four columns in parallel. Two exterior half-cells in series
            # contribute the same resistance as the original internal face.
            scale = fixture["FACTOR"]*fixture["MU"]/fixture["SPACING"]
            close(drop, q/4*scale*(1/g0+1/g))
            k = float(info["effective_K_m2"])
            close(k, 2/(25*(1/g0+1/g)))
            solutions[name] = dict(K_m2=k, drop_Pa=float(drop))
        a,b,t,e = [r["K_m2"]/solutions["start"]["K_m2"] for r in solutions.values()]
        body = (b-a+e-t)/2
        throat = (t-a+e-b)/2
        close(body+throat,e-a)
        close(e,solutions["start"]["drop_Pa"]/solutions["end"]["drop_Pa"])
        result[label] = dict(solutions=solutions,body_pp=100*body,throat_pp=100*throat,net_pct=100*(e-a))
    if not result["less_conductive"]["net_pct"] > 0 > result["more_conductive"]["net_pct"]:
        raise ValueError("Expected opposite signs at equal filling")
    return dict(Q_m3_s=q, contacts_per_face=25, restricted_per_face=10,
                fill_fraction=.5, internal_body_factor=1.4, cases=result)


if __name__ == "__main__":
    print(json.dumps(example(),indent=2,allow_nan=False))
