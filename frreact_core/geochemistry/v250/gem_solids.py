"""Build a single-node table for a closed reaction a A + b B = C (three pure solids)."""
import json
import math
from pathlib import Path

from .gem_system import parse, require, register, verified


def closed_solids(template, directory, names, kg, coefficients, point, source):
    """Use only IPM scalar controls from a verified GEMS table, never its chemical data."""
    _, payload = verified(template)
    _, ipm = parse(payload["ipm"], "ipm")
    a, b = coefficients
    require(all(type(x) is int and x > 0 for x in (a, b)), "反应计量须为正整数")
    require(len(names) == len(kg) == 3 and all(x > 0 for x in kg)
            and math.isclose(a*kg[0]+b*kg[1], kg[2], rel_tol=1e-12), "反应质量不守恒")
    t, p = point["T_K"], point["P_Pa"]
    require(len(point["V_m3_mol"]) == len(point["G_J_mol"]) == 3
            and all(x > 0 for x in point["V_m3_mol"]), "三相温压数据不完整")
    dch = dict(nIC=2, nICb=2, nDC=3, nDCb=3, nPH=3, nPHb=3, nPS=0, nPSb=0, nDCs=0,
               nTp=1, nPp=1, iGrd=0, fAalp=1, mLook=0, xic=[0,1], xdc=[0,1,2], xph=[0,1,2],
               ICNL=["A","B"], ccIC=["f"]*2, ICmm=kg[:2], DCNL=names, ccDC=["O"]*3,
               DCmm=kg, PHNL=names, ccPH=["s"]*3, nDCinPH=[1]*3, A=[1,0,0,1,a,b],
               Ttol=0.5, TKval=[t], Psat=[0.], Ptol=50000, Pval=[p],
               V0=point["V_m3_mol"], G0=point["G_J_mol"])
    # A and B are formula units. There is no solvent, charge component or mixing model.
    bulk = [a, b+1]
    ipm = {k:v for k,v in ipm.items() if not isinstance(v,list)}
    ipm.update(ID_key="Closed    G  solids      0001 0       0       0       0", pa_PE=0,
               B=bulk, Pparc=[1.]*3, fDQF=[0.]*3, lnGmf=[0.]*3, RLC=["B"]*3,
               RSC=["M"]*3, DLL=[0.]*3, DUL=[1e6]*3, Aalp=[0.]*3, Sigw=[0.]*3,
               Sigg=[0.]*3, YOF=[0.]*3)
    dbr = {k:0. for k in "Vs Vi Ms Mi Hs Hi Gs Tm dt".split()}
    dbr.update(NodeHandle=0, NodeTypeHY=0, NodeTypeMT=0, NodeStatusFMT=-1, NodeStatusCH=1,
               IterDone=0, TK=t, P=p, bIC=bulk, rMB=[0.]*2, uIC=[0.]*2, bSP=[0.]*2,
               xDC=[0.]*3, gam=[1.]*3, dll=[0.]*3, dul=[1e6]*3, aPH=[0.]*3,
               xPH=[0.]*3, omPH=[0.]*3)
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    files = {"solids.lst": '-j "solids-dch.json" "solids-ipm.json" "solids-dbr.json"\n'}
    for role, values in (("dch",dch),("ipm",ipm),("dbr",dbr)):
        doc = [{"_key":"solids-"+role, "set":"solids", role:values}]
        files["solids-"+role+".json"] = json.dumps(doc,ensure_ascii=False,allow_nan=False,indent=2)+"\n"
    for name, data in files.items():
        file = directory/name
        if file.exists():
            require(file.read_text()==data, "已有不同的固相体系，请使用新目录")
        else:
            with file.open("x") as f:
                f.write(data)
    return register(directory/"solids.lst",source)
