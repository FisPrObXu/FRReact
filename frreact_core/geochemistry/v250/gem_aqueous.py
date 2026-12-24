"""Single-liquid GEMS3K tables for measured-fluid screening.

Legacy oxide tables reconstruct oxygen. Finite redox tables balance O directly. Never transport Zz as an element.
"""
from pathlib import Path
import json
import math
import numpy as np

from .gem_system import fingerprint, parse, register, require, verified
from .gem_decisions import activity_contract
from . import gem_models, gem_redox


def oxygen(valence, inventory):
    if "O" in inventory:
        return inventory["O"]
    return .5 * math.fsum(-x if k=="Zz" else valence[k]*x for k,x in inventory.items())


def build_liquid(template, directory, table, totals, phases=(), *, background=None,
                 convergence=None, code="H", params=None, mode="SIA"):
    """Build only the nonempty IC axes and chemically accessible species."""
    contract = activity_contract(background, mode, code=code, params=params)
    effective = contract["effective"]
    code = effective["code"]
    info = gem_models.AQUEOUS[code]
    vals = list(effective["params"])
    _, payload = verified(template)
    _, base = parse(payload["ipm"],"ipm")
    require(list(base["LsMod"][:3])==[2,0,4]
            and len(base["PMc"])>=8,"expected the series1 parameter layout")
    if code == "H" and params is None:
        pmc = list(base["PMc"][:8])
        pmc[4] = 1.0
    else:
        pmc = vals + [0.0, 0.0, 0.0]
    charge = table["valence"]
    redox = gem_redox.finite(table)
    require(("O" in totals) == redox and "Zz" not in totals
            and not (redox and "Sred" in totals), "Inconsistent oxygen or sulfur basis")
    require(set(totals)<=set(charge) and "H" in totals and all(
        math.isfinite(x) and x>0 for x in totals.values()),"only positive analytical components")
    axis = sorted(totals)+["Zz"]
    names = set(phases)
    require(len(phases)==len(names),"duplicate phase")
    t,p = table["T_K"],table["P_Pa"]
    require(p>table["Psat_Pa"]>0 and table["denW"][0]>0 and table["epsW"][0]>1,
            "liquid solvent inputs missing or outside the single-point screen")
    aqueous, solids = [], []
    for rec in table["species"]:
        if not set(rec["atoms"])<=set(axis)|{"O"}:
            continue
        if rec["state"]=="Aqueous":
            aqueous.append(rec)
        elif rec["state"]=="Solid" and rec["key"] in names:
            solids.append(rec)
    require(len(solids)==len(names) and {r["key"] for r in solids}==names,
            "phase outside this inventory or missing from source")
    require([r["key"] for r in aqueous[-2:]]==["H+","H2O(aq)"],"water must be last in solution")
    records=aqueous+solids
    labels=[r["label"] for r in records]
    require(len(set(labels))==len(labels) and all(0<len(k.encode())<16 for k in labels),
            "native species axis names must be distinct and fit the DBR")
    require(all(0<len(k.encode())<6 for k in axis),"IC name too long")
    mass = table["kg_mol"]
    kg = [mass[k]+.5*charge[k]*mass["O"] for k in axis[:-1]] + [-mass["O"]/2-5.4857990888e-7]
    if redox:
        kg = [mass[k] for k in axis[:-1]] + [-5.4857990888e-7]
    matrix = []
    for r in records:
        row = [r["atoms"].get(k,0.) for k in axis[:-1]]+[r["charge"]]
        require(abs(oxygen(charge,dict(zip(axis,row)))-r["atoms"].get("O",0))<1e-12 and
                abs(math.fsum(c*x for c,x in zip(kg,row))-r["mass_kg_mol"])<1e-12,
                "inconsistent O, oxidation state or mass: "+r["key"])
        matrix.append(row)
    n,nd,nq,nph = len(axis),len(records),len(aqueous),1+len(solids)
    # Ti has no mobile carrier. Only local, finite Ti-bearing solids span its axis.
    local = int(redox and "Ti" in axis)
    require(np.linalg.matrix_rank(matrix[:nq]) == n-local and
            (not local or (np.linalg.matrix_rank(matrix) == n and
             not any("Ti" in r["atoms"] for r in aqueous))), "rank deficient chemical basis")
    bulk = [totals[k] for k in axis[:-1]]+[0.]
    dch = dict(nIC=n,nICb=n,nDC=nd,nDCb=nd,nPH=nph,nPHb=nph,nPS=1,nPSb=1,nDCs=nq,
               nTp=1,nPp=1,iGrd=0,fAalp=1,mLook=0,xic=list(range(n)),xdc=list(range(nd)),
               xph=list(range(nph)),ICNL=axis,ccIC=["f"]*(n-1)+["z"],ICmm=kg,
               DCNL=labels,ccDC=["S"]*(nq-2)+["T","W"]+["O"]*len(solids),
               DCmm=[r["mass_kg_mol"] for r in records],PHNL=["water"]+labels[nq:],
               ccPH=["a"]+["s"]*len(solids),nDCinPH=[nq]+[1]*len(solids),
               A=[v for row in matrix for v in row],Ttol=.5,TKval=[t],Psat=[table["Psat_Pa"]],
               Ptol=50000,Pval=[p],denW=table["denW"],epsW=table["epsW"],
               denWg=[0.]*5,epsWg=[0.]*5,
               V0=[r["V_m3_mol"] for r in records],G0=[r["G_J_mol"] for r in records])
    ipm = {k:v for k,v in base.items() if not isinstance(v,list)}
    if convergence is not None:
        require(0 < convergence <= base["pa_DK"], "Only tighter DK is supported")
        ipm["pa_DK"] = convergence
    ipm.update(ID_key="Liquid    G  salts       0001 0       0       0       0",pa_PE=1,
               sMod=[info["sMod"]],LsMod=list(info["LsMod"]),PMc=pmc,
               LsMdc=[0]*3,LsMdc2=[0]*3,
               LsPhl=[0]*(2*nph),SorMc=[0.]*16,LsISmo=[0]*4,LsESmo=[0]*4,
               kMod=["NNNNNN"]*nph,LsKin=[0]*(6*nph),PfFact=[0.]*nph,LsUpt=[0]*2,
               B=bulk,Pparc=[1.]*nd,fDQF=[0.]*nd,lnGmf=[0.]*nd,RLC=["B"]*nd,
               RSC=["M"]*nd,DLL=[0.]*nd,DUL=[1e6]*nd,Aalp=[0.]*nph,Sigw=[0.]*nph,
               Sigg=[0.]*nph,YOF=[0.]*nph)
    dbr = {k:0. for k in "Vs Vi Ms Mi Hs Hi Gs IS pH pe Eh Tm dt".split()}
    dbr.update(NodeHandle=0,NodeTypeHY=0,NodeTypeMT=0,NodeStatusFMT=-1,NodeStatusCH=1,IterDone=0,
               TK=t,P=p,bIC=bulk,rMB=[0.]*n,uIC=[0.]*n,bSP=[0.]*n,xDC=[0.]*nd,
               gam=[1.]*nd,dll=[0.]*nd,dul=[1e6]*nd,aPH=[0.]*nph,xPH=[0.]*nph,omPH=[0.]*nph,
               vPS=[0.],mPS=[0.],xPA=[0.],amru=[1e6],amrl=[0.],bPS=[0.]*n)
    directory=Path(directory)
    directory.mkdir(parents=True,exist_ok=True)
    files={"salts.lst":'-j "salts-dch.json" "salts-ipm.json" "salts-dbr.json"\n'}
    for role,value in (("dch",dch),("ipm",ipm),("dbr",dbr)):
        doc=[{"_key":"salts-"+role,"set":"salts",role:value}]
        files["salts-"+role+".json"]=json.dumps(doc,allow_nan=False,indent=2)+"\n"
    for name,data in files.items():
        path=directory/name
        if path.exists():
            require(not path.is_symlink() and data==path.read_text(),"changed liquid system "+name)
        else:
            with path.open("x") as f:
                f.write(data)
    return register(directory/"salts.lst",table["database"]+" "+fingerprint(table))
