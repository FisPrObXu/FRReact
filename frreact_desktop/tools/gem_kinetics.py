"""Read-only rate catalogue and isolated CT fresh-feed experiments."""
import argparse
import json
import math
import os
from pathlib import Path
import re
from tempfile import TemporaryDirectory

import numpy as np

from geochemistry.v250 import gem_conditions, gem_design, gem_kinetics, gem_rates, gem_amr
from geochemistry.v250.gem_system import fingerprint, require


def frozen(root, run_id):
    require(re.fullmatch(r'run_[0-9a-f]{16}',run_id), 'Invalid request ID')
    folders=list(root.glob(run_id[4:]+'*'))
    require(len(folders)==1, 'Missing or ambiguous request')
    folder=folders[0]
    path=folder/(folder.name+'.json')
    require(path.resolve().is_relative_to(root.resolve()), 'Invalid request path')
    data=json.loads(path.read_bytes())
    require(fingerprint(data)==folder.name and data['kind']=='history', 'Invalid history request')
    return data,folder.name


def experiment(root, args, spec):
    from geochemistry.v250.gem_production import Grid
    data,request=frozen(root,args.run_id)
    require(1<=args.stage<=len(data['schedule']), 'Invalid stage number')
    stage=data['schedule'][args.stage-1]
    require(0<args.seconds<=stage['end_s']-stage['start_s'], 'Invalid exposure duration')
    point=stage.get('point')
    p=gem_conditions.at_point(data['plan'],point)
    p.pop('mineral_access',None)
    p.update(initialization=gem_design.AQUEOUS_INITIALIZATION,mineral_kinetics=spec)
    p['model']['request']=fingerprint(data)
    g=Grid(p,point)
    bath=stage['bath']
    aq=g.vectors[bath]*(1000.*g.layout.volume_m3[:,None])
    interval=dict(parent='fresh-feed-experiment',start_s=0,end_s=args.seconds,
                  duration_s=args.seconds,bath=bath)
    contact=g.contact(dict(solid_mol=g.reference.stock),aq,interval)
    i=args.cell
    require(i in contact.groups, 'Invalid zero-based domain index')
    job=gem_kinetics.cell_input(g,i,contact.groups[i])
    mixed=spec.get('integrator')==gem_amr.VERSION
    paired=None
    if mixed:
        for m,(f,r) in contact.pairs.items():
            if i in (m,f):
                paired=[gem_kinetics.cell_input(g,j,contact.groups[j]) for j in (m,f)],r,int(i==f)
                break
    def solve(c,saved=None):
        if not mixed:
            return gem_kinetics.integrate(c,job,args.seconds,saved)[2:]
        from geochemistry.v250.gem_kinetic_contact import _restore, _identity
        if paired:
            jobs,r,n=paired
            rows,state=gem_amr.paired(c,*jobs,r,args.seconds,saved)
            for owner,row in zip(jobs,rows):
                _restore(c,owner,args.seconds,row,state)
            require(saved is None or rows[n]==saved,'Changed paired experiment')
            return state,rows[n]
        _,state,row=gem_amr.contact(c,job,args.seconds,saved)
        _restore(c,job,args.seconds,dict(row,input=_identity(job,args.seconds)))
        return state,row
    with gem_kinetics.Aqueous(contact.config) as c:
        start=c.speciate(job['liquid'])
        end,trace=solve(c)
    with gem_kinetics.Aqueous(contact.config) as c:
        solve(c,trace)
    return dict(scope='diagnostic-only/virgin-solid/fresh-feed/no-transport',accepted_s=0,
                request=request,stage=args.stage,bath=bath,cell=i,domain='mobile'
                if i<g.layout.n_mobile else 'film',seconds=args.seconds,
                temperature_K=g.table['T_K'],pressure_Pa=g.table['P_Pa'],mineral_kinetics=spec,
                pH_initial=start.ph,pH_final=end.ph,water_kg_per_kg=end.water*c.mass,
                solid_delta_mol_per_kg=dict(zip(g.phases,trace['delta'],strict=True)),
                final_log10_omega={k:v if math.isfinite(v) else None for k,v in end.saturation.items()},
                steps=0 if mixed else len(trace['steps']),trajectory_sha256=fingerprint(trace),replay=True,
                **(dict(rapid_exchange=paired is not None,amr_native_calls=trace.get('joint',trace)['native_calls'])
                   if mixed else {}))


def main(root,args):
    parser=argparse.ArgumentParser(prog='bin/frreact native gem-kinetics',
        description='Inspect rates, build a profile, or run a read-only fresh-feed CT experiment.')
    choice=parser.add_mutually_exclusive_group()
    choice.add_argument('--profile',type=Path,help='JSON profile or arguments to gem_rates.profile')
    choice.add_argument('--area-report',action='store_true',help='Report measured CT surface proxies')
    choice.add_argument('--ct-profile',choices=['restored','pore'],help='Build a CT/REFLECT scenario')
    choice.add_argument('--ct-amr',action='store_true',help='Finite wet inventory, constrained equilibrium')
    parser.add_argument('--allow-extrapolation',action='store_true',help='Accept laboratory transfer, analogues and thermal extrapolation')
    parser.add_argument('--accessibility',type=float,help='Assumed fraction of the selected CT surface')
    parser.add_argument('--kaolinite-ssa',type=float,help='Optional kaolinite specific area in m2/kg')
    parser.add_argument('--kaolinite-seed',type=float,help='Explicit substrate area in m2/kg water')
    parser.add_argument('--run-id',help='Frozen history ID for an isolated experiment')
    parser.add_argument('--stage',type=int,default=1,help='One-based stage, default 1')
    parser.add_argument('--cell',type=int,help='Zero-based CT domain')
    parser.add_argument('--seconds',type=float,default=86400.)
    opts=parser.parse_args(args)
    if opts.ct_profile or opts.area_report or opts.ct_amr:
        require(opts.run_id and (not opts.area_report or opts.cell is None),'CT geometry requires a run ID')
    else:
        require((opts.run_id is None)==(opts.cell is None) and (opts.run_id is None or opts.profile),
                'Supply --run-id, --cell and --profile together for a trial')
    require(bool(opts.ct_profile or opts.ct_amr)==opts.allow_extrapolation and
            (opts.ct_profile or all(v is None for v in (opts.accessibility,opts.kaolinite_ssa,opts.kaolinite_seed))),
            'Use --allow-extrapolation for --ct-amr or --ct-profile. Area overrides require --ct-profile.')
    result=gem_rates.LIBRARY
    if opts.ct_profile or opts.area_report or opts.ct_amr:
        from geochemistry.v250 import gem_calibration as calibration
        data,_=frozen(root,opts.run_id)
        result=calibration.area_basis(data['plan'])
        if opts.ct_amr:
            result=gem_amr.profile(result)
        if opts.ct_profile:
            result=calibration.profile(result,opts.ct_profile,
                accessibility=1. if opts.accessibility is None else opts.accessibility,
                kaolinite_ssa=opts.kaolinite_ssa,kaolinite_seed=opts.kaolinite_seed)
    if opts.profile:
        result=json.loads(opts.profile.read_bytes())
        if 'model' not in result:
            result=gem_rates.profile(**result)
        gem_rates.validate(result)
    if opts.cell is not None:
        previous=Path.cwd()
        try:
            with TemporaryDirectory() as work:
                os.chdir(work)
                result=experiment(root,opts,result)
        finally:
            os.chdir(previous)
    print(json.dumps(result,ensure_ascii=False,allow_nan=False,indent=2))
