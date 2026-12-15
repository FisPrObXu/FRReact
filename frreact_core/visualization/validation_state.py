"""Derive card and renderer eligibility from verified project evidence."""
from pathlib import Path
import json
from .figure_data import sha256
from .structural_validation import SCHEMA

TARGETS={'Fig03b_Voxel_Connectivity':'voxel','Fig03_Pore_Network':'graph',
         'Fig04_PNM_Statistics':'statistics','Fig05_Local_K_REV':'K','Fig05b_SVE_REV':'SVE_REV'}


def verified_bundle(data):
    path=data.run_dir/'diagnostics/validation_bundle.json'
    if not path.is_file():
        return None,'This run has no independent four-figure validation bundle.'
    b=json.loads(path.read_text())
    if b.get('schema')!=SCHEMA or b.get('project_id')!=data.project_id or b.get('run_id')!=data.run_id:
        return None,'Validation identity/schema does not match the selected project/run.'
    for src in b.get('inputs',[]):
        p=Path(src['path'])
        if not p.is_file() or sha256(p)!=src['sha256']:
            return None,'Input changed since validation: '+str(p)
    for src in b.get('evidence',[]):
        p=(data.run_dir/src['path']).resolve()
        if data.run_dir.resolve() not in p.parents or not p.is_file() or sha256(p)!=src['sha256']:
            return None,'Evidence changed or is missing: '+src['path']
    if not b.get('inputs') or not b.get('evidence'):
        return None,'Validation hashes are incomplete.'
    return b,None


def passed(gate):
    checks=gate.get('checks') or {}
    return bool(checks) and all(value is True for value in checks.values())


def derive_states(b=None,error=None):
    states={}
    for fid,group in TARGETS.items():
        s={'figure_id':fid,'status':'BLOCKED','blocking_reason':error,
           'input_mask_hash':b.get('input_mask_hash') if b else None,
           'evidence':[],'next_step':'Independently validate this project mask and numerical evidence.',
           'action':{'kind':'validate','label':'复核原始输入并重建'},'metrics':{}}
        if b:
            s['evidence']=['diagnostics/validation_bundle.json']
            if group in ('voxel','graph','K'):
                gate=b[group];ok=passed(gate)
                s['status']='RESEARCH_QC_PASSED' if ok else 'BLOCKED'
                s['blocking_reason']=None if ok else '; '.join(k for k,v in gate['checks'].items() if not v)
                s['checks']=gate['checks']
                s['scope']={'voxel':'full-resolution CT-mask structure under 6-connectivity',
                            'graph':'mask-preserving structural region adjacency; no hydraulic throat model',
                            'K':'conditional central-segment K of one 64^3 M0 window'}[group]
                filename={'voxel':'voxel_validation.json','graph':'graph_validation.json','K':'conditional_k_validation.json'}[group]
                s['evidence'].append('diagnostics/'+filename)
                if group=='graph':s['evidence'].append('diagnostics/extraction_stage_audit.json')
                if ok:
                    s['next_step']='Render the validated scope; keep metric-specific limitations in result.md.'
                    s['action']={'kind':'generate','label':'生成已验证结构图' if group!='K' else '生成条件性局部 K'}
                if group=='K':s['metrics']={'conditional_local_K':{'passed':ok},'SVE':{'passed':False,'reason':b['SVE_REV']['reason']},'REV':{'passed':False,'reason':b['SVE_REV']['reason']}}
            elif group=='statistics':
                s['metrics']=b['graph']['metrics']
                valid=[k for k,v in s['metrics'].items() if v['passed']]
                s['status']='RESEARCH_QC_PASSED' if valid else 'BLOCKED'
                s['blocking_reason']=None if valid else 'No independently validated structural metric.'
                s['scope']='Only validated metrics: '+', '.join(valid)
                s['evidence'] += ['diagnostics/graph_validation.json','diagnostics/throat_geometry_plan.json']
                s['next_step']='Validate throat geometry and path definitions separately; hydraulic solve is not a gate for volume/coordination.'
                s['action']={'kind':'generate','label':'生成已通过指标'} if valid else s['action']
            else:
                gate=b['SVE_REV']
                ok=bool(gate.get('SVE_passed') and gate.get('REV_passed'))
                s['status']='RESEARCH_QC_PASSED' if ok else 'BLOCKED'
                s['blocking_reason']=None if ok else gate['reason']
                s['scope']='independent-window sampling and representativeness'
                s['metrics']={'SVE':{'passed':gate['SVE_passed']},'REV':{'passed':gate['REV_passed']}}
                s['next_step']='Sample non-overlapping locations at several sizes, validate each solve, then quantify variance and size stability.'
                s['action']={'kind':'plan','label':'查看独立窗口采样计划','path':'diagnostics/window_sampling_plan.json'}
                s['evidence'] += ['diagnostics/conditional_k_validation.json','figures/Fig05b_SVE_REV/result.md']
        states[fid]=s
    return states


def figure_states(data):
    b,error=verified_bundle(data)
    states = derive_states(b,error)
    if b:
        from project_results.dependencies import artifact_validity
        issues=[]
        for src in b.get('inputs',[]):
            validity=artifact_validity(data.project_dir,sha256=src.get('sha256'))
            issues.extend(validity['issues'])
        if issues:
            state=states['Fig05_Local_K_REV']
            state.update(status='BLOCKED',blocking_reason='; '.join(sorted({r['reason'] for r in issues})),
                         next_step='Run the corrected original-coordinate window and independently validate geometry, vectors and measurement planes.',
                         action={'kind':'validate','label':'重新计算已修正窗口'})
            state['invalidation_evidence']='results/artifact_invalidations.json'
    return states


def require(data,fid):
    b,error=verified_bundle(data)
    state=figure_states(data)[fid]
    if state['status']=='BLOCKED':raise ValueError(state['blocking_reason'])
    return b,state
