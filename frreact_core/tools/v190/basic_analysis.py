#!/usr/bin/env python3
"""Assignment-free, hash-bound structural baseline for an imported handoff."""
from __future__ import annotations
import argparse,json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from project_results import ProjectResultStore
from project_results.label_layers import label_path
from visualization.figure_data import ProjectFigureData,sha256


def components_and_spans(pore, rank, faces=None):
    """Label voids and count components touching both selected planes."""
    import numpy as np
    from scipy import ndimage as ndi

    components, count = ndi.label(pore, ndi.generate_binary_structure(3, rank))
    sizes = np.bincount(components.ravel())
    sizes[0] = 0
    span = {}
    for dim, axis in enumerate('zyx'):
        low, high = (0, pore.shape[dim] - 1) if faces is None else faces[dim]
        ids = (set(np.unique(np.take(components, low, dim)))
               & set(np.unique(np.take(components, high, dim)))) - {0} if low != high else set()
        span[axis] = {'spans': bool(ids), 'components': len(ids),
                      'voxels': int(sum(sizes[index] for index in ids))}
    return components, {'components': int(count), 'largest_component_voxels': int(sizes.max(initial=0)),
                        'spanning': span}


def analyze(project_id,*,root=None,store=None,name=None):
 import numpy as np
 from visualization.block_statistics import block_statistics
 store=store or ProjectResultStore(root);data=ProjectFigureData(project_id,root=store.root)
 receipt=data.receipt
 if (receipt.get('validation') or {}).get('valid') is False:
  raise ValueError('import validation failed; repair input checks before analysis')
 roi=data.roi_mask().astype(bool)
 if not roi.any():raise ValueError('empty valid ROI')
 hydraulic=data.a_root/label_path(receipt.get('arrays',{}),'hydraulic_domain_labels')
 domains=receipt.get('hydraulic_domain') or {}
 void_ids=[int(k) for k,v in domains.get('b_flow_model_by_domain',{}).items() if v==10]
 if not domains:
  void_ids=[1]  # Original byte-coded hydraulic contract.
 if hydraulic.is_file() and void_ids:
  labels=data.hydraulic()
  pore=np.isin(labels,np.asarray(void_ids,dtype=labels.dtype))&roi
  code=', '.join(map(str,void_ids))
  source=hydraulic;definition=f'A hydraulic RESOLVED_VOID (code {code}) intersected with ROI mask'
  semantic='resolved CT-mask porosity; not measured bulk/helium porosity'
 else:
  source=data.a_root/'arrays/pore_candidate.uint8.raw'
  pore=data.array('arrays/pore_candidate.uint8.raw',np.uint8).astype(bool)&roi
  labels=None;definition='unvalidated pore candidate intersected with ROI mask'
  semantic='candidate voxel fraction; explicit model interpretation required before flow'
 sources=[source,data.a_root/'arrays/roi_mask.uint8.raw',data.receipt_path]
 hashes={str(p.relative_to(data.project_dir)):sha256(p) for p in sources}
 source_package=receipt.get('source_package')
 package_hash=receipt.get('source_package_sha256')
 if not package_hash and source_package and Path(source_package).is_file():package_hash=sha256(Path(source_package))
 manifest=store.create_run(project_id,scenario_id='imported_structure_baseline',
  title=name or 'Basic structural parameters',run_type='basic_analysis',
  source_package=source_package,source_package_sha256=package_hash,
  input_hashes=hashes,solver_version='none; no hydraulic assignment or LBM',status='RUNNING',
  parameters={'definition':definition,'connectivity':[6,18,26],'block_zyx':[16,16,16]})
 rid=manifest['run_id'];connectivity={}
 try:
  for rank,name in ((1,'6'),(2,'18'),(3,'26')):
   cc,connectivity[name]=components_and_spans(pore,rank)
   if rank==1:
    store.save_field(project_id,rid,'structure_components_6.npz',{'components':cc,'resolved_mask':pore,'valid_mask':roi})
  blocks=block_statistics(pore,roi,block_zyx=(16,16,16),spacing_xyz=data.spacing,origin_center_xyz=data.origin)
  if labels is not None:
   ids,counts=np.unique(labels[roi],return_counts=True)
   store.save_table(project_id,rid,'domain_counts.csv',[{'domain_code':int(i),'valid_voxels':int(n),'fraction_of_valid':int(n)/int(roi.sum())} for i,n in zip(ids,counts)])
  # Keep complete support coordinates and counts, not a cropped block mean.
  rows=blocks['rows']
  encoded=[{k:json.dumps(v) if isinstance(v,(list,dict,tuple)) else v for k,v in row.items()} for row in rows]
  store.save_table(project_id,rid,'basic_blocks.csv',encoded)
  result={'schema':'ctpro-basic-structure/1.0','project_id':project_id,'run_id':rid,
   'input_hashes':hashes,'source_refs':[str(p.relative_to(data.project_dir)) for p in sources],
   'shape_zyx':list(data.shape),'spacing_m_xyz':list(data.spacing),'origin_m_xyz':list(data.origin),
   'domain_voxels':int(pore.size),'valid_voxels':int(roi.sum()),'pore_voxels':int(pore.sum()),
   'voxel_volume_m3':float(np.prod(data.spacing)),
   'resolved_void_volume_m3':float(pore.sum()*np.prod(data.spacing)),
   'porosity':float(pore.sum()/roi.sum()),'porosity_semantics':semantic,'mask_definition':definition,
   'connectivity':connectivity,'blocks':{'count':len(rows),'weighted_porosity':blocks['weighted_porosity'],'checks':blocks['checks']},
   'hydraulic_assignment_required':True,'K':None,
   'next_steps':['explicit M0 resolved-void/solid scenario with fluid and boundary conditions',
                 'optional independent M1 assignment, geometry, transport and chemistry modules; base analysis is preserved']}
  store.save_diagnostic(project_id,rid,'basic_structure.json',result)
  result_md_path=store.run_dir(project_id,rid)/'analysis/result.md'
  result_md_path.write_text(
   '# Basic structural analysis\n\n## Result\n'+json.dumps({k:result[k] for k in ('pore_voxels','valid_voxels','porosity','connectivity')},indent=2)+
   '\n\n## Scope\n'+semantic+'\nNo permeability or mineral property is assigned by this analysis.\n\n## Next step\nCreate an explicit M0 baseline; extended assignments belong to separate scenarios/runs.\n',encoding='utf-8')
  store._record(project_id,rid,'analysis',result_md_path,'analysis_description')
  store.update_run(project_id,rid,status='COMPLETED',
    scientific_validity={'state':'STRUCTURAL_PARAMETERS','scope':definition},
    context={'basic_structure':'diagnostics/basic_structure.json','result_md':'analysis/result.md'})
  return result
 except Exception as exc:
  store.update_run(project_id,rid,status='FAILED',error=str(exc));raise


def main():
 ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--project',required=True);ap.add_argument('--projects-root')
 a=ap.parse_args();print(json.dumps(analyze(a.project,root=a.projects_root),ensure_ascii=False))
if __name__=='__main__':main()
