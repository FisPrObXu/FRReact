"""Optional, hash-bound numerical-sensitivity evidence; never upgrades convergence."""
import json
from .figure_data import sha256

def relaxation_evidence(data,source):
 path=source/'diagnostics/relaxation_sensitivity.json'
 if not path.is_file():return None,[],[]
 manifest=data.store.read_manifest(data.project_id,source.name);rec=next((a for a in manifest['artifacts'] if a['path']=='diagnostics/relaxation_sensitivity.json'),None)
 if rec is None or sha256(path)!=rec['sha256']:raise ValueError('Relaxation sensitivity evidence changed or unregistered')
 r=json.loads(path.read_text())
 if r.get('execution')!='COMPLETED':raise ValueError('Relaxation sensitivity computation is incomplete')
 if r.get('source_hashes') and r['source_hashes'][0].get('field')!=sha256(data._field['npz']):raise ValueError('Sensitivity reference field hash differs')
 sources=[(path,'actual same-geometry relaxation sensitivity')]
 if r.get('paired_comparison_ref'):
  pair=(data.project_dir/r['paired_comparison_ref']).resolve()
  if data.project_dir.resolve() not in pair.parents or not pair.is_file() or sha256(pair)!=r.get('paired_comparison_sha256'):raise ValueError('Paired breakthrough sensitivity source changed')
  sources.append((pair,'same-physical-time paired breakthrough sensitivity'))
 note=f"Actual BGK relaxation {r.get('tau')} on the same geometry changes central K by {r['segment_K_relative_change']:.6%} and whole-window K by {r['whole_K_relative_change']:.6%}; maximum paired step/pulse breakthrough differences are {r.get('step_BTC_max_abs_difference')} / {r.get('pulse_BTC_max_abs_difference')} at the same physical time. This conditional result is not relaxation-independent or grid-independent physical permeability; the control is not an independent rock sample."
 return r,sources,[note]
