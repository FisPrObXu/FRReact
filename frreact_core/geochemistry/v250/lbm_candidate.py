"""Bind the 55R conditional class map to the existing native OpenLB queue."""
import numpy as np

from geochemistry.v200.structure import IMPORTED_ROI, load_layer
from project_results.workflow import WorkflowRegistry

PHYSICAL_MAPPING = {1:1, 2:2, 3:1, 4:3}
MAX_MPI_RANKS = 30
DEFAULT_MPI_RANKS = 30


def register_receiver(store,project):
    reg=WorkflowRegistry(store,project)
    if reg.receipt['identifiers'].get('roi_id')!='roi_9e670cbb':
        raise ValueError('This conditional class map belongs to 55R roi_9e670cbb')
    phase_ref,labels=load_layer(reg,'phase')
    mask_ref,mask=load_layer(reg,'roi')
    if set(np.unique(labels[mask!=0]))!=set(PHYSICAL_MAPPING):
        raise ValueError('Unexpected attenuation class IDs')
    hydraulic=np.zeros(labels.shape,dtype='u1')
    for source,role in PHYSICAL_MAPPING.items():
        hydraulic[(labels==source)&(mask!=0)]=role
    coords=reg.coordinates()
    bounds=[[0,n] for n in reg.shape]
    row=store.create_run(project,scenario_id=IMPORTED_ROI,title='v2.5 55R conditional OpenLB geometry',
        run_type='analysis',status='RUNNING',parameters={'bounds_zyx':bounds,'observed_to_hydraulic':PHYSICAL_MAPPING},
        input_hashes={ref['path']:ref['sha256'] for ref in (phase_ref,mask_ref)})
    run=row['run_id']
    store.save_field(project,run,'roi.npz',{'phase':labels,'roi':mask,'hydraulic':hydraulic})
    store.save_diagnostic(project,run,'roi_geometry.json',dict(coordinates=coords,bounds_zyx=bounds,
        mapping=PHYSICAL_MAPPING,source_roi='roi_9e670cbb',geometry_interpretation=(
        '1 and 3 resolved water. 2 matrix porous slot. 4 dense porous slot. Both class assignments are scenario assumptions.')))
    store.update_run(project,run,status='COMPLETED',scientific_validity={'state':'CONDITIONAL_LBM_GEOMETRY'})
    return run


def settings(ranks,steps,drive):
    if type(ranks) is not int or not 1<=ranks<=MAX_MPI_RANKS or type(steps) is not int or not 100<=steps<=40000:
        raise ValueError(f'Choose 1–{MAX_MPI_RANKS} ranks and 100–40,000 steps')
    if type(drive) not in (int,float) or not 0<float(drive)<=2:
        raise ValueError('Choose a positive trial pressure drop of at most 2 Pa')
    return dict(model='M1',axis='x',delta_p=drive,rho=1000.,mu=.001,tau=.8,mpi=ranks,
                max_steps=steps,sample_interval=50 if steps<=1000 else 250,
                reservoir_layers=3,checkpoint_interval=0 if steps<=1000 else 2500,
                high_k=1e-15*(.10/.153)**3,high_phi=.10,low_k=1e-18,low_phi=.005,
                k_evidence='55R_V250_CONDITIONAL_MAPPING',uncertain_mode='error')
