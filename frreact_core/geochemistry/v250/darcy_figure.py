"""Native Darcy face flux rendered as a cell-centred visualization proxy."""
import numpy as np

from project_results.store import sha256_file
from project_results.workflow import WorkflowRegistry
from . import qualified_refeed
from .history import INPUT, PHASE2, _read
from .native_structure import _pv, DEFAULT_VIEW

SCENARIO='v250_darcy_native_figure'


def publish(store,project,input_id):
    reg=WorkflowRegistry(store,project)
    scenario=reg.run(input_id)['scenario_id']
    if scenario==qualified_refeed.SCENARIO:
        hydraulic,source=qualified_refeed.open_field(reg,input_id)
    elif scenario==INPUT:
        data=_read(reg,input_id,'diagnostics/initial_grid.json')
        hydraulic=data['hydraulic']
        source=PHASE2.parent/hydraulic['path']
        if not source.is_relative_to(PHASE2) or sha256_file(source)!=hydraulic['sha256']:
            raise ValueError('Native Darcy source fingerprint differs')
    else:
        raise ValueError('Choose a registered Darcy input')
    coords=reg.coordinates()
    shape=reg.shape
    spacing=np.array(coords['spacing'])
    magnitude=np.zeros(shape,dtype='f4')
    with np.load(source,allow_pickle=False) as z:
        for axis,name in enumerate(('qz','qy','qx')):
            flux=z[name]
            value=np.zeros(shape,dtype='f4')
            low=tuple(slice(None,-1) if k==axis else slice(None) for k in range(3))
            high=tuple(slice(1,None) if k==axis else slice(None) for k in range(3))
            value[low]+=flux
            value[high]+=flux
            for end in (0,-1):
                boundary=tuple(end if k==axis else slice(None) for k in range(3))
                if axis==2:
                    value[boundary]*=2
            value/=2*np.prod(np.delete(spacing,2-axis))
            magnitude+=value**2
    magnitude=np.sqrt(magnitude,out=magnitude)
    pv=_pv()
    grid=pv.ImageData(dimensions=tuple(n+1 for n in shape[::-1]),spacing=spacing*1000,
                      origin=(np.asarray(reg.origin)-spacing/2)*1000)
    grid.cell_data['Darcy flux proxy [m/s]']=magnitude.ravel()
    grid.field_data['coordinate_unit']=['mm']
    q=tuple(float(x) for x in np.quantile(magnitude,(.99,.9999)))
    if q[1]<=q[0]:
        raise ValueError('Flux field does not span a visible range')
    row=store.create_run(project,scenario_id=SCENARIO,title='Native Darcy field visualization',
                         run_type='analysis',status='RUNNING',parameters={'source_run_id':input_id})
    run=row['run_id']
    try:
        field_dir=store.run_dir(project,run)/'fields'
        vti=field_dir/'native_darcy_flux.vti'
        grid.save(vti)
        image=field_dir/'native_darcy_flux.png'
        plot=pv.Plotter(off_screen=True,window_size=(1400,950))
        try:
            plot.set_background('white')
            cut=grid.extract_subset((0,shape[2],0,shape[1],0,shape[0])).cell_data_to_point_data()
            plot.add_volume(cut,scalars='Darcy flux proxy [m/s]',clim=q,
                cmap='viridis',opacity=[0.,.035,.10,.18,.32,.5,.8],show_scalar_bar=True)
            plot.add_mesh(pv.Box(grid.bounds),style='wireframe',color='#62767f')
            plot.add_text('Native Darcy field  |  upper flux tail',position='upper_left',font_size=17,color='#203843')
            centre=np.asarray(grid.center)
            width=max(spacing*np.array(shape[::-1]))*1000
            plot.camera_position=(tuple(centre+width*np.asarray(DEFAULT_VIEW)),tuple(centre),(0,0,1))
            plot.enable_parallel_projection()
            plot.camera.parallel_scale=.87*width
            plot.add_axes()
            plot.show(screenshot=str(image),auto_close=False)
        finally:
            plot.close()
        store._commit_artifacts(project,run,[store._describe_artifact(project,run,x,'flow_visualization') for x in (vti,image)])
        cfg=dict(run=run,source=hydraulic,shape_zyx=shape,association='cell',
                 quantity='Euclidean norm of incident face flux pair averages divided by face area',
                 exterior_rule='zero normal lateral flux and nearest interior x value for the positive-pressure faces',
                 units='m/s',display_interval_m_s=q,camera_vector_xyz=DEFAULT_VIEW,processing='native all voxel centres')
        store.save_diagnostic(project,run,'darcy_scene.json',cfg)
        store.update_run(project,run,status='COMPLETED',scientific_validity={'state':'DIAGNOSTIC_ONLY'})
        return cfg
    except Exception as error:
        store.update_run(project,run,status='FAILED',error=str(error))
        raise
