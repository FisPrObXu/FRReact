"""Geometry validation, solution coordinates and isolated native startup."""
import os
import subprocess
import sysconfig
import numpy as np
from geochemistry.rc3.fluids import bind_recipes
from geochemistry.v250 import finite_phase_model
from transport_runtime.contract import ROOT, DRIVER, read, sha256_file
def geometry(frame,labels,config,spec):
    from transport_runtime.labels import label_mapping
    shape=frame['shape_zyx']
    factor=config['chemistry']['factor']
    spacing=np.asarray(frame['spacing'],float)
    origin=np.asarray(frame['origin'],float)
    direction=np.asarray(frame['direction'],float)
    if (frame['axis_order']!='ZYX' or frame['length_unit']!='m' or len(shape)!=3
            or type(factor)!=int or factor<3 or any(type(n)!=int or n<factor or n%factor for n in shape)
            or spacing.shape!=(3,) or not np.all(np.isfinite(spacing)&(spacing>0))
            or origin.shape!=(3,) or not np.isfinite(origin).all() or direction.shape!=(3,3)
            or not np.isfinite(direction).all() or not np.allclose(direction.T@direction,np.eye(3))):
        raise ValueError('Check ZYX nesting, physical XYZ spacing, origin and direction')
    if labels.stat().st_size!=int(np.prod(shape)):
        raise ValueError('Expected one uint8 class per native voxel, without cropping')
    mapping,_=label_mapping(np.memmap(labels,dtype=np.uint8,mode='r'),config['classes'],spec)
    axis=config['hydraulics']['axis']
    if axis not in ('x','y','z'):
        raise ValueError('Missing flow axis')
    face=float(np.prod(np.delete(np.asarray(shape[::-1])*spacing,'xyz'.index(axis))))
    return dict(shape_zyx=[n//factor for n in shape],native_counts=mapping["native_counts"],label_mapping=mapping,axis=axis,area_m2=face)


def native_coordinates(recipes,aliases,settings):
    """Expose all phase elements to FindComponents without running or seeding a reaction."""
    phases=tuple(aliases.values())
    liquid=bind_recipes(settings['database'],recipes,component_h2o=True,preserve_native=True)
    probe=finite_phase_model.assemble(phases,recipes,'A0',phases,{},None,np.zeros((1,len(phases))),
        np.ones(1)*1e-3,np.ones(1)*1e-3,database_id=settings['database'],threads=1,
        scaling=settings['equilibrium_scaling'],precipitate=np.zeros((1,len(phases)),bool))
    try:
        components=list(probe.components)
        mw=float(probe.rm.GetGfw()[components.index('H2O')])*1e-3
    finally:
        probe.close()
    if set(liquid['transport_components'])-set(components) or len(set(components))!=len(components):
        raise ValueError('Assembled mineral basis lost a liquid coordinate')
    vectors={k:{c:v['concentration_mol_L'].get(c,0.) for c in components}
             for k,v in liquid['recipes'].items()}
    return components,vectors,mw



def launch(directory,action,contract):
    """Each call uses a fresh mpiexec and an independently initialized native library."""
    env=os.environ|contract['threads']|dict(LC_NUMERIC='C',FRREACT_LAUNCHER_HOLDS_SLOT='1',
        FRREACT_MPI_RANKS='30')
    env['LD_LIBRARY_PATH']=str(ROOT/'var/runtime/petsc/distributed-3.26.1/lib')+os.pathsep+env.get('LD_LIBRARY_PATH','')
    env['PYTHONPATH']=env['PYTHONPATH']+os.pathsep+sysconfig.get_path('purelib')
    args=['mpiexec','--bind-to','none','-n','30',str(ROOT/'var/runtime/petsc/venv/bin/python'),
        '-B',str(DRIVER/'initial_worker.py'),action,str(directory)]
    usage=directory/(action+'-usage.json')
    wrapper=['/usr/bin/time','-q','-f','{"wall_s":%e,"user_s":%U,"system_s":%S,"max_single_rss_KiB":%M,"exit_status":%x}',
        '-o',str(usage)]
    with (directory/(action+'.log')).open('ab') as out:
        subprocess.run(wrapper+args,stdout=out,stderr=subprocess.STDOUT,env=env,check=True)
    receipt=read(directory/(action+'-worker.json'))
    if (receipt['action']!=action or receipt['ranks']!=30 or receipt['clock_s']!=0 or
            receipt['input_sha256']!=sha256_file(directory/'input/a0-input.json')):
        raise ValueError('Unexpected A0 worker identity')
    return receipt|dict(usage=read(usage),command=args)



