"""Publish aligned 3D chemistry snapshots and stage trajectories."""
import json

import numpy as np

from geochemistry.v200.simulation import registered_input
from project_results.workflow import WorkflowRegistry

from . import history_composition
from .history import RUN
from .native_structure import DEFAULT_VIEW, _pv

SCENARIO='v250_history_figures'
VIEWS={'oblique':DEFAULT_VIEW,'minus_x':(-1.,0.,0.)}
SENSIBLE_T='Sensible heat T [deg C]'
REACTION_T='RM reaction T [deg C]'


def _registered_history(reg, run):
    doc=reg.run(run)
    if doc['scenario_id']!=RUN or doc['status']!='COMPLETED':
        raise ValueError('选择已经完成的真实水热演化')
    ref,path=registered_input(reg,run,'diagnostics/history_result.json')
    report=json.loads(path.read_bytes())
    if report['run']!=run:
        raise ValueError('历史结果与登记运行身份不相符')
    return doc,report,ref


def _figure_sources(doc, report):
    artifacts={row['path']:row for row in doc['artifacts']}
    initial=report['stages'][0]['phases']
    minerals=[row['phase'] for row in initial]
    stages=[]
    for row in report['stages']:
        index=row['stage_index']
        stem=f'fields/stage-{index:02d}'
        items={}
        for key,name in (('state','state.npz'),('ledger','ledger.json')):
            artifact=artifacts.get(f'{stem}/{name}')
            if artifact is None:
                raise ValueError(f'阶段 {index} 缺少已登记的 {name}')
            items[key]={k:artifact[k] for k in ('path','artifact_id','sha256')}
        if report.get('spatial_heat') and (thermal:=row.get('thermal_ledger')):
            items['temperature_fields']=dict(
                sensible_C=[thermal['temperature_min_C'],thermal['temperature_max_C']],
                reaction_C=row.get('native_temperature_range_C'))
        stages.append({k:row[k] for k in ('stage','stage_index','time_s','feed','temperature_C')} | items)
    return dict(source_run=report['run'],source_grid=report['source_grid'],
                minerals=minerals,default_mineral='Anhydrite' if 'Anhydrite' in minerals else minerals[0],
                stages=stages)


def options(store,project,run):
    reg=WorkflowRegistry(store,project)
    doc,report,_=_registered_history(reg,run)
    return _figure_sources(doc,report)


def _cell_grid(pv, coordinates, shape, factor):
    spacing=np.asarray(coordinates['spacing'])*1000
    raw=coordinates.get('direction')
    direction=np.eye(3) if raw is None else np.asarray(raw).reshape(3,3)
    # The registered origin is the centre of the first native voxel.
    # Both native and coarse VTI cells start at its lower corner.
    origin=np.asarray(coordinates['origin'])*1000-direction@(spacing/2)
    grid=pv.ImageData(dimensions=tuple(n+1 for n in shape[::-1]),spacing=spacing*factor,origin=origin)
    grid.direction_matrix=direction
    return grid


def _stamp_grid(grid, run, source):
    grid.field_data['linear_unit']=['mm']
    grid.field_data['time_s']=[source['time_s']]
    grid.field_data['source_history']=[run]
    grid.field_data['source_stage_index']=[source['stage_index']]
    grid.field_data['source_state_sha256']=[source['state']['sha256']]
    grid.field_data['source_ledger_sha256']=[source['ledger']['sha256']]


def regional_field(native, values, *, extensive=False):
    wet=native>=0
    count=np.bincount(native[wet],minlength=len(values))
    if count.size!=len(values) or np.any(count<=0):
        raise ValueError('Regional snapshot and registered wet support disagree')
    result=np.full(native.shape,np.nan)
    result[wet]=(values/count if extensive else values)[native[wet]]
    return result.ravel()


def _chemical_grids(run, composition_sources, stages, mineral, paths):
    source_file,source,states,_=composition_sources
    coordinates=source['native_coordinates']
    with np.load(source_file,allow_pickle=False) as initial:
        bulk=initial['bulk_m3'].ravel()
        porosity=(initial['water_m3'].ravel()/bulk)
        phases=list(initial['phase_names'])
        native=initial['native_region'] if 'native_region' in initial.files else None
    shape=tuple(source['shape_zyx']) if native is None else native.shape
    factor=source['factor']
    pv=_pv()
    for position,row in stages:
        i=row['stage_index']
        with np.load(states[position],allow_pickle=False) as field:
            grid=_cell_grid(pv,coordinates,shape,factor if native is None else 1)
            if native is not None:
                grid.cell_data['Water region ID']=native.ravel()
            def put(name,values,*,extensive=False):
                grid.cell_data[name]=values if native is None else regional_field(native,values,extensive=extensive)
            capacity=field['pore_capacity_m3']/bulk
            put('Porosity change [1]',capacity-porosity)
            put(f'{mineral} [mol per cell]',field['stock_mol'][:,phases.index(mineral)],extensive=True)
            put('Pore capacity fraction [1]',capacity)
            if 'pH' in field.files:
                put('pH',field['pH'])
                put('pe',field['native_extra'][:,0])
                name=REACTION_T if 'thermal_temperature_C' in field else 'Prescribed T [deg C]'
                put(name,field['native_extra'][:,1])
            if 'pressure_Pa' in field:
                put('Absolute liquid pressure [Pa]',field['pressure_Pa'])
                put('Solvent water [kg per cell]',field['water_kg'],extensive=True)
            if 'ideal_gas_pressure_ratio' in field:
                put('Ideal gas saturation pressure ratio [1]',field['ideal_gas_pressure_ratio'])
            if 'thermal_temperature_C' in field:
                heat_shape=tuple(map(int,field['thermal_shape_zyx'])) if 'thermal_shape_zyx' in field else tuple(source['shape_zyx'])
                heat_T=field['thermal_temperature_C'].reshape(heat_shape)
                if tuple(n*factor for n in heat_shape)!=tuple(coordinates['shape_zyx']):
                    raise ValueError('Registered thermal cells do not cover the native display domain')
                heat_grid=_cell_grid(pv,coordinates,heat_shape,factor)
                heat_grid.cell_data[SENSIBLE_T]=heat_T.ravel()
                if 'thermal_capacity_J_K' in field:
                    heat_grid.cell_data['Thermal capacity [J/K]']=field['thermal_capacity_J_K']
                _stamp_grid(heat_grid,run,row)
                heat_grid.save(paths/f'thermal-stage-{i:02d}.vti')
                if native is not None:
                    for axis in range(3):
                        heat_T=np.repeat(heat_T,factor,axis=axis)
                grid.cell_data[SENSIBLE_T]=heat_T.ravel()
            _stamp_grid(grid,run,row)
            output=paths/f'stage-{i:02d}.vti'
            grid.save(output)
            yield row, output, grid


def _render(grids,out,field,view,*,temperature_range=None):
    pv=_pv()
    count=len(grids)
    scale = max(float(np.nanmax(np.abs(g.cell_data[field]))) for _,_,g in grids) or 1.
    signed = field=='Porosity change [1]'
    clim=(-scale,scale) if signed else (0.,scale)
    cmap='coolwarm' if signed else 'viridis'
    bar_format='%.2g'
    if field in (SENSIBLE_T,REACTION_T):
        bar_format='%.1f'
        if temperature_range is None:
            values=[g.cell_data[field] for _,_,g in grids]
            lower=min(float(np.nanmin(v)) for v in values)
            upper=max(float(np.nanmax(v)) for v in values)
        else:
            lower,upper=temperature_range
        clim=(lower,upper) if upper>lower else (lower-.5,upper+.5)
        cmap='inferno'
    columns=min(4,count)
    rows=(count+columns-1)//columns
    size=(columns*520,rows*570)
    plot=pv.Plotter(off_screen=True,shape=(rows,columns),window_size=size,border=False)
    short=grids[-1][0]['time_s']<1.
    try:
        plot.set_background('white',all_renderers=True)
        for j,(row,_,grid) in enumerate(grids):
            plot.subplot(*divmod(j,columns))
            nx,ny,nz=grid.dimensions
            cut=grid if view=='minus_x' else grid.extract_subset((nx//4,nx-1,0,ny-1,0,nz-1))
            plot.add_mesh(cut,scalars=field,clim=clim,cmap=cmap,
                          show_scalar_bar=j==count-1,preference='cell',lighting=False,nan_opacity=0.,
                          scalar_bar_args={'title':field,'vertical':False,'position_x':.14,
                                           'position_y':.018,'width':.72,'fmt':bar_format,'n_labels':3})
            box=pv.Box((0,nx-1,0,ny-1,0,nz-1))
            box.transform(grid.index_to_physical_matrix,inplace=True)
            plot.add_mesh(box,style='wireframe',color='#819199',line_width=1)
            elapsed=f"{row['time_s']*1000:.2f} ms" if short else f"{row['time_s']:.3f} s"
            plot.add_text(f"Stage {row['stage_index']:02d}  |  {elapsed}",
                          position='upper_left',color='#243940',font_size=12)
            plot.add_axes()
            centre=np.array(grid.center)
            length=max(grid.bounds[2*d+1]-grid.bounds[2*d] for d in range(3))
            direction=grid.direction_matrix
            camera=direction@np.asarray(VIEWS[view])
            up=direction[:,2]
            screen_right=np.cross(up,camera)
            screen_right/=np.linalg.norm(screen_right)
            screen_up=np.cross(camera,screen_right)/np.linalg.norm(camera)
            scale_bar_mm=.5*10.**np.floor(np.log10(length))
            start=centre-.78*length*screen_up
            end=start+scale_bar_mm*screen_right
            plot.add_lines(np.array([start,end]),color='#243940',width=3)
            plot.add_point_labels([(start+end)/2+.06*length*screen_up],[f'{scale_bar_mm:g} mm'],
                                  font_size=11,text_color='#243940',shape=None,
                                  show_points=False,always_visible=True)
            plot.camera_position=(tuple(centre+length*camera),tuple(centre),tuple(up))
            plot.enable_parallel_projection()
            plot.camera.parallel_scale=1.10*length
        plot.show(screenshot=str(out),auto_close=False)
    finally:
        plot.close()
    return dict(field=field,file=out.name,color_range=clim,colormap=cmap,
                cut='none' if view=='minus_x' else 'remove first floor(nx/4) cells',
                view=view,camera_vector_xyz=camera.tolist(),camera_up_xyz=up.tolist(),
                scale_bar_mm=float(scale_bar_mm),parallel_scale_factor=1.10,display_dimensions_px=list(size),
                panel_layout=[rows,columns],stages=[row['stage_index'] for row,_,_ in grids],
                color_range_source='registered full history' if temperature_range is not None else 'rendered stages')


def _thermal_range(stages):
    bounds=[value for row in stages for value in row.get('temperature_fields',{}).values() if value is not None]
    return (min(row[0] for row in bounds),max(row[1] for row in bounds)) if bounds else None


def _trajectory(report,out,mineral):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    rows=report['stages']
    short=rows[-1]['time_s']<1.
    scale=1000. if short else 1.
    x=np.array([r['time_s']*scale for r in rows])
    figure,axes=plt.subplots(2,2,figsize=(10.0,6.1),layout='constrained')
    axes=axes.ravel()
    temps=[r['temperature_C'] for r in rows]
    axes[0].plot(x,temps,'o-',drawstyle='steps-pre',label='Stage forcing temperature',color='#a65027')
    if rows[-1].get('thermal_ledger'):
        fields=[r['thermal_ledger'] for r in rows]
        axes[0].fill_between(x,[v['temperature_min_C'] for v in fields],
                              [v['temperature_max_C'] for v in fields],color='#35788c',alpha=.2)
        axes[0].plot(x,[v['temperature_capacity_weighted_C'] for v in fields],
                     'o-',label='Capacity-weighted domain temperature',color='#24596b')
        axes[0].legend(loc='lower left',bbox_to_anchor=(0,1.015),frameon=False,fontsize=8.5)
    axes[0].set_ylabel('Temperature [°C]')
    axpv=axes[0].twinx()
    axpv.plot(x,[r['cumulative_PV'] for r in rows],'s--',color='#376770',label='Pore volumes')
    axpv.set_ylabel('Cumulative inflow [initial PV]',color='#376770')
    phi=np.array([r['model_mean_porosity'] for r in rows])
    axes[1].plot(x,phi*100,'o-',color='#356e66')
    axes[1].set_ylabel('Model pore capacity [% of bulk]')
    inventories=[{e['element']:e['total_mol'] for e in row['elements']} for row in rows]
    shared_elements=set.intersection(*(set(item) for item in inventories))
    for element in ('Ca','Na','S','Fe'):
        if element not in shared_elements:
            continue
        values=np.array([item[element]-inventories[0][element] for item in inventories])
        axes[2].plot(x,values*1e9,'o-',label=element)
    axes[2].set_ylabel('Total inventory change [nmol]')
    if axes[2].lines:
        axes[2].legend(ncols=2,frameon=False)
    stocks=[{p['phase']:p['mol'] for p in row['phases']} for row in rows]
    shared_phases=set.intersection(*(set(item) for item in stocks))
    for phase in dict.fromkeys((mineral,'Anhydrite','Pyrite','Pyrophyllite','Kaolinite')):
        if phase not in shared_phases:
            continue
        y=[item[phase] for item in stocks]
        axes[3].plot(x,np.subtract(y,y[0])*1e9,'o-',label=phase)
    axes[3].set_ylabel('Mineral stock change [nmol]')
    axes[3].legend(ncols=2,frameon=False)
    for ax in axes:
        unit='ms' if short else 's'
        ax.set_xlabel(f'Elapsed time [{unit}]')
        for row in rows:
            if row['feed'] is None and row['duration_s']>0:
                ax.axvspan((row['time_s']-row['duration_s'])*scale,row['time_s']*scale,
                           color='#617d8c',alpha=.12,zorder=0)
        ax.grid(axis='y',alpha=.2)
        ax.spines[['top','right']].set_visible(False)
    figure.savefig(out.with_suffix('.png'),dpi=210)
    figure.savefig(out.with_suffix('.pdf'))
    plt.close(figure)


def publish(store,project,source_run,*,mineral=None,stage_index=None,view='minus_x'):
    reg=WorkflowRegistry(store,project)
    doc,report,report_ref=_registered_history(reg,source_run)
    request=_figure_sources(doc,report)
    mineral=request['default_mineral'] if mineral is None else mineral
    if mineral not in request['minerals']:
        raise ValueError('选择该运行真正登记的矿相')
    if not isinstance(view,str) or view not in VIEWS:
        raise ValueError('选择已支持的视角')
    phases=f'{mineral} [mol per cell]'
    stages=list(enumerate(request['stages']))
    if stage_index is not None:
        stages=[(i,stage) for i,stage in stages if stage['stage_index']==stage_index]
        if type(stage_index) is not int or not stages:
            raise ValueError('选择该运行真正登记的数值阶段')
    elif len(stages)>10:
        stages=[stages[i] for i in np.linspace(0,len(stages)-1,10,dtype=int)]
    source_keys,composition_sources=history_composition.account(reg,source_run,report)
    source_keys[f'results/{source_run}/diagnostics/history_result.json']=report_ref['sha256']
    for position,stage in stages:
        ref,path=registered_input(reg,source_run,stage['ledger']['path'])
        archived=json.loads(path.read_bytes())
        summary=report['stages'][position]
        keys=('stage_index','time_s','feed','phases','elements','thermal_ledger','native_temperature_range_C')
        if any(archived.get(key)!=summary.get(key) for key in keys):
            raise ValueError('阶段账本与已登记历史汇总不一致')
        source_keys[f"results/{source_run}/{stage['ledger']['path']}"]=ref['sha256']
    row=store.create_run(project,scenario_id=SCENARIO,title='Event snapshots and composition trajectories',
        run_type='analysis',status='RUNNING',input_hashes=source_keys,
        parameters=dict(source_run_id=source_run,mineral=mineral,stage_index=stage_index,view=view))
    run=row['run_id']
    try:
        folder=store.run_dir(project,run)/'fields'
        composition=history_composition.write(folder,report,composition_sources)
        store.save_diagnostic(project,run,'stage_composition_index.json',composition)
        grids=list(_chemical_grids(source_run,composition_sources,stages,mineral,folder))
        specs=[]
        mineral_file='anhydrite_3d' if mineral=='Anhydrite' else 'selected_mineral_3d'
        for field,name in (('Porosity change [1]','pore_capacity_3d'),(phases,mineral_file)):
            specs.append(_render(grids,folder/(name+'.png'),field,view))
        heat_grids=[]
        if report.get('spatial_heat'):
            heat_grids=[(stage,path,_pv().read(path)) for stage,_,grid in grids if SENSIBLE_T in grid.cell_data
                        for path in (folder/f'thermal-stage-{stage["stage_index"]:02d}.vti',)]
            reaction_grids=[item for item in grids if REACTION_T in item[2].cell_data]
            temperature_range=_thermal_range(request['stages'])
            for data,name,field in (
                (heat_grids,'temperature_3d.png',SENSIBLE_T),
                (reaction_grids,'reaction_temperature_3d.png',REACTION_T),
            ):
                if data:
                    specs.append(_render(data,folder/name,field,view,
                                         temperature_range=temperature_range))
        _trajectory(report,folder/'history_trajectory',mineral)
        artifacts=[store._describe_artifact(project,run,p,'rendered_field') for p in sorted(folder.iterdir())]
        store._commit_artifacts(project,run,artifacts)
        scene=dict(run=run,source_run=source_run,actual_chemistry_shape_zyx=grids[0][2].dimensions[::-1],
                   association='cell',stages=[{k:r[k] for k in ('stage','stage_index','time_s','temperature_C')} for r in report['stages']],
                   renders=specs,coordinates='registered sample XYZ axes, mm',
                   native_coordinates=composition_sources[1]['native_coordinates'],view=view,
                   mineral=mineral,stage_sources=[stage for _,stage in stages],
                   composition_index='diagnostics/stage_composition_index.json',
                   composition_stage_count=len(composition['stages']),
                   rendered_stage_indices=[r['stage_index'] for r,_,_ in grids],
                   interpretation=('Computed sensible-heat and reaction temperatures on the registered chemical mesh.'
                       if report.get('spatial_heat') else 'Porosity is chemical capacity on the fixed chemistry mesh. The temperature field is prescribed.'))
        scene['actual_chemistry_shape_zyx']=[n-1 for n in scene['actual_chemistry_shape_zyx']]
        if heat_grids:
            scene['actual_thermal_shape_zyx']=[n-1 for n in heat_grids[0][2].dimensions[::-1]]
            scene['thermal_files']=[f'fields/{path.name}' for _,path,_ in heat_grids]
        if report.get('regional_scope'):
            scene['native_display_shape_zyx']=scene.pop('actual_chemistry_shape_zyx')
            scene['independent_chemistry_regions']=report['regional_scope']['reactors']
            scene['interpretation']='One chemistry value per independent wet region, displayed on the native wet support. Extensive phase amounts are distributed conservatively over that region’s wet voxels.'
            if report.get('spatial_heat'):
                scene['interpretation']+=' The separate thermal VTI covers the domain at the saved coarse resolution.'
            else:
                scene['interpretation']+=' Dry chemistry cells are masked.'
        store.save_diagnostic(project,run,'event_scene.json',scene)
        store.update_run(project,run,status='COMPLETED',scientific_validity={'state':'DIAGNOSTIC_ONLY'})
        return scene
    except Exception as error:
        store.update_run(project,run,status='FAILED',error=str(error))
        raise
