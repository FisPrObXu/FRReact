"""Export a replayable CT, attenuation-class and pore-component scene."""
from colorsys import hsv_to_rgb
import json
import os
import sys

import numpy as np
from scipy import ndimage

from geochemistry.v200.simulation import registered_input
from geochemistry.v200.structure import load_layer
from project_results.label_layers import json_label, valid_label_key
from project_results.workflow import WorkflowRegistry, local_file

SCENARIO = 'v250_native_structure'
SCENE_FILE = 'diagnostics/native_scene.json'
DEFAULT_VIEW = (-1.7, -1.35, 1.15)
PALETTE = ('#58bbbe', '#81878f', '#e4a652', '#884e72', '#668594')


def options(store, project):
    reg = WorkflowRegistry(store, project)
    _, mask = load_layer(reg, 'roi')
    _, phase = load_layer(reg, 'phase')
    ids, counts = np.unique(phase[mask != 0], return_counts=True)
    colours = class_colors(ids)
    runs = [dict(id=r['run_id'], title=r['title']) for r in store.list_runs(project, verify_dependencies=False)
            if r.get('scenario_id') == SCENARIO and r.get('status') == 'COMPLETED']
    return dict(project=project, identifiers=reg.receipt.get('identifiers'),
                coordinates=reg.coordinates(), runs=runs,
                classes=[dict(id=json_label(code), count=int(n), color=colours[str(code)]) for code, n in zip(ids, counts, strict=True)])


def _layer_name(value):
    return f'Attenuation class {value}'


def class_colors(available):
    """Key colours by the entire observed set so hiding a class never recolours the others."""
    colours = {}
    for i, code in enumerate(sorted(map(int, available))):
        if i < len(PALETTE):
            colour = PALETTE[i]
        else:
            rgb = hsv_to_rgb((i * .61803398875) % 1., .56, .77)
            colour = '#' + ''.join(f'{round(v*255):02x}' for v in rgb)
        colours[str(code)] = colour
    return colours


def _render_settings(selected, available):
    ids = selected.get('class_ids', [])
    cut = selected.get('cut_x_fraction', 0.)
    op = selected.get('class_opacity', .42)
    view = selected.get('view', 'minus_x')
    known = {str(int(code)) for code in available}
    if (not isinstance(ids, list) or any(not valid_label_key(str(i)) or str(i) not in known for i in ids)
            or len(set(map(str, ids))) != len(ids)):
        raise ValueError('Choose distinct attenuation classes present in this ROI')
    ids = [json_label(i) for i in ids]
    if (type(cut) not in (int, float) or not 0 <= cut <= .9
            or type(op) not in (int, float) or not .05 <= op <= 1
            or view not in ('oblique', 'minus_x')):
        raise ValueError('Choose a valid cut, surface opacity and camera')
    colours = class_colors(available)
    return dict(class_ids=ids, cut_x_fraction=cut, class_opacity=op, view=view,
                camera_vector_xyz=DEFAULT_VIEW if view == 'oblique' else (-1., 0., 0.),
                up_xyz=(0., 0., 1.), ct_colormap='gray', dimensions_px=(1920, 960),
                class_colors={str(i):colours[str(i)] for i in ids},
                component_colors={'largest': '#158aa0', 'others': '#96bdc4'},
                level=.5, display_stride=1, mesh_decimation=0, mesh_smoothing=0)


def _components(pore):
    labels, _ = ndimage.label(pore, structure=ndimage.generate_binary_structure(3, 1))
    counts = np.bincount(labels.ravel())
    counts[0] = 0
    largest = int(np.argmax(counts))
    axes = {}
    for dim, axis in enumerate('zyx'):
        a = np.unique(np.take(labels, 0, axis=dim))
        b = np.unique(np.take(labels, -1, axis=dim))
        span = np.intersect1d(a, b)
        span = span[span > 0]
        axes[axis] = dict(spanning_components=len(span), spanning_voxels=int(counts[span].sum()))
    return labels, dict(adjacency=6, pore_voxels=int(counts.sum()),
                        components=len(counts)-1, largest_label=largest if counts[largest] else None,
                        largest_voxels=int(counts[largest]), spanning=axes)


def _pv():
    if os.name=='nt':
        os.environ.setdefault('VTK_DEFAULT_OPENGL_WINDOW', 'vtkWin32OpenGLRenderWindow')
    elif sys.platform.startswith('linux') and not os.environ.get('DISPLAY'):
        os.environ.setdefault('VTK_DEFAULT_OPENGL_WINDOW', 'vtkEGLRenderWindow')
        os.environ.setdefault('EGL_PLATFORM', 'surfaceless')
        os.environ.setdefault('LIBGL_ALWAYS_SOFTWARE', 'true')
    import pyvista as pv
    return pv


def _surface(pv, values, origin, spacing):
    # Samples are voxel centres with a 1-voxel exterior pad. The 0.5 crossing
    # closes at the voxel face and retains the full native sampling.
    pad = np.pad(values, 1).astype('u1')
    mesh = pv.ImageData(dimensions=pad.shape[::-1], spacing=spacing,
                        origin=np.asarray(origin)-spacing)
    mesh.point_data['mask'] = pad.ravel()
    return mesh.contour([.5], scalars='mask', method='flying_edges')


def _render(grid, scene, output):
    if scene.get('layout_revision') in (2, 3, 4):
        return _render_three(grid, scene, output)
    return _render_original(grid, scene, output)


def _render_three(grid, scene, output):
    pv = _pv()
    cfg = scene['display']
    nz, ny, nx = shape = tuple(scene['coordinates']['shape_zyx'])
    cut = min(nx-1, int(nx*cfg['cut_x_fraction']))
    spacing = np.asarray(grid.spacing)
    origin = np.asarray(grid.origin)
    shifted = origin + np.array([cut,0,0])*spacing
    centre = origin + .5*spacing*np.array([nx,ny,nz])
    length = max(spacing*np.array([nx,ny,nz]))
    vector=np.asarray(cfg['camera_vector_xyz'])
    right=np.cross(-vector,cfg['up_xyz'])
    right/=np.linalg.norm(right)
    view_up=np.cross(vector,right)
    view_up/=np.linalg.norm(view_up)
    frame = pv.Box(bounds=grid.bounds)
    plot = pv.Plotter(shape=(1,3), window_size=cfg['dimensions_px'], off_screen=True,
                      border=False, lighting='light kit')
    camera=(tuple(centre+length*vector),tuple(centre),cfg['up_xyz'])
    try:
        plot.set_background('#fbfcfd',all_renderers=True)
        plot.subplot(0,0)
        ct = grid.extract_subset((cut,nx,0,ny,0,nz)).cell_data_to_point_data()
        plot.add_volume(ct,scalars='CT gray',cmap=cfg['ct_colormap'],clim=scene['gray_display_range'],
                        opacity=[0.,.02,.04,.10,.20,.37,.6],shade=True,show_scalar_bar=False)
        labels=grid.cell_data['Pore component ID'].reshape(shape)[...,cut:]
        largest=scene['pore']['largest_label']
        if largest is not None:
            plot.subplot(0,1)
            colours=cfg['component_colors']
            for mask,color,opacity in ((labels==largest,colours['largest'],.85),
                                       ((labels>0)&(labels!=largest),colours['others'],.45)):
                if mask.any():
                    plot.add_mesh(_surface(pv,mask,shifted+.5*spacing,spacing),color=color,opacity=opacity)
            plot.add_text('Dark: largest   Light: other clusters',position='lower_right',
                          font_size=11,color='#27434e')
        plot.subplot(0,2)
        phase=grid.cell_data['Attenuation class'].reshape(shape)[...,cut:]
        envelope=grid.cell_data['ROI mask'].reshape(shape)[...,cut:]!=0
        for k,code in enumerate(cfg['class_ids']):
            mask=(phase==int(code))&envelope
            colour=cfg['class_colors'][str(code)]
            if mask.any():
                plot.add_mesh(_surface(pv,mask,shifted+.5*spacing,spacing),
                              color=colour,opacity=cfg['class_opacity'],specular=.15)
            if scene.get('layout_revision') != 4:
                plot.add_text(f'Class {code}',position=(14+k*87,30),font_size=12,color=colour)
            elif len(cfg['class_ids']) <= 16:
                plot.add_text(str(code),position=(14+(k%8)*89,30+(k//8)*21),font_size=12,color=colour)
        if scene.get('layout_revision') == 4 and len(cfg['class_ids']) > 16:
            plot.add_text(f"{len(cfg['class_ids'])} selected classes",
                          position='lower_left',font_size=11,color='#27434e')
        bar = .5 if length>=2. else round(length/4,2)
        if bar<=0:
            bar=length/4
        for panel,title in enumerate(('A   Native CT','B   Pore candidates','C   Attenuation classes')):
            plot.subplot(0,panel)
            if scene.get('layout_revision') == 2:
                plot.enable_depth_peeling()
            plot.add_text(title,position='upper_left',font_size=18,color='#193345')
            plot.add_mesh(frame,style='wireframe',color='#899aa4',line_width=1)
            corner=np.array([origin[0],origin[1],origin[2]])
            plot.add_mesh(pv.Line(corner,corner+np.array([0,0,.30*length])),color='#b94837',line_width=4)
            start=centre-.72*length*view_up+.25*length*right
            end=start+right*bar
            plot.add_mesh(pv.Line(start,end),color='#28384b',line_width=4)
            plot.add_point_labels([(start+end)/2+.07*length*view_up],[f'{bar:g} mm'],
                                  font_size=13,always_visible=True,show_points=False)
            plot.add_axes(xlabel='X',ylabel='Y',zlabel='Z')
            plot.camera_position=camera
            plot.enable_parallel_projection()
            plot.camera.parallel_scale=.9*length
        plot.show(screenshot=str(output),auto_close=False)
    finally:
        plot.close()


def _render_original(grid, scene, output):
    pv = _pv()
    cfg = scene['display']
    nz, ny, nx = scene['coordinates']['shape_zyx']
    shape = (nz, ny, nx)
    cut = min(nx-1, int(nx*cfg['cut_x_fraction']))
    spacing = np.asarray(grid.spacing)
    origin = np.asarray(grid.origin)
    face_x = origin[0] + cut*spacing[0]
    centre = origin + .5*spacing*np.array([nx, ny, nz])
    length = max(spacing*np.array([nx, ny, nz]))
    camera = (tuple(centre+length*np.asarray(cfg['camera_vector_xyz'])),
              tuple(centre), cfg['up_xyz'])
    frame = pv.Box(bounds=grid.bounds)
    plot = pv.Plotter(shape=(1, 2), window_size=cfg['dimensions_px'], off_screen=True,
                      border=False, lighting='light kit')
    try:
        plot.set_background('white', all_renderers=True)
        plot.subplot(0, 0)
        ct = grid.extract_subset((cut, nx, 0, ny, 0, nz)).cell_data_to_point_data()
        plot.add_volume(ct, scalars='CT gray', cmap=cfg['ct_colormap'], clim=scene['gray_display_range'],
                        opacity=[0., .02, .04, .10, .20, .37, .6], shade=True, show_scalar_bar=False)
        plot.add_text('A   Native CT attenuation', color='#213248', font_size=17, position='upper_left')
        plot.subplot(0, 1)
        plot.enable_depth_peeling()
        labels = grid.cell_data['Pore component ID'].reshape(shape)
        largest = scene['pore']['largest_label']
        layers = []
        if largest is not None:
            colours = cfg['component_colors']
            layers.extend([('Largest pore candidate', labels == largest, colours['largest'], 1.),
                           ('Other pore candidates', (labels > 0) & (labels != largest), colours['others'], .25)])
        phases = grid.cell_data['Attenuation class'].reshape(shape)
        envelope = grid.cell_data['ROI mask'].reshape(shape) != 0
        for code in cfg['class_ids']:
            layers.append((_layer_name(code), (phases == int(code)) & envelope,
                           cfg['class_colors'][str(code)], cfg['class_opacity']))
        for name, mask, colour, opacity in layers:
            if not mask[..., cut:].any():
                continue
            mesh = _surface(pv, mask[..., cut:], (face_x+.5*spacing[0],
                            origin[1]+.5*spacing[1], origin[2]+.5*spacing[2]), spacing)
            plot.add_mesh(mesh, color=colour, opacity=opacity, show_scalar_bar=False,
                          specular=.18, label=name)
        plot.add_text('B   Pore candidates and selected classes', color='#213248',
                      font_size=17, position='upper_left')
        if layers:
            plot.add_legend(bcolor='white', face='rectangle', loc='lower right', size=(.34, .16))
        for panel in (0, 1):
            plot.subplot(0, panel)
            plot.add_mesh(frame, style='wireframe', color='#829099', line_width=1)
            direction = pv.Line((origin[0], origin[1], origin[2]),
                                (origin[0], origin[1], origin[2]+.27*length))
            plot.add_mesh(direction, color='#ba4e3b', line_width=4)
            plot.add_point_labels([direction.points[0]], ['-X ROI side'], font_size=12,
                                  text_color='#a34030', always_visible=True, show_points=False)
            bar_length = min(1., round(length/4, 2))
            start = centre + np.array([-.3, -.22, -.66])*length
            end = start + np.array([0., bar_length, 0.])
            plot.add_mesh(pv.Line(start, end), color='#28384b', line_width=3)
            plot.add_point_labels([(start+end)/2], [f'{bar_length:g} mm'], font_size=13,
                                  always_visible=True, show_points=False)
            plot.add_axes(xlabel='X', ylabel='Y', zlabel='Z')
            plot.camera_position = camera
            plot.enable_parallel_projection()
            plot.camera.parallel_scale = .84*length
        plot.show(screenshot=str(output), auto_close=False)
    finally:
        plot.close()


def _review(reg, gray, scene, store, project, run, sem_artifact):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    sem_row = None
    if sem_artifact:
        from geochemistry.v200.sem_evidence import catalogue
        catalog, paths = catalogue(store, project)
        sem_row = next((row for row in catalog['images'] if row['artifact_id'] == sem_artifact), None)
        if sem_row is None:
            raise ValueError('Choose a project-owned SEM observation')
    coords = scene['coordinates']
    source = scene['source_bounds_zyx']
    nz, ny, nx = gray.shape
    dz, dy, dx = np.asarray(coords['spacing'][::-1])*1e3
    panels = 3 if sem_row else 2
    fig, ax = plt.subplots(1, panels, figsize=(4.8*panels, 5.25), layout='constrained')
    g0, g1 = scene['gray_display_range']
    ax[0].imshow(gray[..., 0], cmap='gray', origin='lower', vmin=g0, vmax=g1,
                 extent=(0, ny*dy, 0, nz*dz))
    title = f'Crop x = 0 / source x = {source[2][0]}' if source else 'Crop x = 0'
    ax[0].set(title='A   Low-X crop face candidate\n'+title,
              xlabel='local Y [mm] (view toward +X)', ylabel='local +Z [mm]')
    ax[0].invert_xaxis()
    ax[1].imshow(gray[nz//2], cmap='gray', origin='lower', vmin=g0, vmax=g1,
                 extent=(0, nx*dx, 0, ny*dy))
    ax[1].axvline(.5*dx, color='#e74732', linewidth=2)
    ax[1].annotate('Viewing toward +X', xy=(.53*nx*dx,.45*ny*dy), xytext=(.12*nx*dx,.45*ny*dy),
                   color='white', arrowprops=dict(arrowstyle='->', color='white'))
    ax[1].set(title=f'B   Mid-ROI XY section, z = {nz//2}', xlabel='local +X [mm]', ylabel='local +Y [mm]')
    if sem_row:
        ax[2].imshow(plt.imread(paths[sem_artifact]))
        ax[2].set_title('C   SEM/EDS display composite\nRegistration pending')
        ax[2].set_axis_off()
    fig.suptitle('ROI geometry and SEM viewing-side review', fontsize=15)
    try:
        out = store.run_dir(project, run) / 'fields/face_review.png'
        fig.savefig(out, dpi=180)
    finally:
        plt.close(fig)
    return out, sem_row


def create(store, project, selected):
    reg = WorkflowRegistry(store, project)
    inputs = {name: load_layer(reg, name) for name in ('ct','roi','phase','pore_candidate')}
    gray, mask, phases, pore = (inputs[name][1] for name in inputs)
    valid = mask != 0
    unique, counts = np.unique(phases[valid], return_counts=True)
    cfg = _render_settings(selected, unique)
    cfg['dimensions_px'] = (2250,850)
    labels, connectivity = _components(valid & (pore != 0))
    coords = reg.coordinates()
    spacing = np.asarray(coords['spacing'])*1e3
    # The imported origin describes the centre of cell [0,0,0]. VTK image
    # point coordinates lie on the bounding grid when values are cell data.
    origin = np.asarray(coords['origin'])*1e3 - spacing/2
    if not valid.any():
        raise ValueError('The imported ROI mask contains no cells')
    source_bounds = ((reg.receipt.get('identifiers') or {}).get('source_index') or {}).get('bbox_zyx_half_open')
    if not source_bounds:
        package = reg.root / reg.receipt['a_package_root']
        if (package/'roi.json').is_file():
            roi = json.loads(local_file(package, 'roi.json').read_bytes())
            source_bounds = roi.get('bbox_zyx_half_open')
    row = store.create_run(project, scenario_id=SCENARIO, title='Native CT and pore connectivity',
                           run_type='analysis', status='RUNNING', parameters={'display':cfg},
                           input_hashes={ref['path']: ref['sha256'] for ref, _ in inputs.values()})
    run = row['run_id']
    try:
        pv = _pv()
        grid = pv.ImageData(dimensions=tuple(i+1 for i in reg.shape[::-1]), spacing=spacing, origin=origin)
        for key, data in (('CT gray', gray), ('ROI mask', mask), ('Attenuation class', phases),
                          ('Pore candidate', pore), ('Pore component ID', labels)):
            grid.cell_data[key] = data.ravel()
        grid.field_data['unit'] = ['mm']
        grid.field_data['frame'] = ['imported local XYZ axes']
        samples = gray[valid]
        histogram = np.bincount(samples, minlength=65536).cumsum()
        gray_range = [int(np.searchsorted(histogram, fraction*len(samples))) for fraction in (.02,.995)]
        if gray_range[0] == gray_range[1]:
            gray_range[1] += 1
        cell_v = float(spacing.prod())
        colours = class_colors(unique)
        classes = [dict(class_id=json_label(code), color=colours[str(code)], voxels=int(n), fraction=float(n/counts.sum()),
                        volume_mm3=float(n*cell_v)) for code, n in zip(unique, counts, strict=True)]
        scene = dict(schema='frlbm-native-ct-scene/1', layout_revision=4, project=project, run=run, package=reg.package,
                     coordinates=coords, source_bounds_zyx=source_bounds, display=cfg,
                     gray_display_range=gray_range, classes=classes, pore=connectivity,
                     cell_volume_mm3=cell_v, roi_volume_mm3=float(counts.sum()*cell_v),
                     candidate_face=dict(local_x=0, source_x=source_bounds[2][0] if source_bounds else None,
                                         physical_surface_confirmed=False, axis='x', viewing_direction='+x',
                                         display_zy_axes=['+Z up', '+Y left'],
                                         user_confirmation=None),
                     vti_coordinate_frame='axis-aligned in imported ROI coordinates, mm',
                     vti_association='cell', source_artifacts=[ref for ref, _ in inputs.values()],
                     surface_basis='binary 0.5 isosurface with exterior pad; pore connectivity counts are voxel-face based')
        fields = store.run_dir(project, run) / 'fields'
        vti = fields / 'native_ct.vti'
        grid.save(vti)
        review, sem = _review(reg, gray, scene, store, project, run, selected.get('sem_artifact'))
        if sem is not None:
            scene['sem_source'] = sem
        image = fields / 'native_structure.png'
        _render(grid, scene, image)
        store._commit_artifacts(project, run, [store._describe_artifact(project, run, p, 'field')
                                               for p in (vti, image, review)])
        store.save_table(project, run, 'classes.csv', classes)
        store.save_diagnostic(project, run, 'native_scene.json', scene)
        store.update_run(project, run, status='COMPLETED',
                         scientific_validity={'state':'CT_STRUCTURE', 'physical_sem_registration':False})
        return scene
    except Exception as error:
        store.update_run(project, run, status='FAILED', error=str(error))
        raise


def read(store, project, run):
    reg = WorkflowRegistry(store, project)
    record = reg.run(run)
    if record['scenario_id'] != SCENARIO or record['status'] != 'COMPLETED':
        raise ValueError('Choose a completed native CT scene')
    _, path = registered_input(reg, run, SCENE_FILE)
    return dict(scene=json.loads(path.read_bytes()), artifacts=record['artifacts'])


def replay(store, project, run):
    reg = WorkflowRegistry(store, project)
    scene = read(store, project, run)['scene']
    _, vti = registered_input(reg, run, 'fields/native_ct.vti')
    _, original = registered_input(reg, run, 'fields/native_structure.png')
    pv = _pv()
    from tempfile import TemporaryDirectory
    from pathlib import Path
    from PIL import Image

    with TemporaryDirectory() as temp:
        target = Path(temp) / 'replay.png'
        _render(pv.read(vti), scene, target)
        with Image.open(original) as a, Image.open(target) as b:
            rms = float(np.sqrt(np.mean((np.asarray(a,dtype=float)-np.asarray(b,dtype=float))**2)))
    return dict(run=run, replay_rms_pixel=rms)
