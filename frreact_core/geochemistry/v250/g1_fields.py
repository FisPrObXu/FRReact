"""Build stage field exports and audit passive Sr sidecars."""
import base64
import json
from pathlib import Path
from project_results.locations import recorded_path
import struct
import xml.etree.ElementTree as ET

import numpy as np

from project_results.store import sha256_file
from project_results.workflow import local_file
from .phase_database import THERMODDEM, aliases


def passive_fields(native, stage, shape):
    ledger = stage['connected'].get('passive_rock_sr')
    if ledger is None:
        return {}, None
    fields = {key:np.zeros(int(np.prod(shape))) for key in ('dissolved','remaining','locked','other')}
    cursor = 0
    out = 0.
    for shard in stage['shards']:
        member = shard['rock_sr_tracer']
        a,b = shard['span']
        file = local_file(native,member['archive'])
        if a!=cursor or sha256_file(file)!=member['sha256']:
            raise ValueError('Sr sidecar cell range or checksum changed')
        with np.load(file,allow_pickle=False) as data:
            for key,value in fields.items():
                owned = data[key]
                if owned.shape!=(b-a,) or np.any(~np.isfinite(owned)|(owned<0)):
                    raise ValueError('Invalid passive Sr amount')
                value[a:b] = owned
            out += float(data['cumulative_out'])
        cursor = b
    if cursor!=int(np.prod(shape)):
        raise ValueError('Passive Sr checkpoint has incomplete volume coverage')
    totals = dict(zip(('dissolved_mol','remaining_active_host_mol','inaccessible_feldspar_mol',
                     'retained_other_mol'),(float(v.sum()) for v in fields.values()),strict=True))
    totals['cumulative_out_mol'] = out
    names = list(totals)
    np.testing.assert_allclose(list(totals.values()),[ledger[key] for key in names],rtol=2e-11,atol=1e-21)
    totals['closure_mol'] = sum(totals.values())-ledger['initial_rock_sr_mol']
    if abs(totals['closure_mol'])>2e-9*ledger['initial_rock_sr_mol']+1e-19:
        raise ValueError('Passive Sr sidecars do not close the original finite rock inventory')
    return {f'rock_sr_{key}_mol':v.reshape(shape) for key,v in fields.items()},totals


def read_fields(native, stage, source, config, *, grid_path=None):
    shape = tuple(config['transport_shape'])
    grid = recorded_path(config['grid_path']) if grid_path is None else grid_path
    with np.load(grid,allow_pickle=False) as packed:
        spacing = float(np.cbrt(packed['bulk_m3'].mean()))
        phase_names = tuple(aliases(THERMODDEM,packed['phase_names']).values())
    element_names = ('H','O','charge_eq',*config['components'][4:])
    with np.load(source,allow_pickle=False) as data:
        fields = {key:data[key] for key in ('pH','pe','pressure_Pa','porosity','gas_saturation','water_kg')}
        fields.update({key:data[key] for key in data.files if key.startswith('inlet_')})
        for key,labels,short in (('minerals_mol',phase_names,'mineral'),('dissolved_element_mol',element_names,'aqueous')):
            fields.update({f'{short}_{name}_mol':data[key][...,i] for i,name in enumerate(labels)})
    tracer,ledger = passive_fields(native,stage,shape)
    return fields|tracer,spacing,ledger


def write_vti(path, fields, spacing):
    """Write an ImageData cell volume with x varying fastest."""
    active='pH' if 'pH' in fields else next(iter(fields))
    nz,ny,nx = fields[active].shape
    extent = f'0 {nx} 0 {ny} 0 {nz}'
    vtk = ET.Element('VTKFile',type='ImageData',version='0.1',byte_order='LittleEndian')
    image = ET.SubElement(vtk,'ImageData',WholeExtent=extent,Origin='0 0 0',
                          Spacing=' '.join([str(spacing)]*3))
    cell = ET.SubElement(ET.SubElement(image,'Piece',Extent=extent),'CellData',Scalars=active)
    for name,arr in fields.items():
        if arr.shape!=(nz,ny,nx) or not np.all(np.isfinite(arr)):
            raise ValueError(f'Invalid stage volume {name}')
        payload = np.asarray(arr,dtype='<f8').tobytes(order='C')
        item = ET.SubElement(cell,'DataArray',type='Float64',Name=name,format='binary')
        item.text = base64.b64encode(struct.pack('<I',len(payload))+payload).decode('ascii')
    ET.ElementTree(vtk).write(path,encoding='utf-8',xml_declaration=True)


def export_stage(native, stage, source, output, config):
    fields,spacing,ledger = read_fields(native,stage,source,config)
    write_vti(output,fields,spacing)
    return ledger
