"""Reopen independently audited CT sealed research fields on the chemical grid."""
from functools import lru_cache
import json
import math

import numpy as np

from geochemistry.field_io import parse_vti
from project_results.store import sha256_file
from project_results.workflow import local_file

MODELS={'D0':'D0 · 单水体基线','D1':'D1 · CT 直接连通','D2':'D2 · CT 与微孔有限交换'}
ELEMENTS=('S','Sr','Ca','Si','Al','Fe')


R4_PREFIX = 'r4_d0_projected_25c'


def _r4_endpoint(case, path, project):
    report_path = local_file(case, path)
    folder = report_path.parent
    config_path = local_file(folder, 'configuration.json')
    audit_path = local_file(folder, 'independent_audit.json')
    result_path = local_file(folder, 'result.json')
    report, config, audit, result = (
        json.loads(p.read_bytes()) for p in (report_path, config_path, audit_path, result_path))
    if ((config.get('sample'), config.get('phase_profile'), config.get('representation'),
         config.get('scheme'), config.get('full_grid'))
            != (project, 'brothers_r4_e19', 'D0', 'sdirk2', True)
            or config['region_ids'] != list(range(25**3)) or report['cells'] != 25**3):
        raise ValueError('封闭检查点的项目、相集或全域网格不相容')
    if (audit['source_configuration_sha256'] != sha256_file(config_path)
            or audit['source_result_sha256'] != sha256_file(result_path)
            or report['latest']['audit_sha256'] != sha256_file(audit_path)):
        raise ValueError('封闭检查点的独立审计指纹已变化')
    for raw, check in reversed(list(zip(result['records'], audit['records'], strict=True))):
        if raw['status'] == 'REFINEMENT_ACCEPTED' and check.get('refinement') is True:
            break
    else:
        raise ValueError('封闭结果缺少独立审核的接受阶段')
    latest = report['latest']
    endpoint = check['endpoint_s']
    fine = raw['trajectories'][-1]
    expected = (fine['native'], fine['native_sha256'], fine['ledger'], fine['ledger_sha256'])
    if (report['start_geological_s'] != config['geological_anchor_s']
            or tuple(latest[key] for key in ('native', 'native_sha256', 'sr', 'sr_sha256')) != expected
            or latest['endpoint_s'] != endpoint or not math.isfinite(endpoint)
            or not endpoint > 5.*31557600.
            or report['sealed_since_five_year_B_s'] != endpoint - 5.*31557600.):
        raise ValueError('封闭三维场的物理时钟或精化检查点不相容')
    volume = local_file(folder, report['vti'])
    run_suffix = folder.name.removeprefix(R4_PREFIX).replace('_','-')
    row = dict(id='R4-D0'+run_suffix, title='R4-E19 · D0 全域 SDIRK2',
               seconds=report['sealed_since_five_year_B_s'],
               increment_origin_s=report['start_geological_s']-5.*31557600.,
               temperature_C=report['temperature_C'], archive_only=True)
    return row, volume, report


def _r4_archives(case, project):
    if case is None:
        return []
    archives = []
    for path in sorted(case.glob(R4_PREFIX+'*/endpoint_readout.json')):
        try:
            archives.append(_r4_endpoint(case, path, project))
        except (KeyError, TypeError, ValueError, OSError):
            continue
    return sorted(archives, key=lambda entry: entry[0]['seconds'])


@lru_cache(maxsize=3)
def _r4_fields(path, digest):
    if sha256_file(path) != digest:
        raise ValueError('封闭三维场指纹已变化')
    volume = parse_vti(path, association='CellData')
    header = volume['header']
    shape = tuple(reversed(header['shape_xyz']))
    spacing = header['spacing']
    if (shape != (25, 25, 25) or len(spacing) != 3 or not math.isfinite(spacing[0])
            or spacing[0] <= 0. or any(component != spacing[0] for component in spacing)):
        raise ValueError('封闭三维场的网格或尺度不相容')
    fields = {}
    for name, content in volume['arrays'].items():
        field = np.asarray(content['values']).reshape(shape)
        if not np.all(np.isfinite(field)):
            raise ValueError(f'封闭三维场包含非有限数值：{name}')
        field.setflags(write=False)
        fields[name] = field
    return fields, spacing[0]


def metadata(case, project, *, r4_case=None):
    if project != 'Example-CT':
        return []
    archive = case/'Example_day_postB_ct_regions_01'
    original = [dict(id=key, title=label, seconds=5184000.) for key,label in MODELS.items()
                if (archive/f'{key}_fields.npz').is_file() and (archive/'workbench_views.json').is_file()]
    return original+[item[0] for item in _r4_archives(r4_case, project)]


def read(case, project, model, *, r4_case=None):
    if project == 'Example-CT' and isinstance(model,str) and model.startswith('R4-D0'):
        archived = next(((p, r) for row,p,r in _r4_archives(r4_case, project) if row['id']==model), None)
        if archived is None:
            raise ValueError('请选择已登记且独立审核的 R4-E19 封闭结果')
        path, report = archived
        digest = report['vti_sha256']
        if sha256_file(path) != digest:
            raise ValueError('封闭三维场指纹已变化')
        fields, spacing = _r4_fields(path, digest)
        if list(fields) != report['fields']:
            raise ValueError('封闭三维场的变量与登记不一致')
        return fields, spacing
    if model not in {entry['id'] for entry in metadata(case,project)}:
        raise ValueError('请选择已登记的 CT 连通研究结果')
    base=local_file(case,'Example_day_postB_ct_regions_01/workbench_views.json')
    digests=json.loads(base.read_bytes())['sha256']
    archive=base.parent
    names=['comparison.json',f'{model}_fields.npz']
    record,fields=[local_file(archive,name) for name in names]
    for name,path in zip(names,(record,fields),strict=True):
        if sha256_file(path)!=digests[name]:
            raise ValueError('CT 连通研究结果归档指纹已变化')
    summary=json.loads(record.read_bytes())
    if summary['active_models'][model]['status']!='INDEPENDENTLY_AUDITED':
        raise ValueError('CT 连通研究结果需要独立库存审核')
    with np.load(fields,allow_pickle=False) as source:
        selected=stage_fields(source,summary['phases'])
    spatial=local_file(case,'Example_day_postB_analysis_01/spatial_sources.npz')
    with np.load(spatial,allow_pickle=False) as source:
        spacing=float(source['zyx_spacing_m'][0])
    return selected,spacing


def stage_fields(source,phases):
    selected={name:source[name] for name in ('pH','pe','pressure_Pa','porosity','gas_saturation')}
    for i,name in enumerate(ELEMENTS):
        selected[f'dissolved_delta_mol/{name}']=source['dissolved_delta_mol'][...,i]
    for i,name in enumerate(phases):
        selected[f'mineral_delta_mol/{name}']=source['mineral_delta_mol'][...,i]
    selected['rock_Sr_delta_mol']=source['rock_Sr_delta_mol']
    return selected
