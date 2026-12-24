"""Test candidate endpoints against declared independent measurements on the same ROI."""
import hashlib
import json
import math

from geochemistry.v200.simulation import registered_input
from geochemistry.v200.structure import LAYERS
from project_results.store import sha256_file

SCHEMA = 'frlbm.endpoint-observations/1'
METRICS = {
    'phase_dry_mass_fraction': ('phases', 'phase', 'dry_mass_fraction', '1', 1.),
    'solid_element_mg_per_kg_dry': ('elements', 'element', 'solid_mg_per_kg_dry', 'mg/kg dry', 1e6),
}


def contract(registry, ct_extent):
    supports = [row['support'] for row in ct_extent]
    if len(supports) != 2 or supports[0] != supports[1] or 'unavailable' in supports[0]:
        return None
    native = supports[0]
    receipt_sha = sha256_file(registry.receipt_path)
    mask = next(row for row in registry.inputs() if row['name']==LAYERS['roi'])
    required = {'input/import_receipt.json': receipt_sha, mask['path']: native['roi_sha256']}
    for run in {row['grid'] for row in ct_extent}:
        frozen = registry.store.read_manifest(registry.project_id, run).get('input_hashes', {})
        if any(frozen.get(path)!=digest for path, digest in required.items()):
            return None
    return dict(
        schema=SCHEMA,
        support=dict(project=registry.project_id, roi=registry.receipt['identifiers']['roi_id'],
                     import_receipt_sha256=receipt_sha,
                     roi_mask_sha256=native['roi_sha256'], bounds_zyx=native['bounds_zyx']),
        measurements=[],
    )


def _terminal_ledger(registry, result):
    endpoint = result['stages'][-1]
    relative = f"fields/stage-{endpoint['stage_index']:02d}/ledger.json"
    record, path = registered_input(registry, result['run'], relative)
    ledger = json.loads(path.read_bytes())
    if any(ledger[key] != endpoint[key] for key in ('stage_index', 'time_s', 'phases', 'elements')):
        raise ValueError('末态账本与历史汇总不一致')
    return ledger, dict(run=result['run'], path=relative, sha256=record['sha256'],
                        artifact_id=record['artifact_id'], time_s=ledger['time_s'])


def _valid_number(value, minimum, maximum):
    return type(value) in (int, float) and minimum <= value <= maximum and math.isfinite(value)


def _measurements(document, expected):
    if expected is None:
        raise ValueError('两条历史须有同一个已核验的原生观测域')
    if (not isinstance(document, dict) or set(document) != set(expected)
            or document.get('schema') != SCHEMA or document.get('support') != expected['support']):
        raise ValueError('观测的项目、导入指纹、掩膜和原生 ZYX 范围须与下载的观测模板一致')
    rows = document['measurements']
    if not isinstance(rows, list) or not 1 <= len(rows) <= 100:
        raise ValueError('观测文件须包含 1 至 100 条测量')
    fields = {'metric', 'name', 'value', 'uncertainty', 'unit', 'source', 'independent_endpoint'}
    seen = set()
    for row in rows:
        if not isinstance(row, dict) or set(row) != fields:
            raise ValueError('观测条目字段与模板说明不一致')
        metric, name, source = row['metric'], row['name'], row['source']
        if (not isinstance(metric, str) or metric not in METRICS or not isinstance(name, str)
                or not name.strip() or len(name)>100 or not isinstance(source, str)
                or not source.strip() or len(source)>500):
            raise ValueError('指定受支持的观测量、矿物或元素名称，以及测量来源和方法')
        if row['independent_endpoint'] is not True:
            raise ValueError('定量筛查仅使用声明为独立末态验证的测量')
        _, _, _, unit, maximum = METRICS[metric]
        if (row['unit'] != unit or not _valid_number(row['value'], 0., maximum)
                or not _valid_number(row['uncertainty'], 0., maximum) or row['uncertainty'] == 0.):
            raise ValueError('观测量须使用声明的单位、物理范围内的量值和正的绝对不确定度')
        key = (metric, name)
        if key in seen:
            raise ValueError('同一矿物或元素请先汇总重复测量并报告其不确定度')
        seen.add(key)
    return rows


def compare(registry, document, expected, results):
    inputs = _measurements(document, expected)
    ledgers, sources = zip(*(_terminal_ledger(registry, result) for result in results), strict=True)
    compared = []
    for row in inputs:
        group, key, column, _, maximum = METRICS[row['metric']]
        value, uncertainty = row['value'], row['uncertainty']
        lower, upper = value - uncertainty, value + uncertainty
        predictions = []
        for ledger, source in zip(ledgers, sources, strict=True):
            model = next((entry[column] for entry in ledger[group] if entry[key] == row['name']), None)
            if not _valid_number(model, 0., maximum):
                assessment = 'unavailable'
                model = None
            else:
                assessment = 'within' if lower <= model <= upper else 'outside'
            predictions.append(dict(run=source['run'], value=model, assessment=assessment))
        compared.append(dict(measurement=row, interval=[lower, upper], predictions=predictions))
    discriminating = sum({p['assessment'] for p in row['predictions']} == {'within', 'outside'}
                         for row in compared)
    encoded = json.dumps(document, ensure_ascii=False, sort_keys=True, separators=(',', ':'), allow_nan=False)
    return dict(observation_schema=SCHEMA, document_sha256=hashlib.sha256(encoded.encode()).hexdigest(),
                support=expected['support'],
                model_sources=list(sources), measurements=compared, discriminating_count=discriminating)
