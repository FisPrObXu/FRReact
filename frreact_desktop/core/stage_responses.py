"""Read signed response exports for one run at the catalog's accepted cutoff."""
import csv
from hashlib import sha256
from io import StringIO
import json
from math import isfinite
from pathlib import Path

from frreact_core.completion_status import ROOT, STUDY
from .accepted_fields import digest
from .stage_fields import history_source, stage_source


def stage_responses(job):
    role=job['kind']
    key=job['id']
    if role not in ('benchmark','geohistory') or job.get('synthetic'):
        raise ValueError('仅支持配对基准和已登记的地史样品')
    if not job.get('endpoints'):
        raise ValueError('等待首个独立冷读回的端点')
    root=STUDY/'responses'
    if role=='benchmark':
        directory=root/role
        expected=json.loads((root/'verified.json').read_bytes())['sources'][role]['manifest']
        source=stage_source(STUDY)
    else:
        state=json.loads((ROOT/'var/run/ct/active-jobs.json').read_bytes())
        info=state.get('stage_responses',{}).get(key,{})
        if info.get('state')!='verified':
            raise ValueError(info.get('reason','阶段收支尚未核验'))
        directory=root/key
        expected=info['sha256']
        if job.get('route')=='native-ct':
            from .stage_fields import native_history_source
            source=native_history_source(STUDY,ROOT/'var/requests/native-ct'/job['input_sha256']/'run',job)
        else:
            source=history_source(STUDY/'runs'/key,job)
    raw=(directory/'manifest.json').read_bytes()
    meta=json.loads(raw)
    if (not source or sha256(raw).hexdigest()!=expected or meta['scope']!=role
            or meta['schema']!='frreact.stage-responses/1' or meta['sources']['analysis']!=source[2]
            or (role=='geohistory' and meta['sources']['scenario']!=job['scenario_sha256'])):
        raise ValueError('阶段收据与当前模型或场数据不符')
    endpoints=[r for r in meta['endpoints'] if r['task']==key]
    if not 0<len(endpoints)<=len(job['endpoints']):
        raise ValueError('没有与本运行截止点对应的阶段收支')
    tables={}
    previous=job['a0']
    for marker,item in zip(job['endpoints'],endpoints):
        cid=marker['checkpoint']
        if (not marker['cold_verified'] or item['A0']!=job['a0'] or item['checkpoint']!=cid
                or item['fluid']!=marker['fluid'] or item['stage']!=marker['stage']
                or item['time_s']!=marker['elapsed_s'] or item['time_s']>job['accepted_clock_s']
                or (role=='geohistory' and item['observation_node']!=(item['fluid']==job['observation_stage']))):
            raise ValueError('阶段端点与样品、观测节点或接受时钟不符')
        name=f"{key}-{marker['stage']}.npz"
        tables[cid]={'marker':marker,'previous':previous,
                     'change_sha256':source[1]['derived'].get(name)}
        previous=cid
    for name in ('minerals','elements','hosts','feedback'):
        file=name+'.csv'
        if not meta['rows'][name]:
            for stage in tables.values():
                stage[name]=[]
            continue
        raw=(directory/file).read_bytes()
        if sha256(raw).hexdigest()!=meta['files'][file]:
            raise ValueError('表格指纹不符 '+file)
        rows=list(csv.DictReader(StringIO(raw.decode())))
        if len(rows)!=meta['rows'][name]:
            raise ValueError('表格行数有变化 '+file)
        for cid,stage in tables.items():
            marker=stage['marker']
            selected=[r for r in rows if r['task']==key and r['checkpoint']==cid]
            if not selected or any(
                    r['scope']!=role or r['A0']!=job['a0'] or r['sample']!=job['sample']
                    or r['backend']!=job['backend'] or r['stage_start']!=stage['previous']
                    or r['database_sha256']!=job['database_sha256'] or r['fluid']!=marker['fluid']
                    or r['checkpoint_sha256']!=marker['checkpoint_sha256']
                    or float(r['time_s'])!=marker['elapsed_s'] for r in selected):
                raise ValueError('收支表与运行来源不一致 '+file)
            stage[name]=selected
    try:
        if role=="benchmark":
            state=json.loads((ROOT/"var/run/ct/active-jobs.json").read_bytes())
        _composition(job,tables,expected,state)
    except (OSError,ValueError,TypeError,KeyError,IndexError,csv.Error) as exc:
        for stage in tables.values():
            stage.update(composition=[],observations=[],observation_note=f"成分与观测待核 · {exc}")
    if role=='benchmark':
        try:
            _paired(job,tables)
        except (OSError,ValueError,TypeError,KeyError,IndexError,csv.Error) as exc:
            for stage in tables.values():
                stage.update(aqueous=[],phases=[],charge=[],comparison_note=f'配对差异待核 · {exc}')
    else:
        try:
            _inheritance(job,tables,expected,state)
        except (OSError,ValueError,TypeError,KeyError,IndexError,csv.Error) as exc:
            for stage in tables.values():
                stage.update({view:[] for view in INHERITANCE_VIEWS},inheritance_note=f'逐格变化待核 · {exc}')
    return list(tables.values())


def mineral_field(catalog, run_id, stage, phase, basis):
    """Resolve a mineral at a certified interval. End time alone is ambiguous."""
    params = catalog.run_params(run_id)
    job, plan = params.get('stage_history') or params['live'], params['physical_plan']
    marker = stage['marker']
    index = marker['stage'] - 1
    parent = plan['parent']
    if (not 0 <= index < len(job['endpoints']) or marker != job['endpoints'][index]
            or not marker['cold_verified'] or marker['elapsed_s'] > job['accepted_clock_s']
            or parent['checkpoint'] != job['a0'] or basis not in ('change','end','start','A0')):
        raise ValueError('阶段或初态与运行不符，请刷新结果')
    origin = dict(parent, elapsed_s=0)
    prior = job['endpoints'][index-1] if index else origin
    names = [r['mineral'] for r in stage['minerals']]
    if (names.count(phase) != 1 or prior['checkpoint'] != stage['previous']
            or (index and not prior['cold_verified'])):
        raise ValueError('矿物或阶段起点不符')
    component = names.index(phase)
    record = stage['minerals'][component]
    if (record['task'] != job['id'] or record['checkpoint'] != marker['checkpoint']
            or record['A0'] != job['a0'] or record['database_sha256'] != job['database_sha256']):
        raise ValueError('矿物表来源与当前运行不符')
    point = {'start':prior, 'A0':origin}.get(basis, marker)
    change = basis == 'change'
    key = f'stage_{phase}_mol' if change else f'mineral_{phase}_stock_mol'
    matches = []
    for row in catalog.field_sets(run_id):
        if row['time_s'] != point['elapsed_s']:
            continue
        meta = json.loads(row['meta_json'])
        if meta.get('stage_end' if change else 'accepted_checkpoint') == point['checkpoint']:
            matches.append((row, meta))
    if len(matches) != 1:
        raise ValueError('所选时刻没有唯一匹配的场，请刷新已发布结果')
    row, meta = matches[0]
    if change:
        valid = ('accepted_checkpoint' not in meta and meta['stage_start'] == prior['checkpoint']
                 and meta['sha256'] == stage['change_sha256'])
    else:
        valid = ('stage_start' not in meta and 'stage_end' not in meta
                 and meta['manifest_sha256'] == point['checkpoint_sha256']
                 and meta['package_sha256'] == plan['package_sha256'])
    view = meta['npz_views'][key]
    if (not valid or row['run_id'] != run_id or meta.get('source_unavailable')
            or meta['database_sha256'] != job['database_sha256'] or meta['axis_order'] != 'ZYX'
            or view['member'] != ('stage_mol' if change else 'mineral_stock_mol')
            or view['component'] != component or view['unit'] != 'mol'
            or not any(v['key'] == key for v in catalog.variables(row['id']))
            or digest(Path(row['path'])) != meta['sha256']):
        raise ValueError('请核对所选矿物的场文件、数据库及阶段来源')
    return dict(run_id=run_id, field_set_id=row['id'], variable=key)


INHERITANCE_VIEWS={'mineral_change':'minerals','solid_change':'elements','flow_change':'hydraulics'}
CHANGE_VALUES=('net','gain','loss','within_site','between_sites','offset_prior_gain','offset_prior_loss',
               'last_offset_gain','last_offset_loss','remaining_positive','remaining_negative')


def _inheritance(job,tables,response,state):
    """Join each independently reopened prefix to its own preceding stage and A0."""
    key=job['id']
    status=state.get('stage_inheritance',{}).get(key,{})
    if status.get('state')!='verified':
        raise ValueError(status.get('reason','等待独立冷读回及逐格变化表'))
    last=tables[next(reversed(tables))]['marker']
    fluid=last['fluid']
    if (job['kind']!='geohistory' or fluid not in ('G','W','N') or status['through']!=fluid
            or status['stages']!=len(tables) or status['checkpoint']!=last['checkpoint']
            or status['time_s']!=last['elapsed_s']):
        raise ValueError('末端与当前运行不同步')
    directory=STUDY/'responses'/key/'inheritance'/('through-'+fluid)
    raw=(directory/'manifest.json').read_bytes()
    meta=json.loads(raw)
    if (sha256(raw).hexdigest()!=status['sha256'] or meta['schema']!='frreact.stage-inheritance/1'
            or meta['response_sha256']!=response or meta['checkpoints']!=list(tables)
            or meta['A0']!=job['a0'] or meta['task']!=key or meta['sample']!=job['sample']
            or meta['database_sha256']!=job['database_sha256'] or meta['sources']['scenario']!=job['scenario_sha256']
            or any(meta[k]!=status[k] for k in ('rows','through','stages','time_s'))):
        raise ValueError('逐格变化与收支、样品或数据库不符')
    result={cid:{name:[] for name in INHERITANCE_VIEWS} for cid in tables}
    for view,name in INHERITANCE_VIEWS.items():
        file=name+'.csv'
        raw=(directory/file).read_bytes()
        if sha256(raw).hexdigest()!=meta['files'][file]:
            raise ValueError('逐格变化表指纹不符 '+file)
        rows=list(csv.DictReader(StringIO(raw.decode())))
        if len(rows)!=meta['rows'][name]:
            raise ValueError('逐格变化表行数不符 '+file)
        for row in rows:
            cid=row['checkpoint']
            ref=tables[cid]['feedback'][0]
            if (any(row[k]!=ref[k] for k in ('scope','task','sample','backend','A0','stage_start',
                                             'stage','fluid','database_sha256'))
                    or float(row['time_s'])!=float(ref['time_s']) or int(row['sites'])<0
                    or not all(isfinite(float(row[k])) for k in CHANGE_VALUES)):
                raise ValueError('逐格变化与阶段身份或数据不符 '+file)
            if view=='flow_change':
                q=row['field'].startswith('q')
                if row['unit']!=('Q' if q else 'm3'):
                    raise ValueError('水力单位不符')
                row['quantity']=row['field']
            elif row['unit']!='mol':
                raise ValueError('库存单位不符')
            result[cid][view].append(row|dict(checkpoint_sha256=ref['checkpoint_sha256'],
                                              inheritance_sha256=status['sha256']))
    elements=None
    for cid,data in result.items():
        minerals=[r['mineral'] for r in tables[cid]['minerals']]
        names=[r['element'] for r in data['solid_change']]
        if ([r['mineral'] for r in data['mineral_change']]!=minerals or not names or len(set(names))!=len(names)
                or (elements is not None and names!=elements)
                or [r['field'] for r in data['flow_change']]!=['pore','throat_fill','qz','qy','qx']):
            raise ValueError('逐格变化表缺项或顺序有误')
        elements=names
    for cid,data in result.items():
        tables[cid].update(data)


def _composition(job, tables, response, state):
    """Bind an optional analytical view to the already validated stage tables."""
    geological=job['kind']=='geohistory'
    key=job['id']
    directory=STUDY/'observations'
    if job.get('route')=='native-ct' and not job.get('observation_stage'):
        for stage in tables.values():
            stage.update(composition=[], observations=[], observation_note='仅 CT 结构，未登记同尺度观测，无法比较')
        return
    if geological:
        directory=directory/'geohistory'
        receipt=state['observation_comparison']
        info=receipt['tasks'][key]
        files={'composition':'model.csv','observations':'observations.csv'}
    else:
        info=receipt=state['benchmark_composition']
        files={'composition':'benchmark.csv'}
    if info['state']!='verified':
        raise ValueError(info.get('reason') or '成分表尚未核验')
    raw=(directory/'manifest.json').read_bytes()
    meta=json.loads(raw)
    if sha256(raw).hexdigest()!=receipt['sha256'] or info['response_sha256']!=response:
        raise ValueError('成分清单与当前收支不符')
    if geological:
        if (meta['schema']!='frreact.observation-comparison/1' or meta['scope']!='geohistory'
                or meta['scenario_sha256']!=job['scenario_sha256'] or meta['tasks'][key]!=info):
            raise ValueError('观测与登记情景不符')
    elif meta['response_sha256']!=response or meta['database_sha256']!=job['database_sha256']:
        raise ValueError('基准来源不符')
    node=job['observation_stage'] if geological else ''
    result={cid:dict(composition=[],observations=[],observation_note=info.get('reason','')) for cid in tables}
    identity='scope sample backend A0 database_sha256 stage fluid stage_start checkpoint_sha256'.split()
    for view,file in files.items():
        raw=(directory/file).read_bytes()
        if sha256(raw).hexdigest()!=meta['files'][file]:
            raise ValueError('成分或观测表指纹不符 '+file)
        for row in csv.DictReader(StringIO(raw.decode())):
            if row['task']!=key:
                continue
            cid=row['checkpoint']
            reference=tables[cid]['feedback'][0]
            at_node=geological and reference['fluid']==node
            if (any(row[k]!=reference[k] for k in identity)
                    or float(row['time_s'])!=float(reference['time_s']) or row['observation_stage']!=node
                    or row['observation_node']!=str(at_node) or (view=='observations' and not at_node)):
                raise ValueError('观测节点或端点身份不符')
            result[cid][view].append(row)
    if any(not item['composition'] for item in result.values()) or (geological and
            sum(len(item['observations']) for item in result.values())!=info['observations']):
        raise ValueError('成分或观测记录不全')
    for cid,item in result.items():
        if geological and tables[cid]['marker']['fluid']!=node:
            item['observation_note']=f'仅在预登记的 {node} 末态列出观测对照。'
        tables[cid].update(item)


PAIRED_VIEWS=('aqueous','phases','charge')


def _paired(job, tables):
    """Join an optional comparison to the signed markers of *both* runs."""
    flow,backend=job['id'].rsplit('-',1)
    if (flow not in ('Low','Intermediate','High') or backend not in ('SciPy','PETSc')
            or backend!=job['backend'] or job['kind']!='benchmark' or job.get('synthetic')):
        raise ValueError('运行不属于同起态配对')
    folder=STUDY/'field-differences'
    raw=(folder/'manifest.json').read_bytes()
    meta=json.loads(raw)
    fingerprint=sha256(raw).hexdigest()

    def verified(path,group='sources'):
        data=path.read_bytes()
        if sha256(data).hexdigest()!=meta[group][path.relative_to(ROOT).as_posix()]:
            raise ValueError('配对资料有变化 '+path.name)
        return data

    definition=json.loads(verified(STUDY/'study.json'))
    pair_path=STUDY/'pairs'/f'{flow}.json'
    pair=json.loads(verified(pair_path))
    audit=json.loads(verified(STUDY/'audit.json'))
    if (definition['a0']['checkpoint']!=job['a0'] or definition['a0']['database_sha256']!=job['database_sha256']
            or audit['pairs'][flow]['sha256']!=meta['sources'][pair_path.relative_to(ROOT).as_posix()]
            or pair['flow']!=flow or not pair['summary']['same_steps']
            or pair['study_sha256']!=meta['sources'][(STUDY/'study.json').relative_to(ROOT).as_posix()]):
        raise ValueError('配对的数据库、起态或步序不一致')
    data={view:list(csv.DictReader(StringIO(verified(folder/(view+'.csv'),'outputs').decode())))
          for view in PAIRED_VIEWS}
    results={}
    for cid,stage in tables.items():
        marker=stage['marker']
        i=marker['stage']
        endpoint=pair['endpoints'][i-1]
        clock=marker['elapsed_s']
        if (clock!=2*i*86400 or endpoint['time_s']!=clock or endpoint['fluid']!=marker['fluid']
                or not marker['cold_verified'] or clock>job['accepted_clock_s']):
            raise ValueError('配对时间或流体与当前端点不符')
        ids={}
        for b,ref in zip(('SciPy','PETSc'),endpoint['markers'],strict=True):
            task=flow+'-'+b
            if definition['tasks'][task]['sample']!=job['sample']:
                raise ValueError('样品不符')
            directory=STUDY/'runs'/task/'milestones'
            saved=json.loads(verified(directory/f'stage-{i}.json'))
            cold=json.loads(verified(directory/f'stage-{i}-reopened-native.json'))
            if (ref!=saved or saved['elapsed_s']!=clock or saved['fluid']!=marker['fluid']
                    or saved['checkpoint']!=cold['checkpoint'] or cold['clock_s']!=clock
                    or cold['identical_rank_files']!=60
                    or (backend==b and (saved['checkpoint']!=cid or saved['checkpoint_sha256']!=marker['checkpoint_sha256']))):
                raise ValueError('配对端点或独立冷读回不符 '+task)
            ids[b.lower()+'_checkpoint']=saved['checkpoint']
            ids[b.lower()+'_sha256']=saved['checkpoint_sha256']
        ids.update(task=job['id'],sample=job['sample'],fluid=marker['fluid'],time_s=str(clock),
                   stage_start=stage['previous'],checkpoint=cid,database_sha256=job['database_sha256'],
                   A0=job['a0'],comparison_sha256=fingerprint)
        result={}
        for view,count in zip(PAIRED_VIEWS,(42,20,2),strict=True):
            rows=[r|ids for r in data[view] if r['flow']==flow and int(r['day'])==2*i]
            if len(rows)!=count:
                raise ValueError('配对数据不完整 '+view)
            result[view]=rows
        if ({(r['domain'],r['component']) for r in result['aqueous']}!=
                {(d,c) for d,w in endpoint['water'].items() for c in w}
                or {r['phase'] for r in result['phases']}!=set(definition['phases'])
                or {r['backend'] for r in result['charge']}!={'SciPy','PETSc'}):
            raise ValueError('配对行身份不符')
        results[cid]=result
    for cid,item in results.items():
        tables[cid].update(item)
