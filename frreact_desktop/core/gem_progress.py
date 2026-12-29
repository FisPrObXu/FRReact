"""Read committed CT stage metadata without starting a worker or loading native fields."""
from hashlib import sha256
import json
import math
from pathlib import Path
from zipfile import BadZipFile, ZipFile


def _fields(row,field,checkpoint):
    try:
        meta = json.loads(row["field_meta"])
        if (meta["gem_checkpoint"]!=checkpoint or meta["manifest_sha256"]!=row["sha256"]
                or sha256(field.read_bytes()).hexdigest()!=meta["sha256"]):
            raise ValueError
        with ZipFile(field) as z:
            keys = sorted(v["member"]+".npy" for v in meta["npz_views"].values())
            if not keys or sorted(z.namelist())!=keys or len(keys)!=len(set(keys)):
                raise ValueError
        return f"空间场已登记 {len(keys)} 项"
    except (OSError, ValueError, KeyError, TypeError, AttributeError, BadZipFile):
        return "空间场待核对"


def _readback(root,run,m,digest):
    path = root/'readbacks'/(m['id']+'.json')
    if not path.is_file():
        return '无独立归档冷读收据'
    try:
        metadata = m.get('metadata')
        model = metadata.get('model') if isinstance(metadata, dict) else None
        if not isinstance(model, dict):
            raise ValueError
        ranks = model.get('ranks', 30)
        if type(ranks) is not int or ranks <= 0:
            raise ValueError
        data = json.loads(path.read_bytes())
        expected={'phase','components','aqueous_mol','solid_mol','pore_m3','solution_m3',
                  'native_pH','native_residuals'}
        if data.get('initialization')=='aqueous-only-v1':
            if (m['clock_s']!=0 or data.get('mineral_contacts')!=0
                    or data.get('aqueous_domains')!=data.get('contacts')):
                raise ValueError
            expected.update({'storage_mol','trial_mol','volume_m3','throat_mol','pressure_Pa'})
        if (data['schema']!='frreact.gem-endpoint-readback/1' or data['checkpoint']!=m['id']
                or data['clock_s']!=m['clock_s'] or data['manifest_sha256']!=digest
                or data['request']!=run['identity_hash'] or data['ranks']!=ranks
                or type(data['contacts'])!=int or data['contacts']<math.prod(m['shape_zyx'])
                or set(data['fields'])!=expected):
            raise ValueError
        return f"归档冷读已验 {data['contacts']} 个水域"
    except (OSError, ValueError, KeyError, TypeError):
        return '冷读收据待核对'


def stages(catalog, run_id):
    return catalog.query("SELECT fluid,duration_s,accepted_s,checkpoint FROM run_stages "
                         "WHERE run_id=? ORDER BY seq", (run_id,))


def activity(root, run):
    """Trial times belong to the current accepted clock and never imply acceptance."""
    status = run["status"]
    state = root / "status.json"
    default = {"QUEUED":"等待调度", "DRAFT":"待提交", "PAUSED":"已暂停",
               "FAILED":"查看失败原因", "COMPLETED":"计算结束", "RUNNING":"等待首条记录"}
    note = default.get(status, status)
    if not state.is_file():
        return "—", None, note
    try:
        record = json.loads(state.read_bytes())
        if record["task"] != run["id"] or record["accepted_s"] != (run["accepted_s"] or 0):
            return "—", None, "状态与工单待核对"
        if status != "RUNNING":
            return "—", None, note
        event = record["event"]
        trial = record["trial_s"] if event == "TRIAL" else None
        if event == "TRIAL" and (not math.isfinite(trial) or trial < record["accepted_s"]):
            raise ValueError
        note = {"TRIAL":"试算中", "ACCEPTED":"已接受", "RECOVERED":"已恢复",
                "REJECTED":"试算拒收，查看详情"}.get(event, event)
        if (root / "pause-after-commit").exists():
            note = "已请求在接受步后暂停"
        if trial is not None and record.get("renewal_controller"):
            from .rm_ht_progress import describe, read_trial
            progress = read_trial(root, run, record)
            if progress:
                note += " · " + describe(progress)
        return record.get("bath","—"), trial, note
    except (OSError, ValueError, TypeError, KeyError):
        return "—", None, "状态文件待核对"


def endpoint_lines(catalog, run, duration):
    """Report indexed outputs separately from native cold-start verification."""
    rid = run["id"]
    root = Path(run["output_dir"])
    target = 0
    expected = [("A0", 0, "")]
    for s in stages(catalog, rid):
        target += s["duration_s"]
        expected.append((s["fluid"], target, s["checkpoint"]))
    rows = catalog.query(
        "SELECT c.id,c.time_s,c.path,c.sha256,f.path AS field_path,f.stage,f.meta_json AS field_meta FROM checkpoints c "
        "LEFT JOIN field_sets f ON f.id='fld_'||substr(c.id,4) AND f.run_id=c.run_id "
        "AND f.time_s=c.time_s WHERE c.run_id=?", (rid,))
    indexed = {r["time_s"]:r for r in rows}
    lines = ["端点与空间场  ·  累计时间  ·  原生冷读另行核验"]
    for tag, clock, checkpoint in expected:
        label = f"{tag}  ·  {duration(clock)}"
        if run["accepted_s"] is None or clock > run["accepted_s"]:
            lines.append(label+"  ·  尚未接受")
            continue
        row = indexed.get(clock)
        if not row:
            lines.append(label+"  ·  等待端点登记")
            continue
        try:
            path = root/"endpoints"/tag/"manifest.json"
            data = path.read_bytes()
            m = json.loads(data)
            if (Path(row["path"]) != path or sha256(data).hexdigest()!=row["sha256"]
                    or m["metadata"]["model"]["request"]!=run["identity_hash"]
                    or m["clock_s"]!=clock or row["id"]!="cp_"+m["id"]
                    or (clock and checkpoint!=m["id"])):
                raise ValueError
            field = root/("fields-"+m["id"]+".npz")
            present = row["stage"]==tag and row["field_path"]==str(field) and field.is_file()
            report = (path.parent/"feedback.json").read_bytes()
            if sha256(report).hexdigest()!=m["artifacts"]["feedback.json"]:
                raise ValueError
            k = json.loads(report)["after"]["effective_K_m2"]
            fields = _fields(row,field,m['id']) if present else "空间场待核对"
            lines.append(f"{label}  ·  K = {k:.6g} m²  ·  "+fields)
            lines.append("    "+m["id"]+"  ·  "+_readback(root,run,m,row["sha256"]))
        except (OSError, ValueError, KeyError, TypeError):
            lines.append(label+"  ·  端点清单或反馈待核对")
    return lines


def current_label(catalog):
    """Show the catalog clock with a separate trial target when the service owns this job."""
    from .gem_queue import SOLVER
    runs=catalog.query("SELECT id,name,status,identity_hash,accepted_s,purpose,output_dir FROM runs "
                       "WHERE solver IN (?,?) AND status='RUNNING'",(SOLVER,'PETSc + MPI + PhreeqcRM HT'))
    if not runs:
        return ""
    if len(runs)!=1:
        return "CT · 多条运行记录，请在计算管理器核对"
    run=runs[0]
    root=Path(run['output_dir'])
    name=run['name']
    if root.name!=run['identity_hash'] or run['id']!='run_'+root.name[:16]:
        return name+' · 工单位置待核对'
    try:
        from frreact_core.native_status import lock_held
        if not lock_held(root/'service.lock'):
            return name+' · 计算服务待核对'
    except (ImportError,OSError):
        return name+' · 服务锁未确认'
    bath,trial,note=activity(root,run)
    scale,unit=(31557600,'年') if run['purpose']=='history' else (86400,'天')
    accepted=run['accepted_s']
    clock=f"已接受 {accepted/scale:.7g} {unit}" if accepted else (
        'A0 已接受' if (root/'endpoints/A0/manifest.json').is_file() else '等待 A0')
    suffix=(f'试算至 {trial/scale:.7g} {unit}'+note.removeprefix("试算中")
            if trial and note.startswith('试算中') else note)
    return ' · '.join([name,bath,clock,suffix])


def coupling_history(request, rows):
    """Annotate a verified trajectory without changing the archived budget schema."""
    plan = request['plan']
    fixed = plan.get('coupling_clock')
    substeps = fixed['transport_substeps'] if fixed else plan['steps']
    if type(substeps) is not int or substeps < 1:
        raise ValueError('请核对模型的输运子步数')
    previous = None
    stage_step = 0
    for index, row in enumerate(rows):
        if row['step'] != index:
            raise ValueError('化学更新序号不连续')
        if not index:
            if row['clock_s'] != 0 or row['stage'] != 'A0':
                raise ValueError('缺少预平衡起点')
            yield dict(row, stage_step=0)
        else:
            start, end = previous['clock_s'], row['clock_s']
            dt = end - start
            if (dt <= 0 or dt != row['dt_s'] or previous['checkpoint'] != row['parent']
                    or (fixed and dt != fixed['interval_s'])):
                raise ValueError('化学更新间隔与接受记录不符')
            matches = [s for s in request['schedule'] if s['bath'] == row['stage']
                       and s['start_s'] <= start < end <= s['end_s']]
            if len(matches) != 1:
                raise ValueError('化学更新间隔与阶段边界不符')
            stage = matches[0]
            stage_step = 1 if start == stage['start_s'] else stage_step + 1
            flow = stage.get('inlet_flow_m3_s', plan['initial']['boundary']['inlet_flow_m3_s'])
            dose = dt * flow
            pore = previous['pore_m3']
            if not (0 < pore < math.inf and 0 < dose < math.inf and 0 < dose / pore < math.inf):
                raise ValueError('步初孔容或本步进水量无效')
            yield dict(row, stage_step=stage_step, dt_days=dt / 86400,
                       transport_substeps=substeps, step_dose_m3=dose,
                       step_start_pore_m3=pore, step_pore_volumes=dose / pore)
        previous = row


def accepted_history(catalog,run_id):
    """Read through an accepted HEAD. Trial diagnostics cannot supply a point."""
    from .rm_ht_queue import ct_request as registered
    from frreact_core.geochemistry.v250.gem_ledger import chain,trajectory
    from frreact_core.geochemistry.v250.gem_system import require
    request=registered(catalog,run_id)
    row=catalog.get_run(run_id)
    root=Path(row['output_dir'])
    if not (root/'balances').is_dir():
        raise ValueError('尚无完整逐步账本，可在“阶段收支”查看已保存的结果。')
    head,m=published_generation(root,request,row['accepted_s'])
    key=head['id']
    records=chain(root,request,key,head['sha256'])
    require(records[-1]['clock_s']==m['clock_s'],'账本时钟与恢复点不符')
    history = list(coupling_history(request, trajectory(request,records)))
    add_material_history(request,root.name,records,history)
    return [dict(request=root.name,revision=request['revision'],**v) for v in history]


def published_generation(root,request,clock):
    """HEAD is rotated before the catalog commit. Show only its published ancestor."""
    from frreact_core.geochemistry.v250.gem_system import require
    heads=json.loads((root/'checkpoints/HEAD.json').read_bytes())
    parent=None
    for i,head in enumerate(heads[:2]):
        key=head['id']
        require(len(key)==32 and all(k in '0123456789abcdef' for k in key),'恢复点编号错误')
        require(i==0 or key==parent,'双代恢复点不连续')
        raw=(root/'checkpoints'/key/'manifest.json').read_bytes()
        m=json.loads(raw)
        require(sha256(raw).hexdigest()==head['sha256'] and m['id']==key
                and m['metadata']['model']==dict(request['plan']['model'],request=root.name),
                '恢复点与模型修订不符')
        if m['clock_s']==clock:
            return head,m
        if clock is None or m['clock_s']<clock:
            break
        parent=m.get('parent')
    raise ValueError('目录与最新接受时钟正在同步，请刷新。')


def material_directory():
    from ..paths import RESEARCH_ROOT
    return RESEARCH_ROOT/'studies/frreact-verification-geohistory/analysis/GEMS-endpoints/phase-history'


def _material_volumes(plan):
    """Use original CT labels, independent of the solver's remapped stock slots."""
    import io
    import numpy as np
    grid=plan['inputs']['grid']
    raw=Path(grid['path']).read_bytes()
    if sha256(raw).hexdigest()!=grid['sha256']:
        raise ValueError('Grid digest mismatch')
    with np.load(io.BytesIO(raw),allow_pickle=False) as data:
        labels=data['class_ids']
        volumes=data['solid_m3']
    model=plan['model']
    stocks=model['class_stock_mol']
    if (labels.ndim!=1 or labels.dtype.kind not in 'iu' or len(labels)!=len(stocks)
            or set(map(str,labels))!=set(stocks)
            or volumes.shape!=(math.prod(model['shape_zyx']),len(labels))
            or volumes.dtype.kind not in 'fiu' or not np.isfinite(volumes).all() or (volumes<0).any()):
        raise ValueError('Bad initial solid volume')
    mask=np.array([stocks[str(k)].get('Ilmenite',0)>0 for k in labels])
    totals=volumes.sum(axis=0,dtype=np.float64)
    return tuple(math.fsum(totals[m]) for m in (mask,~mask))


def _material_density(volumes, phases, names, initial, balance, oxide):
    """Combine mixed and single-host classes once, then subtract from the ledger."""
    dense,other=volumes
    if not (0<dense<math.inf and 0<other<math.inf):
        return {}
    fields=dict(oxide_initial_solid_m3=dense,other_initial_solid_m3=other)
    for phase in phases:
        i=names.index(phase)
        net=math.fsum(entry['net_mol'][i] for entry in
                      (oxide['zones']['mixed'],oxide['zones']['only']) if entry['cells'])
        rest=math.fsum([balance['solid_mol'][i],-initial['solid_mol'][i],-net])
        for name,change,volume in [('oxide',net,dense),('other',rest,other)]:
            fields[f'{name}_{phase}_net_nmol']=change*1.e9
            fields[f'{name}_{phase}_net_mol_m3']=change/volume
    if not all(math.isfinite(v) for v in fields.values()):
        raise ValueError('Invalid phase density')
    return fields


def add_material_history(request, key, records, rows, directory=None):
    """Join optional research records only on a verified accepted chain."""
    from frreact_core.geochemistry.v250.gem_system import fingerprint, require
    if directory is None:
        directory = material_directory()
    folder = directory/key
    if not records:
        return
    phases = ('Pyrite', 'Rutile', 'Ilmenite', 'Magnetite')
    plan = request['plan']
    names = plan['model']['phases']
    if not set(phases).issubset(names):
        return

    a0=records[0].get('solid_mol')
    exhausted=a0 is not None and len(a0)==len(names) and a0[names.index('Ilmenite')]==0

    if a0 is not None and len(a0)==len(names):
        for row in rows:
            row['a0_ilmenite_available']=not exhausted
    if not folder.is_dir():
        return

    def load(file, schema, balance):
        doc = json.loads(file.read_bytes())
        payload = doc['payload']
        source = dict(schema=schema, request=key, revision=request['revision'],
                      grid_sha256=plan['inputs']['grid']['sha256'],
                      a0_sha256=records[0]['manifest_sha256'],
                      **{k:balance[k] for k in ('checkpoint','parent','manifest_sha256',
                                                'clock_s','bath','solid_phases')})
        require(fingerprint(payload)==doc['sha256'] and payload['source']==source,
                'Mismatched phase record')
        return payload

    def extract(payload, scope, whole=None):
        fields = {}
        if scope=='oxide':
            labels=payload['class_ids']
            require(isinstance(labels,list) and labels and all(type(k) is int for k in labels)
                    and len(set(labels))==len(labels)
                    and set(labels)=={int(k) for k,v in plan['model']['class_stock_mol'].items()
                                      if v.get('Ilmenite',0)>0}, 'Bad ilmenite class labels')
            fields['oxide_class_ids']='|'.join(map(str,sorted(labels)))
        for zone in ('mixed','only'):
            entry = payload['zones'][zone]
            count = entry['paired']
            cells = entry['cells']
            require(type(cells) is int and type(count) is int and 0<=count<=cells, 'Bad paired count')
            require(not exhausted or count==0,'Paired loss with no A0 ilmenite')
            if exhausted and 'net_mol' in entry:
                require(entry['net_mol'][names.index('Ilmenite')]>=0,'Negative ilmenite from zero')
            if whole is None:
                fields[f'{zone}_cells']=cells
            else:
                require(cells==whole['zones'][zone]['cells'], 'Inconsistent phase support')
                overlap=('both','whole_only','oxide_only')
                if any(k in entry for k in overlap):
                    both,left,right=(entry[k] for k in overlap)
                    require(all(type(n) is int and n>=0 for n in (both,left,right))
                            and both+left==whole['zones'][zone]['paired']
                            and both+right==count and both+left+right<=cells,
                            'Inconsistent paired overlap')
                    if cells:
                        fields.update({f'{zone}_{k}':entry[k] for k in overlap})
            magnetite=('paired_magnetite_gain','paired_magnetite_loss')
            if any(k in entry for k in magnetite):
                gain,loss=(entry[k] for k in magnetite)
                require(all(type(n) is int and n>=0 for n in (gain,loss)) and gain+loss<=count,
                        'Invalid magnetite counts among paired cells')
                if cells:
                    fields.update({f'{zone}_{scope}_{k}':entry[k] for k in magnetite})
            if not cells:
                require(not any(entry.get('net_mol',[])), 'Phase change on empty support')
                continue
            fields[f'{zone}_{scope}_paired'] = count
            if scope=='oxide':
                for phase in phases:
                    value = entry['net_mol'][names.index(phase)]*1.e9
                    require(math.isfinite(value),'Invalid phase change')
                    fields[f'{zone}_oxide_{phase}_net_nmol'] = value
        return fields

    volumes=None
    for balance,row in zip(records,rows,strict=True):
        if not balance['clock_s']:
            continue
        path = folder/(balance['checkpoint']+'.json')
        extra = folder/'oxide'/path.name
        if not path.is_file() and not extra.is_file():
            continue
        try:
            whole = load(path,'frreact.phase-history/1',balance)
            row.update(extract(whole,'whole'))
            if not extra.is_file():
                continue
            oxide = load(extra,'frreact.phase-oxide/1',balance)
            require(oxide['whole_sha256']==fingerprint({k:v for k,v in whole.items() if k!='source'}),
                    'Unmatched spatial supports')
            if 'max_ti_drift_mol' in whole or 'whole_ti_drift_mol' in oxide:
                drift=whole['max_ti_drift_mol']
                require(type(drift) in (float,int) and math.isfinite(drift) and drift>=0
                        and type(oxide['whole_ti_drift_mol']) in (float,int)
                        and drift==oxide['whole_ti_drift_mol'], 'Inconsistent Ti threshold')
            row.update(extract(oxide,'oxide',whole))
        except (OSError,ValueError,KeyError,TypeError,IndexError,OverflowError):
            row['phase_record_error'] = 'oxide' if 'mixed_cells' in row else 'whole'
            continue
        if 'path' not in plan['inputs']['grid']:
            continue
        try:
            if volumes is None:
                volumes=_material_volumes(plan)
            if volumes:
                row.update(_material_density(volumes,phases,names,records[0],balance,oxide))
            else:
                row['density_error']='grid'
        except (OSError,ValueError,KeyError,TypeError,IndexError,OverflowError,BadZipFile,EOFError):
            if volumes is None:
                volumes=()
            row['density_error']='grid' if not volumes else 'inventory'
