"""Optional field output at committed times, independent of the rotating restart."""
import json
import math
import os
from pathlib import Path
import re
from uuid import uuid4

from geochemistry.v250.ct_verification_store import load,hashfile
from geochemistry.v250.gem_system import require
from geochemistry.v250.runtime_checkpoint import Checkpoint
from project_results.store import _path_lock
from .geo_request import store,encode
from . import gem_fields,rm_ht_queue,gem_queue

DAY=86400.
YEAR=31557600.
FILE='field-observations.json'
SOLVERS=(rm_ht_queue.SOLVER,gem_queue.SOLVER)


def parse(text):
    """Cumulative model time. A bare value denotes days."""
    text=re.sub(r'(?<=[\d.])\s+(?=(?:yr|[sdy天年])(?:[,，;；\s]|$))','',text,flags=re.I)
    result=[]
    for word in re.split(r'[,，;；\s]+',text.strip()):
        if not word:
            continue
        match=re.fullmatch(r'((?:\d+(?:\.\d*)?|\.\d+)(?:e[+-]?\d+)?)(s|d|y|yr|天|年)?',word.lower())
        require(match is not None,'Use times such as 10d, 30d, 0.5yr')
        unit=match[2]
        value=float(match[1])*(YEAR if unit in ('yr','y','年') else 1. if unit=='s' else DAY)
        require(math.isfinite(value) and value>=0.,'Invalid snapshot time')
        result.append(value)
    return sorted(set(result))


def format_time(seconds):
    """Return an editable token that parses to the exact solver clock."""
    days=seconds/DAY
    if days*DAY==seconds:
        return f'{int(days) if days.is_integer() else days}d'
    return f'{seconds!r}s'


def read_times(root):
    path=root/FILE
    if not path.exists():
        return []
    require(not path.is_symlink(),'Invalid snapshot schedule path')
    doc=load(path)
    require(doc['request']==root.name and doc['version']==1,'Wrong snapshot schedule')
    values=doc['seconds']
    require(isinstance(values,list) and all(type(t) in (float,int) and math.isfinite(t)
            and t>0 for t in values) and values==sorted(set(values)),'Invalid field times')
    return values


def times(req,values,accepted=0.):
    from transport_runtime.contract import LIMITS
    from geochemistry.v250.gem_coupling_clock import limits
    from geochemistry.v250.step_clock import valid_gap
    spec=req['plan'].get('mineral_kinetics',{})
    minimum=limits(LIMITS,spec.get('passage'))['minimum_s'] if 'wetted' in spec else LIMITS['minimum_s']
    ends={0.,*(s['end_s'] for s in req['schedule'])}
    result=sorted(set(values)-ends)
    require(all(math.isfinite(x) and accepted<x<max(ends) for x in result),
            'Snapshot times must be in the remaining simulation interval')
    boundaries=sorted({accepted,*result,*[x for x in ends if x>accepted]})
    require(all(valid_gap(a,b,minimum,strict=bool(spec.get('passage')))
                for a,b in zip(boundaries,boundaries[1:])),
            f'Allow at least {minimum:g} s between outputs, the last accepted time and stage boundaries')
    return result


def trial_end(root, task, last):
    """Only a worker polling on each step can accept future output edits."""
    path=root/'status.json'
    state=load(path) if path.is_file() else {}
    require(state.get('live_snapshots')==1,
            'This worker needs a restart from its checkpoint to read new output times')
    require(state.get('task')==task and state.get('event')=='TRIAL'
            and state.get('accepted_s')==last and state.get('trial_s',-1)>=last,
            'A step is being committed. Save again when the next trial begins')
    return state['trial_s']


def save_schedule(cat,task,text,*,original=None):
    req=rm_ht_queue.ct_request(cat,task)
    row=cat.get_run(task)
    require(req['kind']=='history' and row['solver'] in SOLVERS and not req['plan'].get('coupling_clock'),
            'Exact times require an adaptive CT history')
    root=Path(row['output_dir'])
    with _path_lock(root/'field-output',wait_for_slot=True),cat.transaction():
        # Take the catalog writer lock before checking dispatch status.
        require(cat.execute("UPDATE runs SET status=status WHERE id=? AND status IN ('PAUSED','QUEUED','DRAFT','RUNNING')",
                            (task,)).rowcount==1,'This job cannot schedule future fields')
        row=cat.get_run(task)
        last=row['accepted_s'] or 0.
        requested=parse(text)
        if original is not None:
            require(original==read_times(root),'Schedule changed. Reopen the dialog to review it')
            requested=[t for t in requested if t>last or t not in original]
        values=times(req,requested,last)
        if row['status']=='RUNNING':
            # A retry can only shorten the in-flight interval. No new output
            # may split that interval. The in-flight endpoint itself is safe.
            reserved=trial_end(root,task,last)
            require(all(t>=reserved for t in values),
                    f'The current trial already extends to {format_time(reserved)}')
            times(req,[t for t in values if t>reserved],reserved)
        doc=dict(version=1,request=root.name,seconds=values)
        cat.audit('schedule_fields','run',task,doc)
        store(root/FILE,encode(doc))
    return values


def boundary(root,*,live=False):
    values=[] if live else read_times(root)
    def observe(clock,end,minimum):
        if live:
            # Publish commits before entering this lock. A GUI edit holding
            # the same lock must finish before the next step is planned.
            with _path_lock(root/'field-output',wait_for_slot=True):
                planned=read_times(root)
        else:
            planned=values
        return next((t for t in planned if clock<t<end),end)
    return observe if live or values else None


def receipt(root,ref,clock,digest):
    require(re.fullmatch('[0-9a-f]{32}',ref) is not None,'Invalid source checkpoint')
    path=root/'snapshot-receipts'/(ref+'.json')
    budget=load(root/'balances'/(ref+'.json'))
    require(path.resolve()==path and budget['checkpoint']==ref and budget['clock_s']==clock
            and budget['manifest_sha256']==digest,'Field receipt differs from the committed balance')
    return path


def _save(cat,row,root,cp,manual):
    m=cp.manifest
    ref=m['id']
    clock=m['clock_s']
    fid='fld_'+ref
    require(row['accepted_s'] is not None and clock<=row['accepted_s'] and
            m['metadata']['model']['request']==root.name==row['identity_hash'],
            'The checkpoint is not an accepted state of this run')
    if cat.get_field_set(fid):
        gem_fields.registered(cat,row['id'],fid)
        return fid
    require(re.fullmatch('[0-9a-f]{32}',ref) is not None,'Invalid checkpoint id')
    budget=load(root/'balances'/(ref+'.json'))
    require(budget['clock_s']==clock and budget['checkpoint']==ref and
            budget['manifest_sha256']==hashfile(cp.directory/'manifest.json'),
            'Source checkpoint and balance disagree')
    if cp.directory.parent.name=='endpoints':
        return gem_fields.register(cat,root,cp.directory.name,explicit=manual)
    title=f"Snapshot · {clock/DAY:.12g} d"
    result=gem_fields.register(cat,root,title,snapshot=cp,explicit=manual)
    if result:
        cat.audit('save_field','field_set',result,dict(run=row['id'],time_s=clock,manual=manual))
    return result


def on_commit(cat,task,root,cp):
    if cp is None or not (root/FILE).is_file():
        return
    if cp.manifest['clock_s'] in read_times(root):
        with _path_lock(root/'field-output',wait_for_slot=True):
            _save(cat,cat.get_run(task),root,cp,False)


def current(cat,task):
    """A concurrent commit can rotate HEAD. Read one verified generation or fail."""
    req=rm_ht_queue.ct_request(cat,task)
    row=cat.get_run(task)
    root=Path(row['output_dir'])
    with _path_lock(root/'field-output',wait_for_slot=True):
        for attempt in range(3):
            row=cat.get_run(task)
            require(row['solver'] in SOLVERS and row['accepted_s'] is not None,'No accepted step yet')
            clock=row['accepted_s']
            tags={0.:'A0',**{s['end_s']:s['bath'] for s in req['schedule']}}
            try:
                if clock in tags:
                    folder=root/'endpoints'/tags[clock]
                    cp=Checkpoint(folder,load(folder/'manifest.json'))
                    return _save(cat,row,root,cp,True)
                for item in load(root/'checkpoints/HEAD.json'):
                    ref=item['id']
                    require(re.fullmatch('[0-9a-f]{32}',ref) is not None,'Invalid checkpoint id')
                    folder=root/'checkpoints'/ref
                    path=folder/'manifest.json'
                    m=load(path)
                    if m['clock_s']!=clock:
                        continue
                    require(m['id']==ref and path.resolve()==path and hashfile(path)==item['sha256'],
                            'Changed checkpoint manifest')
                    return _save(cat,row,root,Checkpoint(folder,m),True)
            except FileNotFoundError:
                if attempt==2:
                    raise
        raise ValueError('No matching committed generation. Refresh and retry.')


def remove(cat,task,fid):
    """Remove only a catalogued derived NPZ and its optional private receipt."""
    rm_ht_queue.ct_request(cat,task)
    run=cat.get_run(task)
    require(run['solver'] in SOLVERS,'Unsupported field origin')
    root=Path(run['output_dir'])
    moves=[]
    with _path_lock(root/'field-output',wait_for_slot=True):
        try:
            with cat.transaction():
                cp,row,meta=gem_fields.registered(cat,task,fid)
                ref=cp.manifest['id']
                path=root/('fields-'+ref+'.npz')
                require(re.fullmatch('[0-9a-f]{32}',ref) and str(path)==row['path']
                        and path.resolve()==path and path.is_file() and path.stat().st_nlink==1,
                        'Expected a single owned output file')
                require(not cat.scalar("SELECT 1 FROM field_sets WHERE path=? AND id<>?",(str(path),fid)),
                        'Shared output cannot be removed')
                for table,column in [('analyses','spec_json'),('templates','payload_json')]:
                    require(not cat.scalar(f"SELECT 1 FROM {table} WHERE instr({column},?) OR instr({column},?)",
                                           (fid,str(path))),'A saved analysis or view references this field')
                files=[path]
                if meta.get('snapshot'):
                    files.append(receipt(root,ref,row['time_s'],meta['manifest_sha256']))
                for src in files:
                    tmp=src.with_name('.removing-'+uuid4().hex)
                    os.replace(src,tmp)
                    moves.append((tmp,src))
                cat.execute('DELETE FROM variables WHERE field_set_id=? AND run_id=?',(fid,task))
                cat.execute('DELETE FROM field_sets WHERE id=? AND run_id=?',(fid,task))
                cat.execute('INSERT OR REPLACE INTO settings(key,value) VALUES(?,?)',
                            ('removed_field/'+fid,task))
                cat.audit('remove_field','field_set',fid,dict(run=task,clock=row['time_s'],sha256=meta['sha256']))
        except BaseException:
            for tmp,src in moves:
                os.replace(tmp,src)
            raise
        for tmp,src in moves:
            tmp.unlink()
