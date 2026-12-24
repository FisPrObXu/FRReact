"""Feed a verified transported inventory into native, owner-bound CT contacts."""
from collections import Counter
import gzip
import json
import zlib
from pathlib import Path
from time import perf_counter

import numpy as np

from .capacity_extension import ReactionOwners
from .ct_inlet import put
from .ct_verification_store import hashfile, load
from .gem_nested import support, film_support
from .gem_node import GemNode
from .gem_physical import recover
from .petsc_coupling import dispatch_gem_jobs
from .gem_system import canonical, digest, fingerprint, register, require


def native_brief(record):
    brief = dict(method=record['method'], factor=record['factor'])
    if 'certificate' in record:
        result = record['certificate']['payload']['result']
        if 'hydration' in result:
            brief['hydration_model'] = result['hydration']['model']
    return brief


def summary(rows, binding, *, digests=None, encoded=None):
    ok = [r for r in rows if r[2] is not None]
    if encoded is None:
        signed = [(i,d,fingerprint(r),m) for i,d,r,m in ok]
    else:
        require(len(encoded)==len(ok),'Incomplete native hashes')
        signed = [(i,d,encoded[i,d],m) for i,d,r,m in ok]
    if digests is not None:
        digests.update({(i,d):h for i,d,h,_ in signed})
        require(len(digests)==len(signed),'Duplicate native domain')
    report = dict(count=len(rows), failed=len(rows)-len(ok), system=binding['sha256'],
                factors=dict(Counter(str(r[2]['factor']) for r in ok)),
                methods=dict(Counter(r[2]['method'] for r in ok)),
                error_max=np.max([r[3] for r in ok],axis=0).tolist() if ok else None,
                signature=fingerprint(signed))
    # The rank sends briefs. A cold read derives the counts from signed records.
    models = Counter()
    for _,_,r,_ in ok:
        if r['method']=='nested':
            brief = native_brief(r) if 'certificate' in r else r
            if 'hydration_model' in brief:
                models[brief['hydration_model']] += 1
    if models:
        report['hydration_models'] = dict(models)
    return report



def rejection_message(errors, *, report=None, inputs=None):
    """Make the first archived failure actionable without dumping all DBRs."""
    cell, domain, _, history = errors[0]
    def reason(row):
        detail = row[-1] if isinstance(row, (tuple, list)) and row else row
        return ' '.join(str(detail).split())[:180]
    message = f'Rejected {len(errors)} contacts · 首项格 {cell} · {domain}'
    if history:
        message += f' · 记录 {len(history)} 次尝试 · 首因 {reason(history[0])}'
        if len(history) > 1:
            message += f' · 末因 {reason(history[-1])}'
    if report:
        message = message.rstrip('.。') + f'。本次试算未提交。失败记录见 {report}。'
        if inputs:
            message += f'请用同目录的 {inputs} 核对该格的元素库存、相权限和孔容。'
        return message
    return message + '。本次试算未提交。请核对 rejected.json 中该格的元素库存、相权限和孔容。'


def pack_native(rows):
    """Encode each audited DBR on its rank before gathering, without changing its JSON."""
    heads=[]
    lines=[]
    for i,d,r,metrics in rows:
        brief=None if r is None else native_brief(r)
        heads.append((i,d,brief,metrics))
        lines.append(canonical(r))
    return heads,zlib.compress(b'\n'.join(lines),1)


def unpack_native(parts):
    rows=[]
    encoded={}
    for heads,chunk in parts:
        try:
            raw=zlib.decompress(chunk)
        except zlib.error as exc:
            raise ValueError('Invalid compressed native result') from exc
        for row,record in zip(heads,raw.splitlines(),strict=True):
            i,d,r,_=row
            require((i,d) not in encoded and (r is None)==(record==b'null'),
                    'Duplicate or mismatched native result')
            encoded[i,d]=record
            rows.append(row)
    return sorted(rows,key=lambda row:row[0]),encoded


def write_native(stream, rows, binding, *, encoded=None):
    """Write the exact canonical DBR bytes used for signing. Retain JSONL layout."""
    hashes={}
    for i,d,r,metrics in rows:
        record=canonical(r) if encoded is None else encoded[i,d]
        if r is not None:
            hashes[i,d]=digest(record)
        stream.write(b'['+canonical(i)+b','+canonical(d)+b','+record+b','+canonical(metrics)+b']\n')
    return summary(rows,binding,encoded=hashes)


def read_native(stream, binding, digests, *, canonical_rows=False):
    """Rank-local native restores verify the returned, re-encoded record hashes."""
    rows=[]
    hashes={}
    for line in stream:
        i,d,r,m=row=json.loads(line)
        rows.append(row)
        if r is None:
            continue
        if canonical_rows:
            prefix=b'['+canonical(i)+b','+canonical(d)+b','
            suffix=b','+canonical(m)+b']\n'
            require(line.startswith(prefix) and line.endswith(suffix),'Malformed native row')
            hashes[i,d]=digest(line[len(prefix):-len(suffix)])
        else:
            hashes[i,d]=fingerprint(r)
    return rows,summary(rows,binding,encoded=hashes,digests=digests)

class Contacts:
    """Physical units outside GEMS, normalization by inherited solvent inside it."""
    def __init__(self, parent, inlet):
        self.parent = p = parent
        meta = load(inlet/'transport.json')
        src = inlet/'transport.npy'
        self.bath = p.p['new_bath']
        require(meta['parent']==p.parent and meta['input']==fingerprint(p.p)
                and meta['trial_sha256']==hashfile(src)
                and meta['start_s']==p.start and meta['trial_s']==p.end
                and meta['bath']==self.bath and meta['prior_bath']==p.feedback['bath']
                and meta['inlet_sha256']==p.p['inputs'][self.bath]['sha256']
                and meta['accepted_s']==0 and meta['names']==p.keys
                and meta['steps']==p.p['steps'] and meta['diagnostics']['maximum_conservation_shift_mol_L']==0
                and meta['diagnostics']['maximum_local_scaled_defect']<=1.e-9,
                'Unbound transported liquid')
        self.aq = aq = np.load(src,allow_pickle=False)
        before = p.old['storage_mol']
        require(p.keys[0]=='water_tracer' and aq.shape==before.shape
                and not np.array_equal(aq,p.old['trial_mol'])
                and np.isfinite(aq).all() and (aq>0).all(), 'Invalid or stale liquid')
        residual = aq.sum(axis=0)-before.sum(axis=0)-meta['inlet_mol']+meta['outlet_mol']
        require(np.array_equal(residual,meta['residual_mol']) and
                (abs(residual)<=2.e-10*(before.sum(axis=0)+np.abs(meta['inlet_mol'])+1.e-20)).all(),
                'Transport balance mismatch')
        self.dose = aq[:,0]*p.mass
        self.phases = list(p.material.phases)
        self.dissolve = p.model['dissolution_only']
        self.site = p.material.ids.index(str(p.target))
        self.shared = ReactionOwners.from_material(p.material,p.layout,p.target).shared_body_capacity()
        n = p.layout.n_mobile
        allowed = self.shared.precipitate[:n,0].any(axis=1)
        require(np.array_equal(allowed,p.g['initial_mol'].sum(axis=1)>0)
                and self.site==p.inp['target'] and self.shared.stock.shape==(len(aq),len(self.phases))
                and np.array_equal(self.shared.stock[n:],p.material.stock[p.layout.cells,self.site]),
                'Incorrect physical ownership')
        self.rows = dict(rock=np.flatnonzero(allowed), inert=np.flatnonzero(~allowed),
                         film=np.arange(n,len(aq)))
        self.reference = dict(state='TRIAL_ONLY',accepted_s=0,trial_s=p.end,
                physical_parent=p.parent, input_sha256=meta['input'], inlet_sha256=meta['inlet_sha256'],
                bath=self.bath, transport_sha256=meta['trial_sha256'],flow_sha256=fingerprint(p.feedback))
        p.check_head()

    def binding(self, group, folder, copy):
        spec = self.parent.p['systems'][group]
        b = spec['binding']
        target = folder/group
        if copy:
            target.mkdir()
            for suffix in ('.lst','-dbr.json','-dch.json','-ipm.json'):
                name = 'salts'+suffix
                with (target/name).open('xb') as f:
                    f.write((Path(b['entry']).parent/name).read_bytes())
        binding = register(target/'salts.lst',b['source'],mode=b['mode'])
        with GemNode(binding) as node:
            require(node.identity==spec['identity'] and binding['sha256']==b['sha256'],
                    'Changed engine or thermodynamic system')
        return binding

    def jobs(self, group, saved=None):
        p = self.parent
        n = p.layout.n_mobile
        keys = p.p['permissions'][group]
        ids = [self.phases.index(k) for k in keys]
        exclude = [j for j in range(len(self.phases)) if j not in ids]
        rows = self.rows[group]
        require(not np.any(self.shared.stock[np.ix_(rows,exclude)]),'Omitted inherited stock')
        for j in rows:
            if group=='film' or group.startswith('film-'):
                i = int(p.layout.cells[j-n])
                budget = film_support(keys,self.shared.stock[j,ids],p.material.vm[ids],
                                      p.old['pore_m3'][i,self.site])
                domain = 'film'
            else:
                i = int(j)
                budget = support(self.shared,i,self.phases,keys)
                domain = 'mobile'
            unit = float(self.dose[j])
            liquid = dict(zip(p.keys[1:],(self.aq[j,1:]/unit).tolist(),strict=True))
            solid = dict(zip(keys,(self.shared.stock[j,ids]/unit).tolist(),strict=True))
            yield (i,domain,unit,liquid,solid,budget,None if saved is None else saved[i,domain])

    def solve(self, world, folder):
        start = perf_counter()
        folder.mkdir()
        put(folder/'parent.json',self.reference)
        reports = {}
        errors = []
        for group in self.rows:
            b = self.binding(group,folder,True)
            jobs = list(self.jobs(group))
            production=self.reference.get('scope')=='CT_PRODUCTION'
            command='gem_native_rows' if production else 'gem_nested'
            raw = dispatch_gem_jobs(world,command,(b,self.parent.table,self.dissolve,False),jobs)
            if production:
                rows,encoded=unpack_native(raw)
            else:
                rows=sorted((r for part in raw for r in part),key=lambda r:r[0])
            require([(i,d) for i,d,_,_ in rows]==[job[:2] for job in jobs],'Domain order error')
            errors.extend(r for r in rows if r[2] is None)
            if errors and self.parent.model['scope']=='CT_PRODUCTION':
                failed={(i,d) for i,d,rec,_ in rows if rec is None}
                put(folder/(group+'-contacts.json'),[job for job in jobs if job[:2] in failed])
            path=folder/(group+'.jsonl.gz')
            if production:
                with gzip.open(path,'xb',compresslevel=2) as stream:
                    reports[group]=write_native(stream,rows,b,encoded=encoded)
            else:
                reports[group] = summary(rows,b)
                with gzip.open(path,'xt',compresslevel=2) as f:
                    for row in rows:
                        f.write(json.dumps(row,allow_nan=False,separators=(',',':'))+'\n')
            print('SOLVE',group,reports[group],flush=True)
        put(folder/'solve.json',dict(seconds=perf_counter()-start,ranks=world.dispatch('resources')))
        self.parent.check_head()
        if errors:
            put(folder/'rejected.json',errors)
            raise ValueError(rejection_message(errors))
        put(folder/'chemical.json',reports)

    def restore(self, world, folder):
        start = perf_counter()
        require(load(folder/'parent.json')==self.reference,'Wrong reaction parent')
        reports = load(folder/'chemical.json')
        require(reports.keys()==self.rows.keys(),'Missing or extra partition')
        solid = np.full_like(self.shared.stock,np.nan)
        liquid = np.full_like(self.aq,np.nan)
        volumes = np.full_like(self.dose,np.nan)
        receipts = {}
        for group,indices in self.rows.items():
            b = self.binding(group,folder,False)
            with gzip.open(folder/(group+'.jsonl.gz'),'rt') as f:
                rows = [json.loads(line) for line in f]
            require(summary(rows,b)==reports[group] and reports[group]['failed']==0
                    and len(rows)==len(indices),'Changed reaction archive')
            saved = {(i,d):r for i,d,r,_ in rows}
            jobs = list(self.jobs(group,saved))
            require([tuple(r[:2]) for r in rows]==[job[:2] for job in jobs],'Incomplete domain')
            result = recover(world,b,self.parent.table,self.dissolve,jobs[::-1],self.parent.keys,self.phases)
            audit = []
            for j,job,prior in zip(indices,jobs,rows,strict=True):
                solid[j],liquid[j],volumes[j],receipt = result[job[:2]]
                require(receipt['audit']==prior[3],'Changed cold audit')
                audit.append(receipt)
            receipts[group] = dict(receipts=fingerprint(audit),count=len(audit),system=b['sha256'],
                                   shifted=[k for k in audit if k['native']!=k['base']])
            print('RESTORE',group,len(audit),flush=True)
        self.parent.check_head()
        elapsed = dict(seconds=perf_counter()-start,ranks=world.dispatch('resources'))
        return solid,liquid,volumes,receipts,elapsed
