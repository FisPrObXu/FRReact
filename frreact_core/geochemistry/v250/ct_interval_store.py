"""Keep an immutable diagnostic boundary schedule through a G to W change."""
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
import gzip
import json

from .ct_balance import audit
from .ct_contact import Contacts, summary
from .ct_verification_store import files, hashfile, load, physical_rows
from .gem_system import fingerprint, require
from .runtime_checkpoint import RollingStore


def same_arrays(left,right):
    require(set(left)==set(right),'Field list changed')
    for name, x in left.items():
        y = right[name]
        require(x.shape==y.shape and x.dtype==y.dtype and x.tobytes()==y.tobytes(),
                'Physical field changed: '+name)


def model(parent):
    src = Path(__file__).parent
    sources = parent.model['sources']
    require(all(hashfile(src/(key+'.py'))==v for key,v in sources.items()),'Parent code changed')
    additions = ('ct_inlet','ct_contact','ct_feedback','ct_balance','ct_interval_store',
                 'activity_world','reserve_seed','gem_ct_batch','gem_node','capacity_extension',
                 'interface_storage','interface_domains','ct_throats')
    spec = dict(parent.model)
    spec.pop('boundary')
    spec.pop('boundary_sha256')
    schedule = [dict(start_s=t,bath=k,sha256=parent.p['inputs'][k]['sha256'])
                for t,k in ((0,parent.p['old_bath']),(parent.start,parent.p['new_bath']))]
    return dict(spec,sources={**sources,**{k:hashfile(src/(k+'.py')) for k in additions}},
                schedule=schedule, switch_sha256=fingerprint(parent.p),
                original_parent=parent.p['parent']['generation'])


def branch(contacts, native, current, inlet):
    fields, totals = audit(contacts,native,current,inlet)
    flow, trial = load(current/'feedback.json'),load(current/'transport.json')
    chemistry = load(native/'chemical.json')
    ledger = load(current/'transfer.json')
    require(set(chemistry)==set(ledger)==set(contacts.rows),'Missing chemistry receipt')
    for k,idx in contacts.rows.items():
        binding = contacts.binding(k,native,False)
        with gzip.open(native/(k+'.jsonl.gz'),'rt') as stream:
            rows = [json.loads(line) for line in stream]
        require(summary(rows,binding)==chemistry[k] and
                [tuple(r[:2]) for r in rows]==[job[:2] for job in contacts.jobs(k)],
                'Changed DBR records or partition')
        del rows
        require(chemistry[k]['system']==ledger[k]['system']==binding['sha256']
                and chemistry[k]['count']==ledger[k]['count']==len(idx) and not chemistry[k]['failed'],
                'Unverified chemistry partition')
    for receipt in (native/'solve.json',current/'restore.json'):
        ranks = load(receipt)['ranks']
        require(sorted(r['rank'] for r in ranks)==list(range(contacts.parent.model['ranks'])),
                'Incomplete rank receipt')
    checks = dict(chemistry=chemistry,physical_recovery=ledger,balance=totals,
                  controller=dict(physical_s=flow['chemical_time_s'],formal_s=0,
                                  pending_transport_s=trial['trial_s'],bath=flow['bath']))
    comparable = dict(checks,flow={name:{k:flow[name][k] for k in (
                   'face_array_sha256','effective_K_m2','required_pressure_drop_Pa','inflow_m3_s','outflow_m3_s')}
                   for name in ('before','after')},
                   storage=[flow[k] for k in ('bath_in_mol','bath_out_mol','storage_residual_mol')],
                   transport=[trial[k] for k in ('inlet_mol','outlet_mol','residual_mol')])
    return fields, checks, comparable


def payloads():
    for key,sub,name in files():
        if sub=='parent':
            continue
        if name=='restore.json':
            sub='current'
        yield key,sub,name
    yield 'incoming.json','inlet','transport.json'
    yield 'incoming.npy','inlet','transport.npy'


class IntervalStore:
    """Seed an independent verification history, never edit the signed G history."""
    def __init__(self,root,parent):
        self.store = RollingStore(root)
        self.parent = parent
        self.model = model(parent)

    def seed(self):
        p = self.parent
        with p.store.restore() as (cp,failures,dirs):
            require(not failures and cp.manifest['id']==p.parent,'Wrong anchor')
            p.check_head()
            metadata = dict(cp.manifest['metadata'],model=self.model,
                            controller=dict(cp.manifest['metadata']['controller'],bath=p.p['old_bath']))
            return self.store.commit(shape=self.model['shape_zyx'],clock_s=p.start,metadata=metadata,
                    cells=cp.read_cells(),artifacts={k:(cp.directory/k,v) for k,v in cp.manifest['artifacts'].items()})

    def publish(self,contacts,first,second):
        p = self.parent
        anchor, failures = self.store.recover()
        self.check_anchor(anchor)
        require(not failures and contacts.parent is p and first[0].resolve()!=second[0].resolve()
                and first[1].resolve()!=second[1].resolve() and first[2].resolve()!=second[2].resolve(),
                'Require separate replay and physical parent')
        paths = dict(zip(('native','current','inlet'),second,strict=True))
        artifacts = {key:(paths[sub]/name,hashfile(paths[sub]/name)) for key,sub,name in payloads()}
        old, _, control = branch(contacts,*first)
        state, checks, replay = branch(contacts,*second)
        require(control==replay,'Independent replay changed chemistry, hydraulics or budgets')
        same_arrays(old,state)
        p.check_head()
        return self.store.commit(shape=self.model['shape_zyx'],clock_s=p.end,parent=anchor.manifest['id'],
                    metadata=dict(checks,model=self.model,replay_sha256=fingerprint(replay)),
                    cells=physical_rows(state),artifacts=artifacts)

    def check_anchor(self,cp):
        p = self.parent
        orig = p.store.store.retained()[0]
        metadata = dict(orig.manifest['metadata'],model=self.model,
                        controller=dict(orig.manifest['metadata']['controller'],bath=p.p['old_bath']))
        require(cp.manifest['metadata']==metadata and cp.manifest['clock_s']==p.start
                and orig.manifest['id']==p.parent and cp.manifest['artifacts']==orig.manifest['artifacts']
                and all(a==b for a,b in zip(cp.read_cells(),orig.read_cells(),strict=True)),
                'Wrong verification anchor')

    @contextmanager
    def restore(self):
        cp,failures = self.store.recover()
        m = cp.manifest
        require(m['metadata']['model']==self.model and m['shape_zyx']==self.model['shape_zyx'],
                'Incompatible schedule or model')
        if m['clock_s']==self.parent.start:
            self.check_anchor(cp)
            yield cp,failures,None
            return
        require(not failures and m['clock_s']==self.parent.end and
                set(m['artifacts'])=={k for k,_,_ in payloads()},'Incomplete scheduled interval')
        generations = self.store.retained()
        require(len(generations)==2 and m['parent']==generations[1].manifest['id'],'Broken parent link')
        self.check_anchor(generations[1])
        with TemporaryDirectory(prefix='read-interval-') as temp:
            paths = {key:Path(temp)/key for key in ('native','current','inlet')}
            for key,sub,name in payloads():
                target = paths[sub]/name
                target.parent.mkdir(exist_ok=True,parents=True)
                with target.open('xb') as stream:
                    stream.write(cp.read_artifact(key))
            contacts = Contacts(self.parent,paths['inlet'])
            state, checks, replay = branch(contacts,**paths)
            require(m['metadata']==dict(checks,model=self.model,replay_sha256=fingerprint(replay))
                    and all(a==b for a,b in zip(cp.read_cells(),physical_rows(state),strict=True)),
                    'Invalid scheduled restart')
            yield cp,failures,(contacts,paths,state)
