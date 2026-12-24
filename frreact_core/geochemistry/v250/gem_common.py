"""GEMS contact on the common grid, including partitions with absent elements."""
from copy import copy
import gzip
import json
from pathlib import Path
from time import perf_counter
import numpy as np

from .ct_contact import Contacts,summary,read_native
from .ct_inlet import put,load,hashfile
from .gem_node import GemNode
from .gem_system import require,register,fingerprint,verified,parse
from .gem_physical import recover


class GemGrid(Contacts):
    def __init__(self,p,systems):
        self.parent = local = copy(p)
        self.shared,self.dose,self.aq,self.rows = p.shared,p.dose,p.aq,p.groups
        self.site,self.phases,self.dissolve = p.site,p.phases,p.dissolve
        local.old = dict(p.old,pore_m3=p.material.pore())
        selected = {}
        for group in self.rows:
            source = p.table['database']+' '+fingerprint(p.table)
            binding = register(systems/group/'salts.lst',source,mode='SIA')
            require(binding['sha256']==load(systems/'chemical.json')[group]['system'],
                    'Changed GEMS source')
            _,files = verified(binding)
            _,data = parse(files['dch'],'dch')
            rows = [r for r in p.table['species'] if set(r['atoms'])<=set(data['ICNL'])|{'O'}
                    and (r['state']=='Aqueous' or r['key'] in p.permissions[group])]
            require([r['label'] for r in rows]==data['DCNL'] and [r['G_J_mol'] for r in rows]==data['G0']
                    and [r['V_m3_mol'] for r in rows]==data['V0']
                    and data['Pval']==[p.table['P_Pa']] and data['TKval']==[p.table['T_K']],
                    'Wrong species, energy, volume or conditions')
            with GemNode(binding) as node:
                identity = node.identity
                require(identity['engine_sha256']==p.model['gems'] and identity['bridge_sha256']==p.model['bridge']
                        and all(binding['system'][k]==p.model['package_controls'][k] for k in ('DK','DHB')),
                        'Changed GEMS library or tolerances')
            selected[group] = dict(binding=binding,identity=identity)
        local.p = dict(p.p,permissions=p.permissions,systems=selected)
        self.reference = dict(permissions=p.permissions,dissolve=p.dissolve,parent=p.parent,
                        scope='CT_DIAGNOSTIC',engine='GEMS3K',chemical_s=p.end,accepted_s=0,
                        input=fingerprint(p.p['inputs']),components=p.keys)
        self.sources = {k:hashfile(Path(__file__).with_name(k+'.py')) for k in
                        ('ct_common','gem_common','ct_contact','gem_ct_batch','interior_seed',
                         'gem_nested_batch','activity_world','gem_physical')}

    def jobs(self,group,saved=None):
        axes = self.parent.p['systems'][group]['binding']['system']['components']
        route=self.reference.get('aqueous_washout',{}).get(group,{})
        passive=route.get('excluded_from_speciation',[])
        for i,d,unit,liq,stock,budget,s in super().jobs(group,saved):
            require(all(x==0. or (k in passive and x<route.get('speciation_floor',{}).get(k,route['pa_DcMin'])) for k,x in liq.items()
                        if k not in axes),'Dropped dissolved amount')
            yield i,d,unit,{k:x for k,x in liq.items() if k in axes},stock,budget,s

    def execute(self,world,folder):
        folder.mkdir()
        sub = folder/'native'
        self.solve(world,sub)
        meta=dict(controls=self.reference,sources=self.sources,
                  native=hashfile(sub/'chemical.json'),reports=load(sub/'chemical.json'))
        if self.reference.get('scope')=='CT_PRODUCTION':
            meta['row_encoding']='canonical-jsonl-v1'
        put(folder/'chemical.json',meta)

    def readback(self,world,folder):
        start = perf_counter()
        sub = folder/'native'
        meta = load(folder/'chemical.json')
        require(meta['sources']==self.sources and meta['controls']==self.reference==load(sub/'parent.json')
                and meta['native']==hashfile(sub/'chemical.json') and meta['reports']==load(sub/'chemical.json'),
                'Wrong native stage')
        p = self.parent
        stock = np.zeros_like(self.shared.stock)
        liquid = np.zeros_like(self.aq)
        vs = np.full(len(stock),np.nan)
        ph = np.full_like(vs,np.nan)
        checks = np.full((len(stock),4),np.nan)
        for group,ids in self.rows.items():
            b = self.binding(group,sub,False)
            digests={} if self.reference.get('scope')=='CT_PRODUCTION' else None
            with gzip.open(sub/(group+'.jsonl.gz'),'rb') as stream:
                if digests is None:
                    rows = [json.loads(line) for line in stream]
                    report=summary(rows,b)
                else:
                    encoding=meta.get('row_encoding')
                    require(encoding in (None,'canonical-jsonl-v1'),'Unknown native archive encoding')
                    rows,report=read_native(stream,b,digests,canonical_rows=encoding is not None)
            require(report==meta['reports'][group] and not report['failed'],'Corrupt native partition')
            saved = {(i,d):r for i,d,r,_ in rows}
            jobs = list(self.jobs(group,saved))
            keys = ['water_tracer']+[k for k in p.keys[1:] if k in b['system']['components']]
            cols = [p.keys.index(k) for k in keys]
            result = recover(world,b,p.table,self.dissolve,jobs[::-1],keys,self.phases,digests=digests,
                             iron=self.reference.get('aqueous_iron')=='native-xDC',
                             phosphorus=self.reference.get('aqueous_phosphorus')=='native-xDC')
            # With no solid host the exact local mass equation for an IC is
            # n_after = n_transported. bPS omits individual trace species.
            route=self.reference.get('aqueous_washout',{}).get(group,{})
            passive=route.get('aqueous',{})
            native=[k for k,name in enumerate(keys) if name not in passive]
            active_cols=[cols[k] for k in native]
            for name,info in passive.items():
                from .gem_washout import signature
                col=p.keys.index(name)
                require(signature(self.aq[ids,col])==info['sha256'],'Changed aqueous IC inventory')
                liquid[ids,col]=self.aq[ids,col]
            for j,job,(i,d,r,metrics) in zip(ids,jobs,rows,strict=True):
                stock[j],aq,vs[j],receipt = result[i,d]
                require(job[:2]==(i,d) and receipt['audit']==metrics,'Changed cold audit')
                if passive:
                    liquid[j,active_cols]=aq[native]
                else:
                    liquid[j,cols]=aq
                ph[j] = r['node']['payload']['dbr']['pH']
                checks[j] = metrics
            print('RESTORED',group,len(ids),flush=True)
        require(np.isfinite(checks).all() and np.isfinite(ph).all() and (vs>0.).all(),'Missing DBR')
        p.check_head()
        timing = dict(seconds=perf_counter()-start,ranks=world.dispatch('resources'))
        return stock,liquid,vs,ph,checks,timing
