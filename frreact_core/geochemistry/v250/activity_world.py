"""Check dissolved activities independently of the native solver's return code."""
import numpy as np
from .gem_system import verified,parse,require
from .reserve_seed import ReserveWorld


class ActivityAudit:
    """The single-point aqueous DCH used for the 55R test. No aqueous bounds."""
    def __init__(self,binding):
        system,payload=verified(binding)
        _,data=parse(payload['dch'],'dch')
        n=self.n=data['nDCs']-1
        require(data['DCNL'][n]=='H2O(aq)' and set(data['ccDC'][:n])<={'S','T'}
                and len(data['TKval'])==len(data['Pval'])==1,'Unsupported aqueous activity basis')
        self.names=data['DCNL']
        self.tp=data['TKval'][0],data['Pval'][0]
        self.mass=data['DCmm'][n]
        self.a=np.asarray(data['A']).reshape(data['nDC'],-1)[:n]
        self.g=np.array(data['G0'][:n])/(8.31451*self.tp[0])
        self.binding=binding['sha256']

    def check(self,record):
        payload=record['node']['payload']
        q=payload['dbr']
        n=self.n
        require((q['TK'],q['P'])==self.tp and
                (payload['identity']['system_sha256']==self.binding or record['method']=='nested')
                and q['NodeStatusCH'] in (2,6) and q['xDC'][n]>0.
                and all(x==0 for x in q['dll'][:n]) and all(x>=1.e6 for x in q['dul'][:n]),
                'Unexpected activity input')
        m=np.array(q['xDC'][:n])/(q['xDC'][n]*self.mass)
        active=m>1.e-13
        if not active.any():
            return
        gamma=np.array(q['gam'][:n])[active]
        require((gamma>0.).all(),'Missing dissolved activity coefficients')
        dev=abs(np.log10(m[active]*gamma)-((self.a@q['uIC']-self.g)/np.log(10.))[active])
        j=np.flatnonzero(active)[dev.argmax()]
        require(dev.max()<=.01,f'Dissolved activity {self.names[j]} {dev.max():.12g}')


from .gem_node import GemNode,domain_key
from .gem_system import fingerprint
from .gem_finite import initial_guess
from .gem_nested import Ledger
from .gem_ct_batch import Audit


def polish(options,job,prior,activity):
    binding,doc,dissolve,cold=options
    i,domain,dose,fluid,stock,budget,saved=job
    domain_key(i,domain)
    require(binding['mode']=='SIA' and cold==(saved is not None),'Unexpected activity retry')
    record=saved if cold else prior
    require(record['method'] not in ('nested',) and
            (record['method']=='activity-SIA')==cold,'Wrong activity method')
    rows={r['key']:r for r in doc['species'] if r['state']=='Solid'}
    ledger=Ledger(budget)
    ledger.validate(dose,stock,rows,dissolve)
    key=fingerprint([list(job[:5]),budget,[binding['sha256'],binding['mode'],fingerprint(doc),sorted(dissolve)]])
    require(record['contact']==key and record['factor']==1.,'Activity retry requires original scale and parent')
    with GemNode(binding) as node:
        tmpl=node.dump()
        check=Audit(binding,tmpl,doc)
        q=check.trial(tmpl,i,fluid,stock,dissolve)
        node.restore(record['node'],i,domain)
        result=node.dump()
        require(result==record['node']['payload']['dbr'],'Activity DBR changed')
        metrics=check.check(q,result,1.)
        if not cold:
            try:
                activity.check(record)
            except ValueError as exc:
                require(str(exc).startswith('Dissolved activity '),'Wrong activity rejection')
                reason=str(exc)
            else:
                raise ValueError('Activity retry without a failed activity check')
            result,stats=node.solve(initial_guess(binding,q,result),same_domain_guess=True)
            metrics=check.check(q,result,1.)
            record=dict(contact=key,method='activity-SIA',factor=1.,solver=stats,
                        node=node.snapshot(i,domain),prior_sha256=fingerprint(prior),reason=reason)
            require(record['node']['payload']['dbr']==result,'Activity SIA snapshot changed')
        activity.check(record)
        indices=[check.n+check.solids.index(k) for k in ledger.phases]
        x=np.asarray(result['xDC'])[indices]*dose
        require(ledger.valid(x,np.zeros(2)),'Activity solution needs constrained contact')
    return i,domain,record,metrics


class ActivityWorld(ReserveWorld):
    """Check before returning a complete batch. Never retry a cold restore."""
    def _local(self,command,options,part):
        if command!='gem_nested':
            return super()._local(command,options,part)
        cold=options[-1]
        def special(job):
            return cold and isinstance(job[-1],dict) and job[-1].get('method')=='activity-SIA'
        regular=iter(super()._local(command,options,[job for job in part if not special(job)]))
        if not part:
            return []
        activity=ActivityAudit(options[0])
        result=[]
        for job in part:
            if special(job):
                row=polish(options,job,None,activity)
            else:
                row=next(regular)
                if row[2] is not None:
                    try:
                        activity.check(row[2])
                    except ValueError as exc:
                        if cold or not str(exc).startswith('Dissolved activity '):
                            raise
                        row=polish(options,job,row[2],activity)
            result.append(row)
        return result
