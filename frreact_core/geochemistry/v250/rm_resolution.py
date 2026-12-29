"""Error evidence for fixed-dose throughflow and conservative local subdivision."""
import numpy as np

from .rm_contact import check
from . import rm_throughflow as rt

VERSION='ct-phase-resolution/1'
RESERVE=.10
MAX_FRACTION=.50


def policy(model):
    names=list(model['phases'])
    weights=model.get('phase_error_weights',{})
    check(names and len(set(names))==len(names) and isinstance(weights,dict)
          and all(name in names and type(w) in (int,float) and 1<=w<=100
                  for name,w in weights.items()),'Invalid mineral accuracy priorities')
    return dict(version=VERSION,phases=names,weights=[float(weights.get(k,1)) for k in names])


def _moment(x):
    return np.array([x.sum(0),np.maximum(x,0.).sum(0),np.maximum(-x,0.).sum(0)])


def _evaluate(a,rules):
    stock,weights,coarse,fine,space,rest=(np.asarray(a[k],dtype=float) for k in
            ('stock','weights','coarse','fine','space','reserve'))
    n=len(stock)
    check(stock.shape==weights.shape==space.shape==rest.shape==(n,) and
          coarse.shape==fine.shape==(3,n) and n>0 and
          all(np.isfinite(x).all() for x in (stock,weights,coarse,fine,space,rest)) and
          min(stock.min(),space.min(),rest.min(),coarse[1:].min(),fine[1:].min())>=0.
          and (weights>=1).all() and (weights<=100).all(),'Invalid mineral error evidence')
    floor=rt._phase_floor(stock,rules)
    check(np.isclose(space.sum(),a['distance'],rtol=1.e-12,atol=0.) and
          np.isclose(fine[1:].sum(),a['norm'],rtol=1.e-12,atol=0.),
          'Inconsistent spatial transfer evidence')
    # Inactive cells have already passed a coarser comparison. Count their
    # absolute discrepancies again in *every* gate; never allow cancellation.
    diff=np.abs(coarse-fine)+rest
    scales=floor+rules['phase_rtol']*np.maximum(abs(coarse),abs(fine))
    span=floor+rules['spatial_rtol']*np.maximum(coarse[1:].sum(0),fine[1:].sum(0))
    scores=np.vstack((diff/scales,(space+rest)/span))*weights
    ratios=scores.max(0)
    labels=('net','positive','negative','spatial','probe')
    if 'probe' in a:
        past,now=np.asarray(a['probe'],dtype=float)
        check(past.shape==now.shape==(n,) and min(past.min(),now.min())>=0.
              and np.isfinite([past,now]).all(),'Invalid CT probe evidence')
        # If the quiet sample becomes unexpectedly active, discard this
        # candidate. The 0.1% allowance keeps roundoff from driving fallback.
        gate=2*past+.001*scales.min(0)/weights
        scores=np.vstack((scores,now/gate))
        ratios=scores.max(0)
    i=int(ratios.argmax())
    d=dict(net=float(diff[0].sum()/max(abs(fine[0]).sum(),floor.min())),
           spatial=float((a['distance']+rest.sum())/max(a['norm'],floor.min())),
           phase_ratios=ratios.tolist(),phase_index=i,peak=float(ratios[i]),
           limiting_metric=labels[scores[:,i].argmax()],
           assessment=a)
    check(np.isfinite([d['net'],d['spatial'],d['peak'],a['norm']]).all() and a['norm']>=0.,
          'Nonfinite mineral error')
    d['passed']=rt.error_ratio(d,rules)<=1.
    return d


def compare(coarse,fine,stock,rules,config,local=None):
    """Compare full order k with the proposed field. Signs are split per
    domain after integration, not gross rates over individual parcels."""
    check(coarse.shape==fine.shape and coarse.shape[1]==len(stock),'Changed transfer shape')
    rest=np.zeros_like(stock)
    if local is not None:
        check(np.array_equal(coarse[local.skip],fine[local.skip]),'Changed retained CT domains')
        rest=local.reserve
    difference=abs(fine-coarse)
    a=dict(stock=stock.tolist(),weights=config['weights'],coarse=_moment(coarse).tolist(),
           fine=_moment(fine).tolist(),space=difference.sum(0).tolist(),
           distance=float(difference.sum()),
           norm=float(abs(fine).sum()),reserve=rest.tolist())
    if local is not None:
        a['probe']=[local.record['probe_mol'],difference[local.probe].sum(0).tolist()]
    return _evaluate(a,rules)


def verify_assessment(d,rules,net):
    a=d['assessment']
    check(d==_evaluate(a,rules) and (net is None or net==a['fine'][0]),'Changed mineral error scores')


def verify_field(proof,extent):
    """Recheck the accepted member of a pair, including on a cold read."""
    d=proof['attempts'][-1]['comparison']
    if d is not None:
        a=d['assessment']
        check(_moment(extent).tolist()==a['fine'] and float(abs(extent).sum())==a['norm'],
              'Changed accepted mineral field')


def verify_policy(proof):
    config=proof['error_policy']
    names,weights=config['phases'],config['weights']
    check(len(names)==len(proof['net_mol']) and
          config==policy(dict(phases=names,phase_error_weights=dict(zip(names,weights))))
          and (max(weights)==1. or proof['reason']),'Changed phase weights')
    rows=proof['attempts']
    check(len(rows)>1 or 'local' not in proof,'Missing local comparison')
    previous=None
    for row in rows[1:]:
        check('assessment' in row['comparison'],'Missing mineral error evidence')
        a=row['comparison']['assessment']
        if previous is not None:
            check(a['coarse']==previous['fine'] and a['stock']==previous['stock'],
                  'Changed CT refinement parent')
        previous=a
        mixed=row is rows[-1] and 'local' in proof
        check(a['weights']==weights and ('probe' in a)==mixed and (mixed or not any(a['reserve'])),
              'Changed local error reservation')
    if 'local' in proof:
        check(proof['local']['probe_mol']==a['probe'][0],'Changed CT probe')
        check([r['nodes'] for r in rows[-3:]]==[4,8,16]
              and proof['local']['reserve']==rows[-1]['comparison']['assessment']['reserve'],
              'Changed local order comparison')


def _budget(fine,stock,rules,config):
    m=_moment(fine)
    floor=rt._phase_floor(stock,rules)
    phase=(floor+rules['phase_rtol']*np.min(abs(m),axis=0))/config['weights']
    total=min(rules['net_rtol']*max(abs(m[0]).sum(),floor.min()),
              rules['spatial_rtol']*max(abs(fine).sum(),floor.min()))
    return phase*RESERVE,total*RESERVE


def select(layout,coarse,fine,stock,rules,config,*,offset=0):
    """Mark owners, never individual waters. Bound the unmarked L1 tail
    simultaneously for every mineral and for both full-field norms."""
    n=layout.n_mobile
    cells=layout.cells
    delta=abs(fine-coarse)
    phase,total=_budget(fine,stock,rules,config)
    owner=delta[:n].copy()
    owner[cells]+=delta[n:]
    score=np.maximum((owner/phase).max(1),owner.sum(1)/total)
    order=np.argsort(score,kind='stable')
    tail=np.cumsum(owner[order],axis=0)
    keep=int(np.count_nonzero((tail<=phase).all(1)&(tail.sum(1)<=total)))
    if keep==n or n-keep>MAX_FRACTION*n:
        return None
    active=np.ones(n,dtype=bool)
    active[order[:keep]]=False
    # Spread extra checks across retained owners. A sample detects some
    # emerging features, it cannot prove an error bound on the entire tail.
    quiet=np.flatnonzero(~active)
    probes=quiet[offset%64::64] if len(quiet)>=64 else quiet[:0]
    active[probes]=True
    if active.sum()>MAX_FRACTION*n:
        return None
    skip=~np.r_[active,active[cells]]
    reserve=delta[skip].sum(0)
    if (reserve>phase).any() or reserve.sum()>total:
        return None
    return Local(layout,dict(version=VERSION,owners=np.packbits(active).tobytes().hex(),
                             cells=int(active.sum()),domains=int((~skip).sum()),
                             probes=probes.tolist(),probe_mol=owner[probes].sum(0).tolist(),
                             reserve=reserve.tolist()))


class Local:
    """Only 8 -> 16 on a single frozen graph. Inactive rows close at
    every second node with exactly their archived 8-parcel result."""
    def __init__(self,layout,record):
        n=layout.n_mobile
        active=np.unpackbits(np.frombuffer(bytes.fromhex(record['owners']),dtype=np.uint8))[:n].astype(bool)
        self.skip=~np.r_[active,active[layout.cells]]
        self.reserve=np.asarray(record['reserve'])
        check(record['version']==VERSION and len(active)==n and
              np.packbits(active).tobytes().hex()==record['owners'] and
              active.sum()==record['cells'] and 0<record['cells']<=MAX_FRACTION*n
              and (~self.skip).sum()==record['domains'],'Invalid local CT schedule')
        probes=np.asarray(record['probes'],dtype=int)
        check((probes>=0).all() and (probes<n).all() and active[probes].all()
              and (np.diff(probes)>0).all(),'Invalid quiet CT sample')
        owners=np.zeros(n,dtype=bool)
        owners[probes]=True
        self.probe=np.r_[owners,owners[layout.cells]]
        self.record=record
        self.cached=[]

    def retain(self,folder):
        from .ct_verification_store import hashfile,load
        for i in range(8):
            node=folder/f'node-{i}'
            check(hashfile(node/'rm.npz')==load(node/'chemical.json')['native'],
                  'Changed coarse return before reuse')
            with np.load(node/'rm.npz',allow_pickle=False) as saved:
                self.cached.append({k:saved[k][self.skip] for k in saved.files})

    def bind(self,contact,i):
        check(all(self.skip[j]==self.skip[k] for j,(k,_) in contact.pairs.items()),
              'Separated CT water pair')
        contact.local=self
        contact.controls['local']=self.record

    def fill(self,arrays,i):
        for name,a in arrays.items():
            a[self.skip]=self.cached[i//2][name] if i%2 else 0.

    def audit(self,i,delta,aq,v,ph,checks):
        if i%2:
            return (v>0).all()
        return (v[~self.skip]>0).all() and all(not x[self.skip].any() for x in (delta,aq,v,ph,checks))

    def dose(self,i,parcel):
        q=parcel.copy()
        q[self.skip]*=2 if i%2 else 0
        return q
