"""Serial verification column with reference carrier volumes (no CT input)."""
from copy import deepcopy
from math import fsum, isfinite

from .gem_system import fingerprint, require


def mix(a, b, fraction):
    return {k:a.get(k,0.)*(1-fraction)+b.get(k,0.)*fraction
            for k in sorted(a.keys() | b.keys()) if a.get(k,0.) or b.get(k,0.)}


def advance(state, layout, feed, dt, reference_flow, species, react=None):
    """One conservative explicit upwind step and pairwise film exchange.

    Each row stores mol per kg reference carrier, 1000 kg/m³. A prescribed
    gradient drives series conductances. Reaction updates hydraulic porosity
    for the next step. This approximation does not solve pressure storage.
    """
    n = layout.n_mobile
    parent = state['rows']
    result = deepcopy(state)
    rows = result['rows']
    phi = result['porosity']
    k = result['relative_k']
    require(len(parent)==len(layout.volume_m3) and len(phi)==len(k)==n and n>0
            and dt>0 and reference_flow>=0 and all(0<x<1 for x in phi)
            and all(x>0 for x in k),'Invalid column or interval')
    q = reference_flow*n/fsum(1/x for x in k)
    weight = layout.volume_m3*1000.
    require(q*dt<=min(layout.volume_m3[:n]),'Advection CFL exceeded')
    require(all(isfinite(x) and x>=0 for x in feed.values()) and not feed.get('Ti'),
            'Invalid feed or mobile Ti')
    def totals(cells):
        inventory = {}
        for mass,row in zip(weight,cells,strict=True):
            for e,x in row['water'].items():
                inventory[e] = inventory.get(e,0.)+mass*x
            for mineral,x in row['stock'].items():
                for e,v in species[mineral]['atoms'].items():
                    inventory[e] = inventory.get(e,0.)+mass*v*x
        return inventory
    before = totals(parent)
    for i in range(n):
        upstream = parent[i-1]['water'] if i else feed
        rows[i]['water'] = mix(parent[i]['water'],upstream,q*dt/layout.volume_m3[i])
    for j,i in enumerate(layout.cells):
        f = n+j
        m = layout.exchange_m3_s[j]*dt*1000
        require(0<=m*(1/weight[i]+1/weight[f])<=1,'Film exchange CFL exceeded')
        a,b = rows[i]['water'],rows[f]['water']
        rows[i]['water'],rows[f]['water'] = mix(a,b,m/weight[i]),mix(b,a,m/weight[f])
    owner = list(range(n))+list(layout.cells)
    if react:
        for j,row in enumerate(rows):
            i = owner[j]
            water,stock = react(j,deepcopy(row))
            require(stock.keys()==row['stock'].keys() and not water.get('Ti')
                    and all(isfinite(x) and x>=0 for x in (*water.values(),*stock.values())),
                    'Invalid phase permission, inventory or mobile Ti')
            dv = fsum((x-row['stock'][name])*species[name]['V_m3_mol'] for name,x in stock.items())
            phi[i] -= dv*weight[j]/state['bulk_m3'][i]
            require(0<phi[i]<1,'Pore capacity exceeded')
            k[i] = state['relative_k'][i]*(phi[i]/state['porosity'][i])**3
            row.update(water=water,stock=stock)
    after = totals(rows)
    ledger = {}
    for e in sorted(before.keys()|after.keys()|feed.keys()):
        source = feed.get(e,0.)*q*dt*1000
        sink = parent[n-1]['water'].get(e,0.)*q*dt*1000
        residual = after.get(e,0.)-before.get(e,0.)-source+sink
        require(abs(residual)<=1e-12+1e-11*abs(after.get(e,0.)),f'Column imbalance {e}')
        ledger[e] = dict(before=before.get(e,0.),after=after.get(e,0.),
                         inlet=source,outlet=sink,residual=residual)
    result.update(time_s=state['time_s']+dt,parent=fingerprint(state))
    return result,dict(q_m3_s=q,ledger=ledger)
