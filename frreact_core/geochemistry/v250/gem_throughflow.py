"""Audit advective paths and water delivery separately from local reactions."""
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import breadth_first_order

from .gem_system import require


def spanning(graph,shape,inlet,outlet):
    """Follow signed *advective* edges only. Diffusion cannot certify throughflow."""
    n=len(graph.water_m3)
    a,b,q=graph.internal_from,graph.internal_to,graph.internal_q_m3_s
    cells,faces,ports=graph.boundary_cell,graph.boundary_face,graph.boundary_outward_q_m3_s
    require(np.prod(shape)==n and inlet[0]==outlet[0] and {inlet[1],outlet[1]}=={'-','+'}
            and np.isfinite(q).all() and (q>0.).all() and np.isfinite(ports).all(),
            'Unknown CT boundary orientation or rates')
    axis='zyx'.index(inlet[0])
    layer=np.unravel_index(np.arange(n),shape)[axis]
    if inlet[1]=='+':
        layer=shape[axis]-1-layer
    source=(faces==inlet)&(ports<0)
    sink=(faces==outlet)&(ports>0)
    require(source.any() and sink.any() and (layer[cells[source]]==0).all() and
            (layer[cells[sink]]==shape[axis]-1).all(),'Wrong advective ports')
    rows=np.r_[a,np.full(source.sum(),n),cells[sink]]
    cols=np.r_[b,cells[source],np.full(sink.sum(),n+1)]
    edges=csr_matrix((np.ones(len(rows)),(rows,cols)),shape=(n+2,n+2))
    reach=breadth_first_order(edges,n,return_predecessors=False)
    drain=breadth_first_order(edges.T.tocsr(),n+1,return_predecessors=False)
    active=np.zeros(n+2,dtype=bool)
    active[np.intersect1d(reach,drain)]=True
    require(active[n] and active[n+1],'No directed path through the CT sample')
    active=active[:n]
    require((abs(layer[a]-layer[b])<=1).all(),'Nonlocal advective shortcut')
    net=-ports[faces==inlet].sum()
    end=ports[faces==outlet].sum()
    cross=np.bincount(np.minimum(layer[a],layer[b]),weights=q*(layer[b]-layer[a]),
                      minlength=shape[axis])[:-1]
    require(len(cross)>0 and net>0 and abs(net-end)<=1.e-5*net and
            (abs(cross-net)<=1.e-5*net).all(),'Inconsistent CT section discharge')
    return dict(model='directed-ct-sections/1',inlet=inlet,outlet=outlet,
                net_inlet_m3_s=float(net),net_outlet_m3_s=float(end),
                section_m3_s=cross.tolist(),through_cells=int(active.sum()),cells=n,
                through_water_fraction=float(graph.water_m3[active].sum()/graph.water_m3.sum()),
                reverse_boundary_m3_s=float(ports[(faces==inlet)&(ports>0)].sum()
                    -ports[(faces==outlet)&(ports<0)].sum()))


def delivery(grid,graph,flux,dt):
    boundary=grid.initial['boundary']
    proof=spanning(graph,tuple(grid.g['shape_zyx']),boundary['inlet'],boundary['outlet'])
    feed=flux['inlet_mol'][0]*grid.mass
    produced=flux['outlet_mol'][0]*grid.mass
    vol=proof['net_inlet_m3_s']*dt
    mass={r['key']:r['mass_kg_mol'] for r in grid.table['species'] if r['state']=='Solid'}
    rock=sum(mass[k]*v for k,v in grid.p['initial_mol'].items())
    gross=-graph.boundary_outward_q_m3_s[graph.boundary_outward_q_m3_s<0.].sum()
    expected=grid.vectors[flux['bath']][0]*grid.mass*1000*gross*dt
    require(rock>0 and feed>0 and produced>0 and np.isclose(feed,expected,rtol=1.e-9,atol=0.),
            'Inconsistent transported water delivery')
    proof.update(elapsed_s=dt,net_volume_m3=float(vol),
                 turnover=float(vol/graph.water_m3.sum()),feed_water_kg=float(feed),
                 outlet_water_kg=float(produced),initial_rock_kg=float(rock),
                 inlet_water_per_initial_rock=float(feed/rock))
    return proof


def replacement(before,after):
    """Same coarse cell AND material class. A volume overlap, not a texture proof."""
    v0=before.initial_stock*before.vm
    v=after.stock*after.vm
    loss=np.maximum(v0-v,0.).sum(2)
    gain=np.where(v0==0.,v,0.).sum(2)
    overlap=np.minimum(loss,gain)
    return dict(primary_loss_m3=float(loss.sum()),new_phase_m3=float(gain.sum()),
                co_located_m3=float(overlap.sum()),initial_solid_m3=float(v0.sum()),
                co_located_fraction=float(overlap.sum()/v0.sum()) if v0.sum() else 0.,
                co_located_cells=int((overlap>0).any(1).sum()))
