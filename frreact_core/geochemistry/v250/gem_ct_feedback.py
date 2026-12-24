"""Map a fixed-moles CT projection to the shared material and Darcy operators."""
from dataclasses import replace

import numpy as np

from .capacity_extension import ReactionOwners
from .class_material import MaterialState
from .gem_system import require


def material_from_projection(geom, table, config, *, aliases, dissolution_only,
                             film_phases=None, body_ids=None, permissions=None):
    ids = tuple(map(str,geom['class_ids']))
    base_phases = tuple(geom['phase'])
    if permissions is not None:
        blocked = [k for k in base_phases if permissions.get(k) == 'precipitate_only']
        require(not blocked,
                'CT 模型 · 矿相 ' + (blocked[0] if blocked else '') +
                ' · permission 仅沉淀相在当前原生 CT 算子中没有独立库存保护'
                '（原生仅支持 -dissolve_only），禁止发布正式输运包；'
                '请在模型编辑器改为平衡相/仅溶解相，或仅在单格预览使用')
    if film_phases is None:
        film_phases = ('Anhydrite','Halite')
    film_phases = tuple(film_phases)
    require(all(isinstance(k,str) and k for k in film_phases) and len(set(film_phases))==len(film_phases)
            and not (set(base_phases)&set(film_phases)),
            'Invalid film phase declaration')
    phases = base_phases + film_phases
    nbase = len(base_phases)
    vm = {r['key']:r.get('V_geometry_m3_mol',r['V_m3_mol']) for r in table['species'] if r['state']=='Solid'}
    volumes = np.array([vm[k] for k in phases])
    require(np.array_equal(geom['vm_m3_mol'],volumes[:nbase]),'Solid reference volumes changed')
    volume = geom['count']*geom['voxel_m3']
    pore = geom['projected_pore_m3']
    rows = [config['classes'][str(int(i))] for i in ids]
    exp = np.array([r['material'].get('permeability_exponent') or 0. for r in rows])
    k0 = np.array([r['K_m2'] for r in rows])
    # Retain the original class power law, including the initial specific-volume shift.
    for j in range(len(ids)):
        selected = geom['pore_m3'][:,j]>0
        if selected.any():
            ratio = pore[selected,j]/geom['pore_m3'][selected,j]
            require(np.allclose(ratio,ratio[0],rtol=1.e-13,atol=0.),'Nonuniform projected class')
            k0[j] *= ratio[0]**exp[j]
    shares = geom['rock_fraction']
    norm = shares.sum(axis=1,keepdims=True)
    share = np.divide(shares,norm,out=np.zeros_like(shares),where=norm>0)
    stock = np.zeros((*volume.shape,len(phases)))
    if 'class_stock_mol' in geom:
        stock[:,:,:nbase] = geom['class_stock_mol']
    else:
        stock[:,:,:nbase] = share[:,:,None]*geom['initial_mol'][:,None,:]
    require(np.allclose(stock.sum(axis=1)[:,:nbase],geom['initial_mol'],rtol=1.e-14,atol=0.),
            'Invalid class inventory')
    priority = np.full(stock.shape[1:],-1,dtype=int)
    weights = np.zeros_like(priority,dtype=float)
    rules = config['class_model']['precipitation']
    for j,name in enumerate(phases):
        if name in dissolution_only:
            continue
        for cid,rule in rules[aliases.get(name,name)].items():
            priority[ids.index(cid),j] = rule['priority']
            weights[ids.index(cid),j] = rule['weight']
    target = ids.index(str(int(geom['film_label'])))
    bounded = tuple((phases.index(k),target) for k in film_phases)
    film_columns = slice(nbase, len(phases))
    require(np.all(weights[target, film_columns]>0)
            and np.count_nonzero(weights[:, film_columns])==len(film_phases),
            'Unexpected permissions for target solids')
    reactive = (weights>0)|((stock>0).any(axis=0))
    body_ids = (('2','3') if body_ids is None else tuple(str(x) for x in body_ids))
    require(len(body_ids)>0 and len(set(body_ids))==len(body_ids)
            and set(body_ids)<=set(ids), 'Invalid shared rock body classes')
    return MaterialState(ids,phases,volume,volumes,pore,stock,np.zeros_like(stock),
                         np.where(pore>0,volume,0.),reactive,np.ones_like(reactive),priority,
                         weights,bounded,exp,k0,stock.copy(),body_ids)


def contact_owners(material,layout,target,dry=None):
    """Keep the inventory of closed films in its original solid class."""
    if dry is not None and len(dry):
        require(not np.intersect1d(dry,layout.cells).size,'Dry owner has a film')
        site=material.ids.index(str(target))
        locked=material.fixed_stock.copy()
        locked[dry,site]=material.stock[dry,site]
        material=replace(material,fixed_stock=locked)
    return ReactionOwners.from_material(material,layout,target)


def apply_domains(material, layout, target, returned, *, delta=None,dry=None):
    """A failed native candidate never updates the inherited material."""
    owners = contact_owners(material,layout,target,dry)
    shared = owners.shared_body_capacity()
    require(returned.shape==shared.stock.shape and np.all(np.isfinite(returned)) and
            (returned>=0).all(),'Invalid native return')
    if delta is not None:
        require(delta.shape==shared.stock.shape and np.array_equal(shared.stock+delta,returned),
                'Stock does not match reaction extent')
        released,occupied,gap = shared.balance_delta(delta)
    else:
        released,occupied,gap = shared.balance(returned)
    eps = 96*np.finfo(float).eps
    require(np.all(gap>=-eps*(shared.available_m3+released)),'Shared volume violated')
    allocated = owners.redistribute_stock(returned,delta=delta)
    candidate = replace(material,stock=allocated)
    restored = contact_owners(candidate,layout,target,dry).stock()
    require((abs(restored-returned)<=eps*np.maximum(shared.stock,returned)).all(),
            'Domain or phase inventory mismatch')
    before = material.pore().sum(axis=1)
    expected = ((returned-shared.stock) if delta is None else delta)@material.vm
    n = layout.n_mobile
    change = expected[:n].copy()
    change[layout.cells] += expected[n:]
    require((abs(candidate.pore().sum(axis=1)+change-before)<=eps*material.volume.sum(axis=1)).all(),
            'Solid and pore volumes do not close')
    ratio = np.divide(occupied,shared.available_m3+released,out=np.zeros_like(gap),
                      where=(shared.available_m3+released)>0)
    return candidate, ratio
