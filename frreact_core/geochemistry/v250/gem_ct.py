"""Prepare CT pore and contact arrays for finite-inventory GEMS input.

This module owns geometry only. No native state is accepted or advanced here.
"""
import numpy as np
from .ct_throats import Aperture, LOCAL_COMPONENT_POLICY
from .interface_domains import wall_area, Layout
from .gem_system import require
from .class_precipitation import SharedBodyCapacity
from .capacity_extension import complete_masks


def mobile_capacity(geom, projected, *, use_projected_volume, reversible_phases=None):
    """Initial nested mobile supports, excluding the independently owned film label.

    Select the reference CT or fixed-moles volume explicitly. This helper does
    not commit either choice as a physical initial state. Explicit phase policy
    replaces the historical pyroxene list; legacy plans keep their original set.
    """
    ids=geom["class_ids"]
    names=projected["phase"]
    body=geom["rock"]
    reserved=ids==geom["film_label"]
    ordinary=~(body|reserved|geom["isolated"])
    flexible=np.isin(names,geom.get("flexible_phases",["Albite","Anorthite","Microcline","Quartz"]))
    if reversible_phases is None:
        reversible=~np.isin(names,["Enstatite","Ferrosilite","Diopside"])
    else:
        reversible=np.isin(names,list(reversible_phases))
    permissions=(body[:,None]&reversible)|(ordinary[:,None]&flexible)
    pores=projected["projected_pore_m3"] if use_projected_volume else geom["pore_m3"]
    require(pores.shape==geom["count"].shape and np.isfinite(pores).all() and
            (pores>=0).all(),"Invalid initial class pore volume")
    rock=pores[:,body].sum(axis=1)
    other=pores[:,ordinary].sum(axis=1)
    available=np.column_stack([rock+other,rock])
    masks=np.zeros((len(rock),2,len(names)),dtype=bool)
    masks[:,1]=((rock>0)&(other>0))[:,None] & (reversible&~flexible)
    stock=projected["initial_mol"]
    vm=projected["vm_m3_mol"]
    require(not np.any(stock[rock==0]),"Dry or absent rock has reactive stock")
    # Only rock contains the initial mobile minerals. Dissolution therefore
    # restores both the total and the rock-restricted volume.
    released=np.repeat((stock*vm)[:,None,:],2,axis=1)
    shared=SharedBodyCapacity(stock,released,available,masks,vm)
    return complete_masks(shared,pores,permissions)


def _discharge_axis(boundary):
    """Return the ZYX axis index joining the opposite inlet and outlet faces."""
    require(isinstance(boundary, dict) and boundary.get('mode') in ('discharge', 'pressure'),
            'Invalid CT boundary mode')
    faces = []
    for name in ('inlet', 'outlet'):
        value = boundary.get(name)
        require(isinstance(value, str) and len(value) == 2
                and value[0].lower() in 'xyz' and value[1] in '+-',
                'Invalid CT boundary face')
        faces.append((value[0].lower(), value[1]))
    axis, inlet_sign = faces[0]
    require(faces[1] == (axis, '+' if inlet_sign == '-' else '-'),
            'CT inlet and outlet are not opposite faces')
    return 'zyx'.index(axis)


def _grid_zyx(model):
    grid = model.get('grid') or {}
    if grid.get('shape_zyx') is not None:
        dims = [int(x) for x in grid['shape_zyx']]
    else:
        dims = [grid.get('nz'), grid.get('ny'), grid.get('nx')]
    require(len(dims) == 3 and all(type(x) is int and x > 0 for x in dims),
            'Invalid CT reaction grid')
    return tuple(dims)


def prepare_geometry(labels, model, *, film, factor=None):
    source=model["ct_source"]
    frame=source["coordinate_frame"]
    dims=_grid_zyx(model)
    native=tuple(source["native_shape_zyx"])
    if factor is None:
        ratios=[n//c if n%c==0 else -1 for n,c in zip(native,dims)]
        require(len(native)==3 and len(set(ratios))==1 and ratios[0]>=1,
                "Invalid CT grid factor")
        factor=ratios[0]
    require(frame["axis_order"]=="ZYX" and labels.dtype==np.uint8 and
            labels.shape==native and type(factor) is int and factor>=1 and
            all(n==c*factor for n,c in zip(native,dims)),"Unexpected CT grid")
    materials=model["materials"]
    ids=[int(m["label"]) for m in materials]
    require(ids==sorted(set(ids)) and set(map(str,ids))==set(source["class_voxel_counts"]),
            "Duplicate or unknown CT material")
    spacing=np.array(frame["spacing_m_xyz"])[::-1]
    require(spacing.shape==(3,) and np.all(np.isfinite(spacing)&(spacing>0)),"Invalid spacing")
    unit=float(spacing.prod())
    shape=dims
    def count(k):
        return (labels==k).reshape(dims[0],factor,dims[1],factor,dims[2],factor).sum(axis=(1,3,5)).ravel()
    counts=np.column_stack([count(i) for i in ids])
    require(np.all(counts.sum(axis=1)==factor**3) and all(
        int(n)==source["class_voxel_counts"][str(k)] for k,n in zip(ids,counts.sum(axis=0))),
        "CT class counts differ from measured source")
    roles=np.array([m["material_kind"] for m in materials])
    phi=np.array([m["porosity"] for m in materials])
    require(set(roles)<={"pore","fill","rock","dense"} and np.all((phi>=0)&(phi<=1)),
            "Unexpected class or porosity")
    resolved=[i for i,r in zip(ids,roles) if r in ("pore","fill")]
    walls=[i for i,r in zip(ids,roles) if r in ("rock","dense")]
    if "film_phases" in model and model["film_phases"] is not None:
        film_phases=set(model["film_phases"])
    else:
        film_phases=set(("Anhydrite","Halite"))
    require(len(film_phases)>0,"Missing film phases")
    targets=[i for i,m in zip(ids,materials) if set(m["restricted_precipitation_phases"])==film_phases]
    require(len(targets)==1 and targets[0] in resolved and all(
        (i==targets[0])==bool(m["restricted_precipitation_phases"]) for i,m in zip(ids,materials)),
        "Expected one restricted film")
    target=targets[0]
    site=ids.index(target)
    require(roles[site]=="fill" and phi[site]==1,"Expected reopened film support")
    axis=_discharge_axis(model["boundary"])
    volume=counts*unit
    water=volume*phi
    pore=water.sum(axis=1)
    require(np.isclose(pore.sum(),model["pore_volume_m3"],rtol=1.e-13,atol=0.),"Pore mismatch")
    area=wall_area(labels,factor,spacing,target,walls)
    layout=Layout.create(pore,water[:,site],area,**film)
    mobile,thin=layout.split(layout.volume_m3)
    by_class=water.copy()
    by_class[layout.cells,site]-=thin
    require(np.all(by_class>=0) and np.allclose(by_class.sum(axis=1),mobile,rtol=1.e-13,atol=0.),
            "Film water double counted")
    throat=Aperture.compile(labels,factor,ids,resolved,target,axis=axis,policy=LOCAL_COMPONENT_POLICY)
    require(np.all(throat.throat_count+throat.body_count<=counts[:,site]) and
            np.isclose(throat.throat_count.sum()/counts[:,site].sum(),
                       materials[site]["throat_fraction"],rtol=1.e-12,atol=0.),
            "Original aperture not recovered")
    # Use the shared set of pore and flexible permissions, independent of CT class number.
    if "flexible_phases" in model and model["flexible_phases"] is not None:
        flexible=set(model["flexible_phases"])
    else:
        flexible=set(("Albite","Anorthite","K-Feldspar","Quartz"))
    for m in materials:
        sites={k for k,v in m["phase_rules"].items() if v["site"] is not None}
        if m["material_kind"] in ("pore","fill"):
            require(sites-set(m["restricted_precipitation_phases"])==flexible,
                    "Unexpected non-rock growth permission")
        if m["material_kind"]=="dense":
            require(not sites,"Unexpected reactive dense class")
    active=roles=="rock"
    isolated=roles=="dense"
    return dict(shape_zyx=np.array(shape),class_ids=np.array(ids),class_roles=roles,
                voxel_m3=np.array(unit),count=counts,rock=active,isolated=isolated,
                pore_m3=water,mobile_by_class_m3=by_class,mobile_m3=mobile,
                film_m3=thin,film_parent=layout.cells,film_label=np.array(target),
                wall_area_m2=area,wet_area_m2=layout.area_m2,exchange_m3_s=layout.exchange_m3_s,
                resolved_through_m3=throat.through_count*unit,
                throat_m3=throat.throat_count*unit,selected_body_m3=throat.body_count*unit,
                port_sha256=np.array(throat.port_sha256()),solid_m3=volume*(1.-phi),
                flexible_phases=sorted(flexible))


def project_stocks(geom, *, rock, table, feed):
    """Preserve P moles and quantify the specific volume discrepancy per site."""
    active=geom["solid_m3"]*geom["rock"]
    isolated=geom["solid_m3"]*geom["isolated"]
    require(np.isclose(active.sum(),rock["pools"]["accessible"]["volume_m3"],rtol=1.e-12,atol=0.)
            and np.isclose(isolated.sum(),rock["pools"]["isolated"]["volume_m3"],rtol=1.e-12,atol=0.),
            "Different precursor volume")
    fractions=active/active.sum()
    dense=isolated/isolated.sum() if isolated.sum()>0 else isolated
    share=fractions.sum(axis=1)
    names=list(rock["mapped_mol"])
    prior=np.array([rock["mapped_mol"][k] for k in names])
    require(np.isfinite(prior).all() and np.all(prior>=0),"Invalid finite stock")
    records={r["key"]:r for r in table["species"] if r["state"]=="Solid"}
    vm=np.array([records[k]["V_m3_mol"] for k in names])
    require(np.isclose(vm@prior,rock["new_active_m3"],rtol=1.e-13,atol=0.),"Wrong volume table")
    excess=fractions*(vm@prior-rock["old_active_m3"])
    concentration=feed["mol_per_m3"]
    amounts=np.array(list(concentration.values()))
    volumes=np.r_[geom["mobile_m3"],geom["film_m3"]]
    require(np.isfinite(amounts).all() and np.all(amounts>0) and np.all(volumes>0),"Invalid CT water")
    return dict(phase=np.array(names),vm_m3_mol=vm,initial_mol=share[:,None]*prior,
                rock_fraction=fractions,dense_fraction=dense,volume_difference_m3=excess,
                projected_pore_m3=geom["pore_m3"]-excess,
                water_components=np.array(list(concentration)),water_mol=volumes[:,None]*amounts,
                free_water_kg=volumes*feed["free_water_kg_m3"])
