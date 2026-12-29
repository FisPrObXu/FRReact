"""Transient saturated storage relaxation with explicit reservoir exchange.

The input is the post-reaction water and solute inventory at fixed new pore
volume and local pressure. Darcy mass conductances are frozen over the
relaxation step. Pressure and advected solutes are solved conservatively.
"""
from .petsc_coupling import linear_world
from dataclasses import dataclass
from math import fsum
from time import perf_counter

import numpy as np
from scipy.sparse import coo_matrix, diags
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import cg, spsolve, spsolve_triangular


# Direct factorization becomes expensive on a full 50^3 connected rock.
MULTIGRID_CELLS = 50**3


@dataclass(frozen=True)
class Relaxation:
    pressure_Pa: np.ndarray
    water_kg: np.ndarray
    solute_mol: np.ndarray
    internal_transfer_kg: np.ndarray
    boundary_transfer_kg: np.ndarray
    boundary_components_mol: np.ndarray
    maximum_eos_mass_residual_kg: float
    iterations: int
    timing: dict | None = None
    transport_pressure: np.ndarray | None = None
    transport_pressure_tail: np.ndarray | None = None


def _two_sum(x, y):
    """Return the rounded sum and the part lost in that addition (TwoSum)."""
    total = x + y
    y_high = total - x
    return total, (x - (total - y_high)) + (y - y_high)


def pressure_order(pressure, tail=None, *, descending=False):
    """Order by the same pressure expansion that generated the face fluxes."""
    high = -pressure if descending else pressure
    if tail is None:
        return np.argsort(high, kind='stable')
    return np.lexsort((-tail if descending else tail, high))


def _pressure_increment(jac, error, timing, *, force_direct=False):
    """Solve the same symmetric Jacobian before the existing Newton line search."""
    start=perf_counter()
    if linear_world() is not None:
        step, record = linear_world().solve(jac,-error,'storage_pressure_increment',symmetric=True)
        timing['krylov_iterations'] += record['max_iterations']
        timing.setdefault('petsc_solves', []).append(record)
        timing['linear_solve_s'] += perf_counter()-start
        return step
    if not force_direct and jac.shape[0]>=MULTIGRID_CELLS:
        try:
            from pyamg import ruge_stuben_solver
        except ImportError:
            timing['multigrid_unavailable']+=1
        else:
            iterations=0

            def count(_):
                nonlocal iterations
                iterations+=1

            matrix=jac.tocsr()
            setup=perf_counter()
            hierarchy=ruge_stuben_solver(matrix,max_coarse=500)
            timing['multigrid_setup_s']+=perf_counter()-setup
            step,info=cg(matrix,-error,M=hierarchy.aspreconditioner(),rtol=1e-11,atol=0.,maxiter=400,callback=count)
            timing['krylov_iterations']+=iterations
            if info==0 and np.isfinite(step).all():
                timing['multigrid_solves']+=1
                timing['linear_solve_s']+=perf_counter()-start
                return step
            timing['direct_fallbacks']+=1
    step=spsolve(jac.tocsc(),-error,permc_spec='MMD_AT_PLUS_A')
    timing['direct_solves']+=1
    timing['linear_solve_s']+=perf_counter()-start
    return step


def conductances(permeability_m2, spacing_zyx_m, viscosity_Pa_s, open_x):
    """Harmonic finite-volume cell conductance on a declared coarse grid."""
    k=np.asarray(permeability_m2,float)
    spacing=np.asarray(spacing_zyx_m,float)
    if (k.ndim!=3 or spacing.shape!=(3,) or not np.all(np.isfinite(k)&(k>0))
            or not np.all(np.isfinite(spacing)&(spacing>0))
            or not np.isfinite(viscosity_Pa_s) or viscosity_Pa_s<=0):
        raise ValueError('Define positive hydraulic conductivity and physical spacing')
    nodes=np.arange(k.size).reshape(k.shape)
    a,b,t=[],[],[]
    volume=float(np.prod(spacing))
    for axis,length in enumerate(spacing):
        lower=tuple(slice(None,-1) if d==axis else slice(None) for d in range(3))
        upper=tuple(slice(1,None) if d==axis else slice(None) for d in range(3))
        a.append(nodes[lower].ravel())
        b.append(nodes[upper].ravel())
        t.append((2*volume/(viscosity_Pa_s*length**2*(1/k[lower]+1/k[upper]))).ravel())
    boundary=np.r_[nodes[...,0].ravel(),nodes[...,-1].ravel()] if open_x else np.empty(0,int)
    boundary_t=2*volume*k.ravel()[boundary]/(viscosity_Pa_s*spacing[2]**2)
    return np.concatenate(a),np.concatenate(b),np.concatenate(t),boundary,boundary_t


def hydraulic_labels(n, a, b, conductance):
    """Label open contacts. Explicit zeros in a face stencil are not edges."""
    if not np.all(np.isfinite(conductance) & (conductance >= 0.)):
        raise ValueError('Invalid internal hydraulic conductance')
    keep = conductance > 0.
    graph = coo_matrix((np.ones(np.count_nonzero(keep), bool), (a[keep], b[keep])),
                       shape=(n, n)).tocsr()
    return connected_components(graph, directed=False)


def _sealed_reference(water, initial, edges):
    """Local origin for each pocket, in units of the bulk modulus.

    Sum w_i exp(p_eq - p_i) = sum w_i within each sealed component.
    Centering preserves the small gradients needed for finite-time transfer.
    """
    a, b, g, ports, exterior = edges
    if not np.all(np.isfinite(exterior) & (exterior >= 0.)):
        raise ValueError('Invalid exterior hydraulic conductance')
    count, group = hydraulic_labels(len(water), a, b, g)
    sealed = np.ones(count, bool)
    sealed[group[ports[exterior > 0.]]] = False
    ids = np.flatnonzero(sealed[group])
    if not ids.size:
        return None
    _, first, local = np.unique(group[ids], return_index=True, return_inverse=True)
    w = water[ids]
    mass = np.bincount(local, weights=w)
    # Use an actual member as origin, so a singleton needs no arithmetic shift.
    center = initial[ids[first]][local]
    relative = initial[ids] - center
    shift = -np.log1p(np.bincount(local, weights=w*np.expm1(-relative))/mass)
    return ids, ids[first], center + shift[local], relative - shift[local]


def relax(volume_m3, water_kg, solute_mol, pressure_Pa, edges, *,
          duration_s, bulk_modulus_Pa, pressure_floor_Pa, reference_pressure_Pa,
          reservoir_pressure_Pa=None,reservoir_mol_kg=None,
          relative_mass_tolerance=2e-11,newton_iteration_limit=20):
    """Backward-Euler pressure diffusion and conservative implicit upwind exchange.

    Boundary transfers are positive outward. Boundary endmembers are in mol
    per kg of mobile solvent. The EOS uses each post-reaction local density.
    """
    start=perf_counter()
    timing=dict(direct_solves=0,multigrid_solves=0,direct_fallbacks=0,multigrid_unavailable=0,
                krylov_iterations=0,multigrid_setup_s=0.,linear_solve_s=0.)
    volume,water,p0=(np.asarray(x,float) for x in (volume_m3,water_kg,pressure_Pa))
    stock=np.asarray(solute_mol,float)
    n=len(water)
    if (volume.shape!=water.shape or p0.shape!=water.shape or stock.ndim!=2 or stock.shape[0]!=n
            or not np.all(np.isfinite(volume)&(volume>0)&np.isfinite(water)&(water>0))
            or not np.isfinite(stock).all()
            or not np.all(np.isfinite(p0)&(p0>=pressure_floor_Pa))
            or not all(np.isfinite(x) and x>0 for x in
                       (duration_s,bulk_modulus_Pa,pressure_floor_Pa,reference_pressure_Pa))):
        raise ValueError('Invalid dynamic storage state or liquid domain')
    if (not np.isfinite(relative_mass_tolerance) or not 1e-14 <= relative_mass_tolerance <= 2e-10
            or type(newton_iteration_limit) is not int or not 2 <= newton_iteration_limit <= 100):
        raise ValueError('Invalid pressure residual tolerance or iteration limit')
    a,b,conductance,boundary,boundary_conductance=edges
    density=water/volume
    mass_coeff=duration_s*conductance*np.sqrt(density[a]*density[b])
    port_coeff=duration_s*boundary_conductance*density[boundary]
    if len(boundary):
        external=np.broadcast_to(np.asarray(reservoir_pressure_Pa,float),(len(boundary),))
        endmember=np.broadcast_to(np.asarray(reservoir_mol_kg,float),(len(boundary),stock.shape[1]))
        if not np.all(np.isfinite(external)&(external>=pressure_floor_Pa)) or not np.isfinite(endmember).all():
            raise ValueError('Open storage requires explicit reservoir pressure and dissolved composition')
    else:
        external=np.empty(0)
        endmember=np.empty((0,stock.shape[1]))
    # Solve absolute pressure in a reduced coordinate to keep gradients precise.
    scale=bulk_modulus_Pa
    initial=(p0-reference_pressure_Pa)/scale
    ext=(external-reference_pressure_Pa)/scale
    internal=mass_coeff*scale
    port=port_coeff*scale
    d=np.bincount(np.r_[a,b,boundary],weights=np.r_[internal,internal,port],minlength=n)
    lap=coo_matrix((np.r_[d,-internal,-internal],(np.r_[np.arange(n),a,b],np.r_[np.arange(n),b,a])),
                  shape=(n,n)).tocsr()
    timing['operator_wall_s']=perf_counter()-start

    def transfers(p, tail):
        difference=p[a]-p[b]
        drop=p[boundary]-ext
        if tail is not None:
            difference+=tail[a]-tail[b]
            drop+=tail[boundary]
        flux=internal*difference
        exchange=port*drop
        div=(np.bincount(a,weights=flux,minlength=n)-np.bincount(b,weights=flux,minlength=n)
             +np.bincount(boundary,weights=exchange,minlength=n))
        return flux,exchange,div

    def displacement(p, tail):
        return p-initial if tail is None else (p-initial)+tail

    def residual(p, tail):
        return water*np.expm1(displacement(p,tail))+transfers(p,tail)[2]

    pressure_offset=0.
    pressure=initial.copy()
    tail=None
    pockets = _sealed_reference(water, initial, edges)
    if pockets is not None:
        ids, _, offset, relative = pockets
        pressure_offset = np.zeros_like(initial)
        pressure_offset[ids] = offset
        initial[ids] = relative
        pressure[ids] = 0.
    def damped_update(step, norm, *, compensated=False):
        damping=1.
        while damping>=1/256:
            if compensated or tail is not None:
                trial,low=_two_sum(pressure,damping*step)
                if tail is not None:
                    trial,low=_two_sum(trial,low+tail)
            else:
                trial,low=pressure+damping*step,None
            if (np.all(np.isfinite(trial)) and np.max(displacement(trial,low))<1.
                    and np.max(np.abs(residual(trial,low))/water)<norm):
                return trial,low
            damping*=.5
        return None

    for iterations in range(1,newton_iteration_limit+1):
        err=residual(pressure,tail)
        norm=float(np.max(np.abs(err)/water))
        if norm<=relative_mass_tolerance:
            break
        jac=lap+diags(water*np.exp(displacement(pressure,tail)))
        multigrid_before=timing['multigrid_solves']
        step=_pressure_increment(jac,err,timing)
        trial=damped_update(step,norm)
        if trial is None and timing['multigrid_solves']>multigrid_before:
            timing['direct_fallbacks']+=1
            step=_pressure_increment(jac,err,timing,force_direct=True)
            trial=damped_update(step,norm)
        if trial is None and tail is None:
            # A tiny pressure update can still move appreciable mass on a
            # highly conductive face. Retry the same Newton step retaining
            # its lost low bits. Use the actual transport fluxes in the test.
            trial=damped_update(step,norm,compensated=True)
            if trial is not None:
                timing['pressure_compensation']=dict(
                    method='two-sum/1',iteration=iterations,stalled_relative=norm,
                    target=relative_mass_tolerance,worst_cell=int(np.argmax(np.abs(err)/water)))
        if trial is None:
            raise ValueError(f'Storage redistribution stalled at relative mass residual {norm:.6g} (target {relative_mass_tolerance:.6g})')
        pressure,tail=trial
    else:
        raise ValueError('Storage redistribution did not converge')

    flux,port_out,div=transfers(pressure,tail)
    final_error=water*np.expm1(displacement(pressure,tail))+div
    if not np.all(np.isfinite(final_error) & (np.abs(final_error)/water<=relative_mass_tolerance)):
        raise ValueError('Storage fluxes fail the per-cell EOS mass check')
    if tail is not None:
        proof=timing['pressure_compensation']
        proof.update(final_relative=float(np.max(np.abs(final_error)/water)),
                     final_iteration=iterations,max_tail=float(np.max(np.abs(tail))))
        if timing.get('petsc_solves'):
            timing['petsc_solves'][-1]['pressure_compensation']=proof
    final_water=water-div
    final_pressure=reference_pressure_Pa+scale*(pressure_offset+pressure)
    if pockets is not None:
        isolated = ids[d[ids] == 0.]
        final_pressure[isolated] = p0[isolated]
    if np.any(final_water<=0) or np.any(final_pressure<pressure_floor_Pa):
        raise ValueError('Storage redistribution left the declared saturated liquid state')
    transport_start=perf_counter()
    final_stock,boundary_solutes=advect_mass(stock,water,final_water,a,b,flux,boundary,port_out,endmember,
                                           reduced_pressure=pressure,pressure_tail=tail)
    timing.update(solute_transport_wall_s=perf_counter()-transport_start,wall_s=perf_counter()-start)
    return Relaxation(final_pressure,final_water,final_stock,flux,port_out,boundary_solutes,
                      float(np.max(np.abs(final_error))),iterations,timing,pressure,tail)


def _bath_diagonal(n, a, b, ports, internal, boundary):
    """Sum incident conductances before rounding each static Laplacian diagonal.

    A rounding error here multiplies the full potential in the matrix product,
    whereas each physical face uses only a potential difference.
    """
    incident = [[] for _ in range(n)]
    for i, j, weight in zip(a, b, internal, strict=True):
        incident[i].append(weight)
        incident[j].append(weight)
    for i, weight in zip(ports, boundary, strict=True):
        incident[i].append(weight)
    return np.fromiter(map(fsum, incident), dtype=float, count=n)


def equilibrated_bath(volume_m3, water_kg, solute_mol, provisional_pressure_Pa, edges, *,
                      bulk_modulus_Pa, bath_pressure_Pa, bath_mol_kg, relative_mass_tolerance):
    """Project an initial saturated state to its connected hydrostatic bath.

    The unknown is an integrated Darcy potential. Its divergence accounts for
    the solvent required by the EOS at bath pressure, with no elapsed time.
    """
    a, b, conductance, ports, port_conductance = edges
    if not len(ports) or np.any(water_kg <= 0.) or np.any(volume_m3 <= 0.):
        raise ValueError('Static A0 pressure closure needs connected saturated storage and bath ports')
    density = water_kg / volume_m3
    final_pressure = np.full(len(water_kg), bath_pressure_Pa, dtype=float)
    initial = (provisional_pressure_Pa - bath_pressure_Pa) / bulk_modulus_Pa
    pockets = _sealed_reference(water_kg, initial, edges)
    if pockets is not None:
        ids, roots, offset, relative = pockets
        final_pressure[ids] = bath_pressure_Pa + bulk_modulus_Pa*offset
        initial[ids] = relative
    water_target = water_kg * np.exp(-initial)
    internal = conductance * np.sqrt(density[a] * density[b])
    boundary = port_conductance * density[ports]
    n = len(water_kg)
    world = linear_world()
    accurate = getattr(world, 'static_bath_fsum', False) is True
    if accurate:
        diagonal = _bath_diagonal(n, a, b, ports, internal, boundary)
    else:
        diagonal = np.bincount(np.r_[a, b, ports], weights=np.r_[internal, internal, boundary], minlength=n)
    system = coo_matrix((np.r_[diagonal, -internal, -internal],
                         (np.r_[np.arange(n), a, b], np.r_[np.arange(n), b, a])),
                        shape=(n, n)).tocsc()
    rhs = water_kg - water_target
    if pockets is not None:
        # Remove only the constant null mode of the integrated transfer
        # potential. Check the original mass equation even at the gauge rows.
        free = np.ones(n)
        free[roots] = 0.
        mask = diags(free)
        scale = np.where(diagonal > 0., diagonal, 1.)
        system = (mask @ system @ mask + diags((1.-free)*scale)).tocsc()
        rhs[roots] = 0.
        isolated = ids[diagonal[ids] == 0.]
        final_pressure[isolated] = provisional_pressure_Pa[isolated]
    if world is None:
        potential = spsolve(system, rhs)
    else:
        potential, _ = world.solve(system, rhs, 'static_storage_bath', symmetric=True)
    flux = internal * (potential[a] - potential[b])
    port_out = boundary * potential[ports]
    divergence = (np.bincount(a, weights=flux, minlength=n) - np.bincount(b, weights=flux, minlength=n)
                  + np.bincount(ports, weights=port_out, minlength=n))
    accepted_water = water_kg - divergence
    residual = np.abs(accepted_water - water_target)
    if (not np.all(np.isfinite(accepted_water) & (accepted_water > 0.))
            or np.any(residual > relative_mass_tolerance * water_kg)):
        message = 'Static A0 pressure closure does not match the connected liquid EOS'
        if accurate:
            relative = residual / water_kg
            i = int(np.argmax(relative))
            message += (f' (row={i}, relative={relative[i]:.17g}, limit={relative_mass_tolerance:.17g},'
                        f' water_kg={accepted_water[i]:.17g}, target_kg={water_target[i]:.17g})')
        raise ValueError(message)
    endmember = np.broadcast_to(bath_mol_kg, (len(ports), solute_mol.shape[1]))
    dissolved, exchange = advect_mass(solute_mol, water_kg, accepted_water,
                                       a, b, flux, ports, port_out, endmember)
    return Relaxation(final_pressure, accepted_water, dissolved, flux, port_out,
                      exchange, float(residual.max()), 1)


def advect_mass(solute_mol, water, final_water, a, b, flux, boundary, port_out, endmember, *,
                reduced_pressure=None, pressure_tail=None):
    """Apply contemporaneous upwind mixing to a conservative solvent transfer."""
    n=len(water)
    tails=np.where(flux>=0,a,b)
    heads=np.where(flux>=0,b,a)
    amounts=np.abs(flux)
    out_mass=np.maximum(port_out,0.)
    in_mass=np.maximum(-port_out,0.)
    diag=final_water+np.bincount(tails,weights=amounts,minlength=n)+np.bincount(boundary,weights=out_mass,minlength=n)
    # Incoming internal transfer uses contemporaneous upwind solute;
    # incoming reservoir transfer uses the user-declared aqueous recipe.
    rhs=solute_mol.copy()
    np.add.at(rhs,boundary,in_mass[:,None]*endmember)
    if reduced_pressure is None:
        transport=coo_matrix((np.r_[diag,-amounts],(np.r_[np.arange(n),heads],np.r_[np.arange(n),tails])),
                            shape=(n,n)).tocsc()
        if linear_world() is None:
            concentration=spsolve(transport,rhs).reshape(solute_mol.shape)
        else:
            concentration, _ = linear_world().solve(transport,rhs,'storage_solute_redistribution')
    else:
        order=pressure_order(reduced_pressure,pressure_tail,descending=True)
        position=np.empty(n,dtype=int)
        position[order]=np.arange(n)
        active=amounts>0.
        row,col=position[heads[active]],position[tails[active]]
        if np.any(row<=col):
            raise ValueError('Nonzero storage flux does not follow the pressure gradient')
        # Contemporaneous upwind transport is triangular in descending pressure.
        transport=coo_matrix((np.r_[diag[order],-amounts[active]],
                              (np.r_[np.arange(n),row],np.r_[np.arange(n),col])),shape=(n,n)).tocsr()
        concentration=np.empty_like(rhs)
        world = linear_world()
        if world is None:
            concentration[order]=spsolve_triangular(transport,rhs[order],lower=True)
        elif getattr(world, 'ordered_storage', None) in ('auto', 'backup'):
            from .storage_substitution import solve
            concentration[order] = solve(world, transport, rhs[order], backup=world.ordered_storage == 'backup')
        else:
            concentration[order], _ = world.solve(transport,rhs[order],'storage_solute_redistribution')
    final_stock=concentration*final_water[:,None]
    boundary_solutes=out_mass[:,None]*concentration[boundary]-in_mass[:,None]*endmember
    if (not np.isfinite(final_stock).all() or not np.allclose(final_stock.sum(axis=0)+boundary_solutes.sum(axis=0),
                solute_mol.sum(axis=0),rtol=2e-10,atol=1e-19)
            or not np.isclose(final_water.sum()+port_out.sum(),water.sum(),rtol=2e-13,atol=0.)):
        raise ValueError('Redistributed water or component inventories did not close')
    return final_stock,boundary_solutes
