"""Conservative mass-basis mixing driven by a measured native open-flow frame."""
import numpy as np


def advance_measured_frame(graph, moles, component_kg_per_mol, feed, duration_s,
                           density_kg_m3, measured_mass_change_kg, *, owners=None):
    """Advance absolute component moles with a separately measured storage change.

    Internal directional transfers are preserved. Symmetric diffusion and
    dispersion exchange equal solution mass in both directions.
    """
    mass = moles @ component_kg_per_mol
    if np.any(~np.isfinite(mass) | (mass <= 0)):
        raise ValueError('Transport needs a positive absolute liquid mass per water region')
    n = len(mass)
    mix = moles / mass[:,None]
    feed_mass = float(feed @ component_kg_per_mol)
    if not np.isfinite(feed_mass) or feed_mass<=0:
        raise ValueError('The injected solution must have positive mass')
    conversion = duration_s * density_kg_m3
    tail, head = graph.internal_from, graph.internal_to
    advected = graph.internal_q_m3_s * conversion
    ports = graph.boundary_cell
    exterior = graph.boundary_outward_q_m3_s * conversion
    projected = (np.bincount(head,weights=advected,minlength=n)
                 -np.bincount(tail,weights=advected,minlength=n)
                 -np.bincount(ports,weights=exterior,minlength=n))
    if np.max(abs(projected-measured_mass_change_kg))>2e-12*mass.sum():
        raise ValueError('Measured storage is inconsistent with the signed transfer network')
    diff_a,diff_b=graph.diffusion_endpoints.T
    diffusion=graph.diffusion_m3_s*conversion
    outgoing = (np.bincount(tail,weights=advected,minlength=n)
                +np.bincount(ports,weights=exterior.clip(min=0),minlength=n)
                +np.bincount(diff_a,weights=diffusion,minlength=n)
                +np.bincount(diff_b,weights=diffusion,minlength=n))
    if np.any(outgoing > mass):
        raise ValueError('A frame exchanges more mass than available in a cell')
    internal = mix[tail]*advected[:,None]
    symmetric=(mix[diff_a]-mix[diff_b])*diffusion[:,None]
    inlet=exterior<0
    external=np.where(inlet[:,None], feed/feed_mass, mix[ports])*exterior[:,None]
    result=moles.copy()
    np.add.at(result,tail,-internal)
    np.add.at(result,head,internal)
    np.add.at(result,diff_a,-symmetric)
    np.add.at(result,diff_b,symmetric)
    np.add.at(result,ports,-external)
    error = float(np.max(abs((result @ component_kg_per_mol)-mass-measured_mass_change_kg)))
    if error > 2e-12*mass.sum():
        raise ValueError('Dissolved component mixing did not close the measured liquid mass')
    if owners is None:
        return result, -external[inlet].sum(axis=0), external[~inlet].sum(axis=0), error
    owners=np.asarray(owners)
    if (owners.shape!=(n,) or owners.dtype.kind not in 'iu' or np.any(owners<0)
            or not np.array_equal(owners[tail],owners[head])
            or not np.array_equal(owners[diff_a],owners[diff_b])):
        raise ValueError('The measured flow joins disconnected native water components')
    incoming=np.zeros((int(owners.max())+1,moles.shape[1]))
    outgoing=np.zeros_like(incoming)
    np.add.at(incoming,owners[ports[inlet]],-external[inlet])
    np.add.at(outgoing,owners[ports[~inlet]],external[~inlet])
    return result,incoming,outgoing,error
