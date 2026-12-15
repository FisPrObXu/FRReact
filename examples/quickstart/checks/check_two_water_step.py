"""Closed mobile-film pair with an independently soluble concentration contrast."""
import json
from pathlib import Path
from types import SimpleNamespace
import sys

import numpy as np
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2]/'frreact_core'))
from geochemistry.v250.implicit_transport import ImplicitTransport
from geochemistry.v250.interface_domains import Layout


def verify():
    empty = np.empty(0, dtype=int)
    graph = SimpleNamespace(water_m3=np.array([1e-6]), internal_from=empty, internal_to=empty,
        internal_q_m3_s=np.empty(0), boundary_cell=empty, boundary_face=np.empty(0, dtype=str),
        boundary_outward_q_m3_s=np.empty(0), diffusion_endpoints=np.empty((0,2), dtype=int),
        diffusion_m3_s=np.empty(0))
    layout = Layout.create(graph.water_m3, [3e-7], [2e-4], thickness_m=1e-3,
                           diffusivity_m2_s=5e-7, distance_m=1e-3, max_water_fraction=.25)
    expanded = layout.graph(graph)
    v, w = layout.volume_m3
    g, = layout.exchange_m3_s
    dt = 2.
    initial = np.array([[1.3],[.3]])
    mean = float(layout.volume_m3 @ initial[:,0] / (v+w))
    contrast = float(initial[0,0]-initial[1,0])
    decay = dt * g * (1/v + 1/w)
    rows = []
    for n in (2,8,32):
        result, incoming, outgoing = ImplicitTransport(expanded, {'unused':[1.]}, {}, dt,
            substeps=n, correct_component_roundoff=False).step(initial.copy(), 0., dt)
        discrete = contrast * (1+decay/n)**(-n)
        expected = np.array([mean+w/(v+w)*discrete, mean-v/(v+w)*discrete])
        np.testing.assert_allclose(result[:,0], expected, rtol=3e-14, atol=2e-15)
        residual = float(1000*layout.volume_m3 @ (result[:,0]-initial[:,0]))
        np.testing.assert_allclose([residual,*incoming,*outgoing],0.,rtol=0.,atol=3e-17)
        rows.append(dict(substeps=n, maximum_discrete_error_mol_L=float(max(abs(expected-result[:,0]))),
            mass_residual_mol=residual, continuous_contrast_error_mol_L=float(abs(result[0,0]-result[1,0]-contrast*np.exp(-decay)))))
    if not all(a['continuous_contrast_error_mol_L']>b['continuous_contrast_error_mol_L'] for a,b in zip(rows,rows[1:])):
        raise ValueError('Expected decreasing contrast error on refinement')
    receipt=dict(volume_m3=layout.volume_m3.tolist(),exchange_m3_s=float(g),duration_s=dt,initial_mol_L=initial[:,0].tolist(),results=rows)
    return receipt


def main():
    receipt=verify()
    (HERE/'two_water_step.json').write_text(json.dumps(receipt,indent=2)+'\n')
    print(json.dumps(receipt))

if __name__=='__main__':
    main()
