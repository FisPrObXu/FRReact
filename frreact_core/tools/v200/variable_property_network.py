"""Variable-property sensitivity of an archived, single-phase PNM."""

import argparse
import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import spsolve


def solve_network(connections, conductance, fixed, values, body_Pa, *, pressure_ordering=None):
    """Solve q = G(Δp + b) with externally prescribed edge body heads."""
    a, b = connections.T
    size = len(values)
    edges = np.arange(len(a))
    incidence = coo_matrix((np.r_[np.ones(len(a)), -np.ones(len(a))],
                            (np.r_[a,b], np.r_[edges,edges])),shape=(size,len(a))).tocsr()
    if (not np.isfinite(conductance).all() or np.any(conductance<=0)
            or not np.isfinite(body_Pa).all()):
        raise ValueError('conductance and signed body head must be finite, with positive conductance')
    weighted = incidence.multiply(conductance[None,:])
    laplacian = (weighted @ incidence.T).tocsr()
    free = ~fixed
    pressure = values.copy()
    rhs = -(weighted @ body_Pa)[free] - laplacian[free][:,fixed] @ pressure[fixed]
    matrix = laplacian[free][:,free]
    pressure[free] = (spsolve(matrix, rhs) if pressure_ordering is None else
                      spsolve(matrix, rhs, permc_spec=pressure_ordering, use_umfpack=False))
    if not np.isfinite(pressure).all():
        raise ValueError('PNM pressure is nonfinite; check boundary connectivity')
    potential_drop = pressure[a] - pressure[b] + body_Pa
    flow = conductance*potential_drop
    return pressure,flow,incidence @ flow


def analytic_branch_control():
    """Each independent two-edge branch shares pressure ends, with a signed body head."""
    connections=np.array([[0,1],[1,3],[0,2],[2,3]])
    conductance=np.array([2.,4.,3.,1.])
    body=np.array([.1,-.2,.4,.3])
    values=np.array([1.,0.,0.,0.])
    fixed=np.array([True,False,False,True])
    pressure,flux,net=solve_network(connections,conductance,fixed,values,body)
    expected=np.array([(1+.1-.2)/(1/2+1/4),(1+.4+.3)/(1/3+1)])
    error=float(np.max(abs(flux-np.repeat(expected,2))))
    if error>1e-13 or np.max(abs(net[~fixed]))>1e-13:
        raise ValueError('independent two-branch closed form did not match')
    return dict(analytic_branch_q=expected.tolist(),solved_q=flux.tolist(),pressure=pressure.tolist(),maximum_abs_error=error)


def property_partition(pos, edges, boundary_low_z, boundary_high_z):
    """Fraction of a straight throat segment above the fixed material interface."""
    top = (boundary_low_z+boundary_high_z)/2
    lo,hi = np.sort(pos[edges,2],axis=1).T
    fraction = np.divide(hi-top,hi-lo,out=np.zeros(len(lo)),where=hi!=lo)
    fraction = np.where(hi==lo,hi>=top,np.clip(fraction,0,1))
    return fraction,top


def run(store, plan_path):
    from geochemistry.v200.simulation import registered_input
    from project_results.store import sha256_file
    from project_results.workflow import WorkflowRegistry

    plan=json.loads(plan_path.read_bytes())
    project,source,property_run=(plan[k] for k in ('project','source_run_id','property_run_id'))
    reg=WorkflowRegistry(store,project)
    hashes={}
    for identifier,key in ((source,'source_manifest_sha256'),(property_run,'property_manifest_sha256')):
        if reg.run(identifier)['manifest_sha256']!=plan[key]:
            raise ValueError('registered source manifest does not match the study plan')
        hashes[f'results/{identifier}/run_manifest.json']=plan[key]

    def pinned(run_id,relative):
        ref,file=registered_input(reg,run_id,relative)
        hashes[f'results/{run_id}/{relative}']=ref['sha256']
        return file

    source_data=json.loads(pinned(source,'diagnostics/openpnm_test.json').read_bytes())
    assert source_data['status']=='TEST_ONLY' and not source_data['formal_k_allowed']
    assert source_data['axis']=='z'
    with np.load(pinned(source,'fields/openpnm_fields.npz'),allow_pickle=False) as data:
        nodes=data['solver_node_indices']
        good=np.isin(data['conns'],nodes)
        assert not np.any(good.sum(axis=1)==1)
        edges=good.all(axis=1)
        index=np.full(len(data['pressure_Pa']),-1)
        index[nodes]=np.arange(len(nodes))
        conn=index[data['conns'][edges]]
        all_coords=data['coords_m'][nodes]
        g0=data['conductance'][edges]
        archived=data['pressure_Pa'][nodes]
    with pinned(source,'tables/boundary_ports.csv').open() as table:
        ports=list(csv.DictReader(table))
    low,high=(np.unique([index[int(row['node_index'])] for row in ports
                        if row['side']=='z_'+end and index[int(row['node_index'])]>=0])
              for end in ('low','high'))
    assert len(low)>0 and len(high)>0 and not set(low)&set(high)
    lp,hp=(float(np.median(all_coords[nodes_here,2])) for nodes_here in (low,high))
    fraction,position=property_partition(all_coords,conn,lp,hp)
    props=json.loads(pinned(property_run,'diagnostics/salt_screen.json').read_bytes())
    rho_m,rho_ms=(1000*props['cases'][name]['initial']['density'] for name in ('M','MS'))
    mu_m,mu_ms=(.001*props['cases'][name]['initial']['viscosity_mPa_s'] for name in ('M','MS'))
    dp=float(source_data['delta_p_Pa'])
    values=np.zeros(len(nodes))
    values[low]=dp
    fixed=np.zeros(len(nodes),bool)
    fixed[np.r_[low,high]]=True
    zero=np.zeros(len(conn))
    archive_pressure, archive_q, archive_net=solve_network(conn,g0,fixed,values,zero)
    base_archive_Q=float(archive_net[low].sum())
    archive_error=max(float(np.max(abs(archive_pressure-archived))/dp),
                      abs(base_archive_Q/source_data['Qin_m3_s']-1))
    assert archive_error<=plan['uniform_archive_agreement_limit']
    gm=g0*source_data['mu_Pa_s']/mu_m
    p0,q0,b0=solve_network(conn,gm,fixed,values,zero)
    base=float(b0[low].sum())
    uniform_error=abs(base/(base_archive_Q*source_data['mu_Pa_s']/mu_m)-1.)
    assert uniform_error<=plan['uniform_archive_agreement_limit']
    visc=mu_m+(mu_ms-mu_m)*fraction
    conductance=g0*source_data['mu_Pa_s']/visc
    offset=all_coords[conn[:,1]]-all_coords[conn[:,0]]
    checks=analytic_branch_control()
    floor=plan['local_sign_floor_relative_to_Q0']*abs(base)
    summary=[]
    arrays=dict(archived_node_ids=nodes,ends_archive_id=nodes[conn],node_xyz_m=all_coords,
                baseline_M_pressure_Pa=p0,baseline_M_flow_m3_s=q0,MS_fraction=fraction,low_indices=low,high_indices=high,
                conductance_m3_Pa_s=conductance)
    axes={'none':np.zeros(3)}
    for i,axis in enumerate('xyz'):
        for sign,scale in (('+',1.),('-',-1.)):
            axes[sign+axis]=np.eye(3)[i]*scale*plan['g_m_s2']
    per_edge=[]
    for j,label in enumerate(plan['diagnostic_axis_directions']):
        vector=axes[label]
        body=(rho_ms-rho_m)*fraction*(offset @ vector)
        p,q,net=solve_network(conn,conductance,fixed,values,body)
        inflow=float(net[low].sum())
        outflow=float(-net[high].sum())
        dissipated=float(np.sum(q*q/conductance))
        pressure_work=float(p[fixed]@net[fixed])
        body_work=float(q@body)
        local=float(np.max(abs(net[~fixed]),initial=0.)/abs(base))
        global_residual=abs(inflow-outflow)/abs(base)
        energy_residual=abs(dissipated-pressure_work-body_work)/(abs(base)*dp)
        assert max(local,global_residual,energy_residual)<plan['numeric_balance_limit']
        switch=(q*q0<0)&(abs(q)>floor)&(abs(q0)>floor)
        summary.append(dict(direction=label,Q_m3_s=inflow,Q_ratio=inflow/base,
                            Q_change_pct=(inflow/base-1.)*100., edge_reversals=int(switch.sum()),
                            largest_local_residual_relative=local,global_residual_relative=global_residual,
                            power_balance_relative=energy_residual,body_work_W=body_work,
                            pressure_work_W=pressure_work,dissipation_W=dissipated))
        arrays[f'pressure_{j}_Pa']=p
        arrays[f'Q_{j}_m3_s']=q
        arrays[f'body_{j}_Pa']=body
        for edge,(ids,q_old,q_new) in enumerate(zip(nodes[conn],q0,q,strict=True)):
            per_edge.append(dict(direction=label,edge=edge,archive_node_a=ids[0],archive_node_b=ids[1],
                MS_path_fraction=fraction[edge],body_head_Pa=body[edge],
                uniform_M_flux_m3_s=q_old,changed_flux_m3_s=q_new,reversed_above_floor=bool(switch[edge])))
    # For a fixed viscosity graph the pressure response is linear in body head.
    for i in range(1,len(summary),2):
        midpoint=(summary[i]['Q_m3_s']+summary[i+1]['Q_m3_s'])/2.
        assert abs(midpoint-summary[0]['Q_m3_s'])/base<=plan['numeric_balance_limit']
    details=dict(plan=plan, archived_pressure_or_flow_max_relative_error=archive_error,
        property_evidence='Independent reduced Pitzer branch, assumed M and MS properties',
        density_kg_m3={'M':rho_m,'MS':rho_ms},viscosity_Pa_s={'M':mu_m,'MS':mu_ms},
        reference_Q_m3_s=base,archive_Q_m3_s=base_archive_Q,uniform_viscosity_scale_error=uniform_error,
        axis_z_midpoint_m=position,low_high_z_representatives_m=[lp,hp],pressure_Pa=dp,
        nodes=len(nodes),edges=len(conn),boundary_node_counts=[len(low),len(high)],
        results=summary,analytic_branch=checks,flow_property_feedback_validated=False,
        full_rock_or_second_sample_qualification=False,added_full_domain_PV=0)
    hashes[str(plan_path.resolve())]=sha256_file(plan_path)
    hashes[str(Path(__file__).resolve())]=sha256_file(Path(__file__))
    result=store.create_run(project,scenario_id='v200_variable_property_pnm_sensitivity',
        title='55R 孔网变物性与重力方向灵敏度',status='RUNNING', input_hashes=hashes,
        parameters=dict(source_run_id=source,classification=plan['classification']))['run_id']
    folder=store.run_dir(project,result)
    try:
        diag=store.save_diagnostic(project,result,'property_gravity_network.json',details)
        store.save_field(project,result,'property_gravity_fields.npz',arrays)
        store.save_table(project,result,'property_gravity_comparison.csv',summary)
        store.save_table(project,result,'property_gravity_edges.csv',per_edge)
        figure(store,project,result,folder,summary,diag)
        store.update_run(project,result,status='COMPLETED',scientific_validation=False,
                         scientific_validity=dict(state='DIAGNOSTIC_ONLY',flow_property_feedback_validated=False))
    except Exception as error:
        store.update_run(project,result,status='FAILED',error=str(error))
        raise
    manifest=folder/'run_manifest.json'
    return dict(project_id=project,run_id=result,manifest=str(manifest),manifest_sha256=sha256_file(manifest))


def figure(store,project,run,folder,summary,diag):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    fig,axes=plt.subplots(1,2,figsize=(9,3.3),layout='constrained')
    labels=[('0' if row['direction']=='none' else row['direction']) for row in summary]
    for axis,key,label in zip(axes,('Q_change_pct','edge_reversals'),
                               ('Flow change vs uniform M (%)','Throats reversing above floor'),strict=True):
        values=[row[key] for row in summary]
        axis.bar(labels,values,color='#246779')
        axis.axhline(0,color='.4',linewidth=.7)
        axis.set(ylabel=label,xlabel='Gravity direction in project XYZ')
    with TemporaryDirectory() as folder_name:
        plots={ext:Path(folder_name)/f'property_gravity_network.{ext}' for ext in ('png','pdf','svg')}
        for ext,path in plots.items():
            fig.savefig(path,dpi=200 if ext=='png' else None)
        plt.close(fig)
        store.save_figure(project,run,'property_gravity_network',plots,
            result_md='# 55R 孔网变物性与重力灵敏度\n\n固定归档 z 向孔网、1 Pa 约化压差和几何。按喉段长度积分黏度与偏离 M 的密度。0 代表零重力，只保留黏度差。其他方向为项目 XYZ 的假设向量，样品在现场的重力方向未知。反向要求两次通量幅值均高于基准总入流量的 10⁻⁸。\n\n物性来自假设 M 和 MS 的独立盐系投影。空间分布为固定半域阶跃。结果只用于比较所登记孔网的灵敏度，真实流场、反馈、矿物效应和现场预测仍需独立资格。\n',
            manifest=dict(title='55R archived PNM variable-property sensitivity',scientific_status='ASSUMED/TEST_ONLY',
                          input_hashes={diag['path']:diag['sha256']}),
            extra_files={'source_data.csv':folder/'tables/property_gravity_comparison.csv',
                         'edge_data.csv':folder/'tables/property_gravity_edges.csv'},overwrite=False)


if __name__=='__main__':
    from project_results import ProjectResultStore

    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('plan',type=Path)
    parser.add_argument('receipt',type=Path)
    args=parser.parse_args()
    receipt=run(ProjectResultStore(software_version='2.0-candidate'),args.plan)
    with args.receipt.open('x') as out:
        json.dump(receipt,out,indent=2)
    print(json.dumps(receipt,indent=2))
