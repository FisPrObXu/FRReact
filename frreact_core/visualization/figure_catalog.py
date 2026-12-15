#!/usr/bin/env python3
"""Figure catalog: 16 legacy capabilities plus the seven core project figures."""
from __future__ import annotations
from ctpro_version import VERSION

CORE = [
    {
        "figure_id": "Fig01_CT_ROI_REV",
        "number": "01",
        "title": "CT structure and ROI / window characterization",
        "scientific_question": "What physical volume is represented, and where is the analysed window located?",
        "required_inputs": ["A-package CT gray", "hydraulic-domain labels", "ROI mask", "voxel spacing/origin"],
        "required_computations": ["orthogonal slicing", "domain statistics", "window localization"],
        "status": "RESEARCH_QC_PASSED",
        "blocking_reason": None,
        "future_dependencies": ["multi-window REV series"],
        "output_paths": [],
    },
    {
        "figure_id": "Fig02_Multiscale_Workflow",
        "number": "02",
        "title": "Multiscale workflow and implementation status",
        "scientific_question": "Which parts of the CT-to-Darcy workflow are implemented and which are future work?",
        "required_inputs": ["software capability matrix"],
        "required_computations": ["none (diagram)"],
        "status": "RESEARCH_QC_PASSED",
        "blocking_reason": None,
        "future_dependencies": ["REV/SVE", "spatial upscaling", "Darcy-scale simulation", "coupled reactive transport"],
        "output_paths": [],
    },
    {
        "figure_id": "Fig03_Pore_Network",
        "number": "03",
        "title": "Pore-throat network (blocked)",
        "scientific_question": "Can a topology-audited pore network be shown for this sample?",
        "required_inputs": ["audited PNM (pore bodies, throats, coordination)"],
        "required_computations": ["topology audit", "network extraction"],
        "status": "BLOCKED",
        "blocking_reason": "SNOW2 network fails the frozen-component connectivity audit; no sphere-stick PNM may be presented.",
        "future_dependencies": ["validated network extraction", "topology audit pass"],
        "output_paths": [],
    },
    {
        "figure_id": "Fig03b_Voxel_Connectivity",
        "number": "03b",
        "title": "Voxel connectivity diagnostic (not a PNM)",
        "scientific_question": "How is the resolved void connected at voxel scale?",
        "required_inputs": ["hydraulic-domain labels", "ROI mask"],
        "required_computations": ["6-connected component labelling"],
        "status": "DIAGNOSTIC_ONLY",
        "blocking_reason": None,
        "future_dependencies": ["validated PNM"],
        "output_paths": [],
    },
    {
        "figure_id": "Fig04_PNM_Statistics",
        "number": "04",
        "title": "Pore and throat size statistics",
        "scientific_question": "What are the pore/throat size and coordination distributions?",
        "required_inputs": ["audited PNM"],
        "required_computations": ["size/length/coordination statistics"],
        "status": "BLOCKED",
        "blocking_reason": "No topology-audited PNM exists; distributions would be fabricated.",
        "future_dependencies": ["validated PNM"],
        "output_paths": [],
    },
    {
        "figure_id": "Fig05_Local_K_REV",
        "number": "05",
        "title": "Finite-window permeability and numerical convergence",
        "scientific_question": "How repeatable is the finite-window K, and is it a REV value?",
        "required_inputs": ["M0 64³ attempt summaries", "convergence history"],
        "required_computations": ["none (existing archive)"],
        "status": "DIAGNOSTIC_ONLY",
        "blocking_reason": None,
        "future_dependencies": ["multi-window directional K series", "REV criterion"],
        "output_paths": [],
    },
    {
        "figure_id": "Fig06_Velocity_Pressure",
        "number": "06",
        "title": "Three-dimensional velocity and pressure fields",
        "scientific_question": "How does flow organise inside the resolved pore space?",
        "required_inputs": ["frozen M0 velocity/pressure field", "active mask", "spacing/origin"],
        "required_computations": ["none (rendering only)"],
        "status": "RESEARCH_QC_PASSED",
        "blocking_reason": None,
        "future_dependencies": ["converged whole-ROI field"],
        "output_paths": [],
    },
    {
        "figure_id": "Fig07_Spatial_Property",
        "number": "07",
        "title": "Spatial porosity distribution",
        "scientific_question": "How does porosity vary spatially at the resolved scale?",
        "required_inputs": ["hydraulic-domain labels", "ROI mask", "spacing"],
        "required_computations": ["block porosity", "depth profile"],
        "status": "RESEARCH_QC_PASSED",
        "blocking_reason": None,
        "future_dependencies": ["validated local permeability field (not available)"],
        "output_paths": [],
    },
]

LEGACY = [
    ("Fig08_Mask_Quality", "Segmentation and mask quality control", "NOT_SUPPORTED", "v1.6.2 mask audit figures retired with the old report tree."),
    ("Fig09_Connectivity", "Resolved-void connectivity", "RESEARCH_QC_PASSED", None),
    ("Fig10_Porosity_Profile", "Porosity profile", "RESEARCH_QC_PASSED", None),
    ("Fig11_REV_Window_Plan", "Window-size plan", "DIAGNOSTIC_ONLY", "Only one 64³ window has a qualified solve."),
    ("Fig12_Directional_K", "Directional permeability", "NOT_SUPPORTED", "No multi-window directional solves."),
    ("Fig13_Spatial_K", "Spatial permeability map", "NOT_SUPPORTED", "No validated local K field."),
    ("Fig14_Streamlines", "Streamline diagnostics", "DIAGNOSTIC_ONLY", "Streamlines are visual diagnostics, not residence times."),
    ("Fig15_PNM_Topology", "PNM topology audit", "BLOCKED", "Frozen-component merging fails."),
    ("Fig16_Reactive_Interface", "Reactive-transport interface", "DIAGNOSTIC_ONLY", "Database selection is recorded; no coupled transport."),
]


def catalog(project_id=None, run_id=None, store=None) -> dict:
    figures = []
    for core in CORE:
        figures.append(dict(core))
    for fid, title, status, reason in LEGACY:
        figures.append({
            "figure_id": fid, "number": fid[3:5],
            "title": title, "scientific_question": "",
            "required_inputs": [], "required_computations": [],
            "status": status, "blocking_reason": reason,
            "future_dependencies": [], "output_paths": [],
        })
    from .validation_state import TARGETS, derive_states, figure_states
    states = derive_states(error="Select a project/run with independent validation evidence.")
    if project_id and run_id:
        from .figure_data import ProjectFigureData
        from project_results import ProjectResultStore
        store = store or ProjectResultStore()
        try:
            context = ProjectFigureData(project_id, run_id, root=store.root)
            states = figure_states(context)
            params=context.run_manifest().get('parameters',{})
            if params.get('geometry_validation') or params.get('geometry_source_run_id'):
                from .figures_v190 import verified_geometry
                source,report,_=verified_geometry(context)
                prefix='' if source.name==run_id else '../'+source.name+'/'
                for fid in ('Fig03_Pore_Network','Fig04_PNM_Statistics'):
                    states[fid].update(status='RESEARCH_QC_PASSED',blocking_reason=None,
                        scope='physical-coordinate structural geometry with explicitly named digital metrics',
                        input_mask_hash=next(d['sha256'] for d in report['inputs'] if d['path'].endswith('hydraulic_domain_labels.uint8.raw')),
                        evidence=[prefix+'diagnostics/geometry_validation.json',prefix+'tables/pore_geometry.csv',prefix+'tables/throat_geometry.csv'],
                        checks=report['checks'],metrics=report['metrics'],
                        next_step='Render physical-coordinate structure or inspect the separate digital metric definitions.',
                        action={'kind':'generate','label':'生成原位结构图' if fid=='Fig03_Pore_Network' else '生成几何统计'})
                voxel=report.get('voxel')
                if voxel:
                    states['Fig03b_Voxel_Connectivity'].update(status='RESEARCH_QC_PASSED' if voxel['passed'] else 'BLOCKED',
                        blocking_reason=None if voxel['passed'] else 'independent voxel verification failed',
                        input_mask_hash=voxel['mask_hash'],checks=voxel['checks'],
                        evidence=[prefix+'diagnostics/voxel_validation.json',prefix+'diagnostics/geometry_validation.json'],
                        scope=report.get('mask_definition','full-resolution CT mask'),
                        action={'kind':'generate','label':'生成连通结构'},next_step='Render the full-resolution verified mask statistics.')

        except (ValueError, OSError, RuntimeError) as exc:
            states = derive_states(error=str(exc))
    figures.append({"figure_id":"Fig05b_SVE_REV","number":"05b",
                    "title":"Independent-window SVE / REV representativeness",
                    "scientific_question":"Do independent locations and sizes establish representative statistics?"})
    states['Fig06_Velocity_Pressure']={'figure_id':'Fig06_Velocity_Pressure','status':'BLOCKED',
        'blocking_reason':'Bind a coordinate-verified native flow artifact before rendering.',
        'scope':'native physical vector field within its declared control volume','evidence':[],'metrics':{},
        'next_step':'Run or select the corrected baseline flow; inspect source and numerical evidence separately.',
        'action':{'kind':'generate','label':'生成实际流场'}}
    if project_id and run_id:
        try:
            from .figures_v190 import flow_availability
            fctx=ProjectFigureData(project_id,run_id,root=store.root);field_source,field_state=flow_availability(fctx)
            prefix='' if field_source.name==run_id else '../'+field_source.name+'/'
            states['Fig06_Velocity_Pressure'].update(status=field_state['status'],blocking_reason=None,
                evidence=[prefix+field_state['coordinate_evidence']],
                metrics={'coordinate_contract':{'passed':True},'numerical_flow':{'passed':field_state['numerical_passed']}},
                checks={**field_state['coordinate_checks'],**field_state['numerical_checks']})
        except (ValueError,OSError,RuntimeError,KeyError) as exc:
            states['Fig06_Velocity_Pressure']['blocking_reason']=str(exc)
    states['Fig17_Reactive_Transport']={'figure_id':'Fig17_Reactive_Transport','status':'BLOCKED',
        'blocking_reason':'A completed, independently balanced thermodynamic transport run is required.',
        'scope':'actual PhreeqcRM loop in explicitly TEST_ONLY chemical inventory',
        'evidence':[],'metrics':{},'next_step':'Run the selected database on the coordinate-verified flow/transport context.',
        'action':{'kind':'generate','label':'生成实际化学结果'}}
    if project_id and run_id:
        try:
            from .figures_v190 import reactive_availability
            ctx=ProjectFigureData(project_id,run_id,root=store.root)
            chem_source,chem=reactive_availability(ctx)
            prefix='' if chem_source.name==run_id else '../'+chem_source.name+'/'
            states['Fig17_Reactive_Transport'].update(status='TEST_ONLY',blocking_reason=None,
                scope=chem.get('model_scope','TEST_ONLY Calcite inventory; no natural mineral identification'),
                evidence=[prefix+'diagnostics/reactive_transport_result.json',prefix+'tables/breakthrough_and_inventory.csv'],
                next_step='Render the actual coupled spatial fields, conservative pair and mass ledger.')
        except (ValueError,OSError,RuntimeError,KeyError) as exc:
            states['Fig17_Reactive_Transport']['blocking_reason']=str(exc)
    figures.append({'figure_id':'Fig17_Reactive_Transport','number':'17','title':'Actual thermodynamic reactive transport',
                    'scientific_question':'What do the coupled RM spatial states, paired outlet responses and inventories show?'})
    states['Fig03c_Geometric_Paths']={**states['Fig03_Pore_Network'],'figure_id':'Fig03c_Geometric_Paths',
        'scope':'digital inscribed pore spheres and validated 6-face in-pore paths; fixed-width path display'}
    figures.append({'figure_id':'Fig03c_Geometric_Paths','number':'03c','title':'Digital pore geometry and actual paths',
                    'scientific_question':'Where do validated pore-centre paths run inside the original mask?'})
    if project_id and run_id:
        try:
            from .sve_figure import observations
            ctx=ProjectFigureData(project_id,run_id,root=store.root)
            sve_root,sve_summary,sve_rows=observations(ctx)
            prefix='' if sve_root.name==run_id else '../'+sve_root.name+'/'
            states['Fig05b_SVE_REV'].update(status='RESEARCH_QC_PASSED',blocking_reason=None,
                scope='conditional spatial-window observations; REV not established',
                validation_input_hashes={'observations':__import__('hashlib').sha256((sve_root/'tables/sve_observations.csv').read_bytes()).hexdigest(),'summary':__import__('hashlib').sha256((sve_root/'diagnostics/sve_summary.json').read_bytes()).hexdigest()},
                evidence=[prefix+'tables/sve_observations.csv',prefix+'diagnostics/sve_summary.json'],
                next_step='Render actual accepted values, model zeros and the complete missing/rejected matrix.',
                metrics={'REV':{'passed':False,'reason':'size stability and representative confidence not established'}})
        except (ValueError,OSError,RuntimeError,KeyError) as exc:
            states['Fig05b_SVE_REV']['blocking_reason']=str(exc)
    if project_id and run_id:
        try:
            from .local_k_figure import local_measurement
            ctx=ProjectFigureData(project_id,run_id,root=store.root)
            local_source,local_proof,local_audit=local_measurement(ctx)
            prefix='' if local_source.name==run_id else '../'+local_source.name+'/'
            states['Fig05_Local_K_REV'].update(status='RESEARCH_QC_PASSED',blocking_reason=None,
                scope='coordinate-verified conditional local K; whole-window and central measurement separate',
                input_mask_hash=ctx._field['meta'].get('coordinate_validation',{}).get('input_mask_sha256'),
                metrics={'conditional_K':{'passed':True,'reason':'all coordinate, numerical and independent SI reconstruction checks passed'},'independent_measurement_audit':{'passed':bool(local_audit),'reason':'separate audit available' if local_audit else 'full flow_validation gates supplied'}},
                validation_input_hashes={'flow_validation':__import__('hashlib').sha256((local_source/'diagnostics/flow_validation.json').read_bytes()).hexdigest()},
                evidence=[prefix+'diagnostics/flow_validation.json'],
                next_step='Render the actual two K measurement definitions and their physical measurement planes.')
        except (ValueError,OSError,RuntimeError,KeyError) as exc:
            states['Fig05_Local_K_REV'].update(status='BLOCKED',blocking_reason=str(exc))
    states['Fig03d_PNM_LBM_Comparison']={'figure_id':'Fig03d_PNM_LBM_Comparison','status':'BLOCKED','blocking_reason':'Actual OpenPNM comparison with registered ports and formula benchmarks is required.','scope':'uncalibrated digital circular-conduit calculation; not physical hydraulic validation','evidence':[],'metrics':{},'next_step':'Execute the explicit uncalibrated model and same-control-volume comparison.'}
    if project_id and run_id:
        try:
            from .pnm_figure import comparison
            ctx=ProjectFigureData(project_id,run_id,root=store.root);pnm_root,pnm_report=comparison(ctx)
            prefix='' if pnm_root.name==run_id else '../'+pnm_root.name+'/'
            states['Fig03d_PNM_LBM_Comparison'].update(status='TEST_ONLY',blocking_reason=None,
                evidence=[prefix+'diagnostics/PNM_LBM_comparison.json',prefix+'diagnostics/conduit_benchmarks.json'],
                metrics={'OpenPNM_execution':{'passed':True},'idealized_formula_ports':{'passed':True},'physical_hydraulic_validation':{'passed':False,'reason':'uncalibrated circular geometry differs materially from voxel LBM'}},next_step='Render actual PNM/LBM discrepancy without fitting hydraulic geometry.')
        except (ValueError,OSError,RuntimeError,KeyError) as exc:states['Fig03d_PNM_LBM_Comparison']['blocking_reason']=str(exc)
    figures.append({'figure_id':'Fig03d_PNM_LBM_Comparison','number':'03d','title':'Actual digital-cylinder PNM / LBM comparison','scientific_question':'How does the explicitly uncalibrated hydraulic approximation compare on the same control volume?'})
    if project_id and run_id:
        try:
            from .numerical_sensitivity import relaxation_evidence
            ctx=ProjectFigureData(project_id,run_id,root=store.root);source,_=ctx.field_run();source=ctx._field['meta_path'].parent.parent
            sensitivity,_,sensitivity_limits=relaxation_evidence(ctx,source)
            if sensitivity:
                for target in ['Fig05_Local_K_REV','Fig06_Velocity_Pressure']:
                    states[target]['limitations']=sensitivity_limits
                    states[target].setdefault('metrics',{})['relaxation_independence']={'passed':False,'reason':sensitivity_limits[0]}
        except (ValueError,OSError,RuntimeError,KeyError) as exc:
            if any(word in str(exc).lower() for word in ['relaxation','sensitivity','breakthrough']):
                for target in ['Fig05_Local_K_REV','Fig06_Velocity_Pressure']:states[target].update(status='BLOCKED',blocking_reason=str(exc))
    titles = {"Fig03_Pore_Network":"Connectivity-preserving structural pore-region graph",
              "Fig03b_Voxel_Connectivity":"CT-mask full-resolution voxel connectivity",
              "Fig04_PNM_Statistics":"Individually validated region volume and coordination",
              "Fig05_Local_K_REV":"Conditional local K of the selected finite window"}
    for f in figures:
        if f["figure_id"] in states:
            fid=f['figure_id']
            f.update(states[fid])
            if fid in titles:f["title"]=titles[fid]
            f['required_inputs']=['hash-bound reactive_transport.npz, actual RM diagnostic and complete inventory ledger'] if fid=='Fig17_Reactive_Transport' else ['selected project inputs and hash-bound scientific validation evidence']
            f['required_computations']={
              'Fig03b_Voxel_Connectivity':['full-resolution 6-components','independent labels and face-seeded flood fill'],
              'Fig03_Pore_Network':['stage-by-stage extraction audit','masked partition and shared-face graph audit'],
              'Fig04_PNM_Statistics':['metric-specific volume and coordination gates'],
              'Fig05_Local_K_REV':['SI measurement-plane K reconstruction','stability, mass, Mach and density gates'],
              'Fig05b_SVE_REV':['independent location/size ensembles and uncertainty analysis'],
              'Fig03d_PNM_LBM_Comparison':['actual OpenPNM StokesFlow','idealized conduit/registered port benchmarks','same-control-volume LBM comparison'],
                'Fig03c_Geometric_Paths':['in-pore centre/diameter checks','complete 6-face path validation'],
              'Fig06_Velocity_Pressure':['A/native scalar/vector contract','separate numerical flow gates'],
              'Fig17_Reactive_Transport':['selected database actually loaded','spatial RunCells feedback','full aqueous/mineral/tracer balance']}[fid]
            f['future_dependencies']=[] if fid in ('Fig03b_Voxel_Connectivity','Fig05_Local_K_REV') else [k for k,v in f.get('metrics',{}).items() if not v['passed']]
            if fid=='Fig05_Local_K_REV':f['scientific_question']='What conditional central and whole-window K do the verified measurements support?'
    return {"schema": "ctpro-figure-catalog/1.0", "version": VERSION,
            "figure_count": len(figures), "figures": figures,
            "status_meanings": {
                "PUBLICATION_CANDIDATE": "internal QC passed; not peer reviewed",
                "RESEARCH_QC_PASSED": "data and rendering pass internal QC",
                "DIAGNOSTIC_ONLY": "real but limited; not a formal prediction",
                "TEST_ONLY": "test fixture",
                "BLOCKED": "valid figure cannot be produced from current data",
                "NOT_SUPPORTED": "capability/data absent",
            }}
