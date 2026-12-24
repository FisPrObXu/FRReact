"""Read the geometry and transport connectivity of an archived regional grid."""

import json

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import breadth_first_order

from geochemistry.v200.simulation import registered_input

from . import mineral_basis, native_flow_axes
from .history import INPUT
from .regional_history import SCHEMA, RegionalHistory


def _reachable(start, source, target, count):
    """Follow directed positive flow rates from a virtual boundary node."""
    start = np.unique(start)
    rows = np.r_[source, np.full(start.size, count)]
    columns = np.r_[target, start]
    edges = csr_matrix((np.ones(rows.size, dtype=bool), (rows, columns)),
                       shape=(count + 1, count + 1))
    visited = breadth_first_order(edges, count, directed=True, return_predecessors=False)
    reached = np.zeros(count, dtype=bool)
    reached[visited[1:]] = True
    return reached


def summarize(fields, description):
    """Partition water by native boundary contact and actual directed reach."""
    basis = mineral_basis.from_source(fields)
    if basis != mineral_basis.from_metadata(description):
        raise ValueError("独立水域的矿物库存口径与已登记版本不一致")
    region = RegionalHistory(fields, description["factor"], mineral_basis.volumes(basis))
    axis=region.axis
    if axis!=description['hydraulic'].get('axis','x'):
        raise ValueError('独立水域的压差方向与已登记网格不一致')
    drive=native_flow_axes.index(axis)
    ids = fields["native_region"]
    wet = ids >= 0
    graph = region.open
    total_cells = int(np.prod(region.shape))
    if tuple(description["shape_zyx"]) != region.shape or not np.allclose(
            [description["pore_capacity_m3"], description["hydraulic"]["Q_in_m3_s"],
             description["hydraulic"]["Q_out_m3_s"]],
            [region.water.sum(), region.qin, region.qout], rtol=2e-12, atol=0.):
        raise ValueError("独立水域数组与原有水量账本不一致")

    sides = np.zeros(region.component_count + 1, dtype=np.uint8)
    for index, bit in ((0, 1), (-1, 2)):
        domain_ids = np.take(ids,index,axis=drive)
        sides[region.component[domain_ids[domain_ids >= 0]]] |= bit
    boundary_code = sides[region.component]

    boundary_in = graph.boundary_outward_q_m3_s < 0
    boundary_out = graph.boundary_outward_q_m3_s > 0
    downstream = _reachable(graph.boundary_cell[boundary_in], graph.internal_from, graph.internal_to, region.n)
    upstream = _reachable(graph.boundary_cell[boundary_out], graph.internal_to, graph.internal_from, region.n)
    flow_code = downstream.astype(np.uint8) + 2 * upstream

    voxel_counts = np.bincount(ids[wet], minlength=region.n)
    ports = graph.boundary_cell
    outward = graph.boundary_outward_q_m3_s
    counts = np.bincount(region.regional_cell, minlength=total_cells)
    cell_component_pairs = np.unique(np.column_stack((region.regional_cell, region.component)), axis=0)
    component_counts = np.bincount(cell_component_pairs[:, 0], minlength=total_cells)

    def groups(codes, names):
        rows = {}
        for code, name in enumerate(names):
            selected = codes == code
            boundary = selected[ports]
            rows[name] = dict(
                reactors=int(selected.sum()),
                components_intersected=int(np.unique(region.component[selected]).size),
                voxels=int(voxel_counts[selected].sum()),
                water_m3=float(region.water[selected].sum()),
                water_in_m3_s=float(-outward[boundary & boundary_in].sum()),
                water_out_m3_s=float(outward[boundary & boundary_out].sum()),
            )
        return rows

    return dict(
        native_shape_zyx=list(ids.shape), coarse_shape_zyx=list(region.shape),
        native_wet_voxels=int(wet.sum()), geometric_components=int(region.component_count),
        reactors=region.n, coarse_cells=total_cells, empty_coarse_cells=int((counts == 0).sum()),
        coarse_cells_with_multiple_reactors=int((counts > 1).sum()),
        coarse_cells_with_disconnected_components=int((component_counts > 1).sum()),
        water_m3=float(region.water.sum()),
        unresolved_pore_capacity_m3=float(region.unresolved_pore_capacity.sum()),
        **({'pressure_axis':axis} if axis!='x' else {}),
        by_native_contact=groups(boundary_code, ('isolated',f'{axis}_minus_only',f'{axis}_plus_only',f'both_{axis}')),
        by_directed_flow=groups(flow_code, ("neither", "inlet_only", "outlet_only", "throughflow")),
        exchange={
            "directed_flow_edges": int(graph.internal_q_m3_s.size),
            "open_exchange_edges": int(graph.diffusion_m3_s.size),
            "sealed_diffusion_edges": int(region.closed.diffusion_m3_s.size),
        },
    )


def read(reg, run):
    """Verify the archived input identity without altering any flow or chemistry."""
    manifest = reg.run(run)
    if manifest["scenario_id"] != INPUT or manifest["status"] != "COMPLETED":
        raise ValueError("请选择已完成的独立水域化学网格")
    config_ref, config_path = registered_input(reg, run, "diagnostics/initial_grid.json")
    config = json.loads(config_path.read_bytes())
    if config.get("model_schema") != SCHEMA:
        raise ValueError("所选化学网格未按原生连通性划分水域")
    if (config["run"] != run or config["project"] != reg.project_id
            or config["roi"] != reg.receipt["identifiers"]["roi_id"]):
        raise ValueError("独立水域的运行及项目标识与已登记网格不一致")
    ref, path = registered_input(reg, run, "fields/initial_grid.npz")
    with np.load(path, allow_pickle=False) as archived:
        result = summarize({key: archived[key] for key in archived.files}, config)
    coords = config["native_coordinates"]
    if result["native_shape_zyx"] != coords["shape_zyx"]:
        raise ValueError("独立水域与已登记原生坐标的尺寸不一致")
    return {
        "grid_run": run,
        "roi": config["roi"],
        "native_bounds_zyx": config["native_bounds_zyx"],
        "native_coordinates": coords,
        "flow_run": config["hydraulic"].get("flow_run", manifest["source_run_id"]),
        "grid_field_sha256": ref["sha256"],
        "grid_config_sha256": config_ref["sha256"],
        **result,
    }
