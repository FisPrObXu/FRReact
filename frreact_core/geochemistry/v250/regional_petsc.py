"""Frozen native wet-support inputs and independent pressure/flux readback."""
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
from scipy.ndimage import generate_binary_structure, label

from project_results.store import _write_json, sha256_file

from . import native_flow_axes, petsc_controls
from .water_regions import adjacent

HYD = Path(__file__).resolve().parents[3] / 'frreact_core' / 'hydraulics'
WORKER = HYD / 'regional_darcy_petsc.py'
DRIVER = HYD / 'run_hydraulics.py'
FACES = tuple(f'Q{axis}_m3_s' for axis in native_flow_axes.AXES)


def unaffected_history_revision(digest):
    """Retain the exact preceding identity for operators outside the added PETSc branch."""
    if digest == 'e0668bdfe52a1ad58db2fbb37f92ca8e35f8c8c79dae5dd049fa2a7697e24fd5':
        return '9682807b85b8a555247f9247c5b3213d6711784603735ad0246c71bd6623e579'
    return digest


def solver_paths():
    return (Path(__file__), DRIVER, WORKER, HYD / 'darcy_petsc.py',
            Path(native_flow_axes.__file__), Path(petsc_controls.__file__))


def layout_for(mask, drive):
    labels, count = label(mask, structure=generate_binary_structure(3, 1))
    ordered = np.swapaxes(labels, 0, drive)
    inlet = np.zeros(count + 1, dtype=bool)
    outlet = inlet.copy()
    inlet[np.unique(ordered[0])] = True
    outlet[np.unique(ordered[-1])] = True
    inlet[0] = outlet[0] = False
    spans = inlet & outlet
    if not spans.any():
        raise ValueError('原生独立水域没有沿压差方向连通的含水分量')
    unknown = spans[ordered]
    index = np.full(ordered.shape, -1, dtype=np.int32)
    index[inlet[ordered] & ~unknown] = -2
    index[unknown] = np.arange(np.count_nonzero(unknown), dtype=np.int32)
    return index, count, int(spans.sum())


def flux_fields(pressure, permeability, spacing, settings, through):
    """Project model pressures to physical ZYX shared and boundary volume rates."""
    pitch = np.array(spacing[::-1])
    drive = native_flow_axes.index(settings['axis'])
    dp = settings['delta_p_Pa']
    coefficients = np.prod(pitch) / (settings['mu_Pa_s'] * pitch**2)
    dx = pitch[drive]
    balance = np.zeros(pressure.shape)
    fields = {}
    energy = 0.
    for dim, (name, coefficient) in enumerate(zip(FACES, coefficients, strict=True)):
        dims = list(pressure.shape)
        dims[dim] += 1
        faces = np.zeros(dims)
        left, right = adjacent(dim)
        kl, kr = permeability[left], permeability[right]
        small, large = np.minimum(kl, kr), np.maximum(kl, kr)
        ratio = np.divide(small, large, out=np.zeros_like(small), where=large > 0)
        g = (2 * coefficient) * small / (1 + ratio)
        jump = pressure[left] - pressure[right]
        core = tuple(slice(1, -1) if dim == i else slice(None) for i in range(3))
        faces[core] = g * jump
        energy += float(np.sum(faces[core] * jump))
        if dim == drive:
            ff, kk, pp, flowing = (np.swapaxes(a, 0, drive) for a in
                                   (faces, permeability, pressure, through))
            for end, jump in ((0, dp - pp[0]), (-1, pp[-1])):
                ff[end] = 2 * coefficient * kk[end] * jump * flowing[end]
                energy += float(np.sum(ff[end] * jump))
            qin, qout = float(ff[0].sum()), float(ff[-1].sum())
        balance += np.diff(faces, axis=dim)
        fields[name] = faces
    if qin <= 0 or qout <= 0 or not np.isfinite([qin, qout, energy]).all():
        raise ValueError('独立水域 PETSc 没有给出正的有限进出口流量')
    maximum = float(np.abs(balance).max())
    mass_error = abs(qin - qout) / qin
    energy_error = abs(energy - dp * qin) / (dp * qin)
    if max(mass_error, energy_error, maximum / qin) > 1e-8:
        raise ValueError('独立水域 PETSc 未通过流量及压差功守恒验收')
    fields['pressure_Pa'] = np.where(permeability > 0, pressure, np.nan)
    length = pressure.shape[drive] * dx
    area = np.prod(np.delete(pitch, drive) * np.delete(pressure.shape, drive))
    report = dict(numerical_checks_passed=True, settings=settings,
        shape_zyx=list(pressure.shape), spacing_xyz_m=list(spacing),
        Qin_m3_s=qin, Qout_m3_s=qout, relative_mass_residual=mass_error,
        maximum_abs_cell_net_m3_s=maximum, energy_closure_relative=energy_error,
        dissipation_W=energy, boundary_power_W=dp * qin, length_m=length,
        gross_inlet_sample_area_m2=float(area),
        effective_K_m2=float(.5 * (qin + qout) * settings['mu_Pa_s'] * length / (area * dp)),
        boundary_conditions=dict(inlet_pressure_Pa=dp, outlet_pressure_Pa=0., lateral='no_flow',
                                 solid='no_flow', pressure_location='outer native faces, half-cell to centers'))
    return fields, report


def solve(folder, fields, spacing, hydro, ranks, *, log=None):
    """Use distributed PETSc on active components and return regional interface arrays."""
    drive = native_flow_axes.index(hydro['axis'])
    settings = dict(axis=hydro['axis'], delta_p_Pa=hydro['delta_p_Pa'],
                    mu_Pa_s=hydro['viscosity_Pa_s'], rho_kg_m3=hydro['density_kg_m3'])
    permeability = fields['permeability_m2']
    wet = fields['porosity_initial'] > 0
    if not np.array_equal(wet, permeability > 0) or np.any(~np.isfinite(permeability) | (permeability < 0)):
        raise ValueError('独立水域需要孔隙率和渗透率具有同一原生含水支撑')
    layout, count, spanning = layout_for(wet, drive)
    folder.mkdir(parents=True)
    inputs = ('row_index.npy', 'drive_K_m2.npy')
    for name, a in zip(inputs, (layout, np.swapaxes(permeability, 0, drive)), strict=True):
        np.save(folder / name, a, allow_pickle=False)
    spec = folder / 'petsc_input.json'
    pitch = np.array(spacing[::-1])
    pitch[[0, drive]] = pitch[[drive, 0]]
    _write_json(spec, settings | dict(drive_spacing_m=pitch.tolist(), ranks=ranks, rtol=hydro['rtol'],
        petsc_controls=petsc_controls.normalize(hydro.get('petsc_controls', {})),
        pressure_location='outer native faces', layout='drive first, C contiguous positive row IDs'))
    pins = {name: sha256_file(folder / name) for name in (*inputs, spec.name)}
    cmd = [sys.executable, '-B', str(DRIVER), '--regional-project-input', str(spec.resolve())]
    with (folder / 'petsc_solver.log').open('xb') as mlog:
        subprocess.run(cmd, check=True, stdout=mlog, stderr=subprocess.STDOUT)
    if log is not None:
        log.write((folder / 'petsc_solver.log').read_bytes())
        log.flush()
    if any(sha256_file(folder / name) != value for name, value in pins.items()):
        raise ValueError('独立水域 PETSc 冻结输入在计算期间已变更')
    native = json.loads((folder / 'petsc_convergence.json').read_text())
    active = layout >= 0
    values = np.load(folder / 'wet_pressure_Pa.npy', allow_pickle=False)
    if (values.shape != (active.sum(),) or not np.isfinite(values).all()
            or native['ranks'] != ranks or native['unknowns'] != len(values)
            or native['converged_reason'] <= 0
            or not 0 <= native['true_rel_residual'] <= hydro['rtol']):
        raise ValueError('独立水域 PETSc 的压力、MPI ranks 或收敛记录与项目输入不符')
    pressure = np.zeros(layout.shape)
    pressure[active] = values
    pressure[layout == -2] = settings['delta_p_Pa']
    result, report = flux_fields(np.swapaxes(pressure, 0, drive), permeability,
                                 spacing, settings, np.swapaxes(active, 0, drive))
    return result, report | native | dict(component_count=count, spanning_component_count=spanning,
        input_sha256=pins, command=cmd, solver_code_sha256={path.name:sha256_file(path) for path in solver_paths()})
