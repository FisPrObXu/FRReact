"""Shared per-component residual, correction and flux diagnostics for PETSc transport.

The definitions mirror the main refined-transport path and the serial implicit
fallback: per-component residual is the Euclidean finite-volume defect divided
by the Euclidean right-hand side; the local scaled defect is the maximum
rowwise |r|/(|A||x|+|b|); correction fields are the substep update
``candidate - previous``; flux fields close the inventory/inlet/outlet balance
over the complete step and accumulate every substep error.
"""
from time import perf_counter

import numpy as np
from mpi4py import MPI

from . import gem_numerics as controls

COMPONENT_KEYS = (
    'component_relative_residual', 'component_final_relative_residual',
    'component_local_scaled_defect', 'component_final_local_scaled_defect',
    'component_correction_magnitude', 'component_relative_correction',
    'component_final_correction', 'component_final_relative_correction',
    'flux', 'backward_limit', 'update_limit', 'diagnostic_s',
)
FLUX_ARRAY_KEYS = (
    'initial_inventory_mol', 'final_inventory_mol', 'inlet_mol', 'exported_mol',
    'full_step_error_mol', 'full_step_relative_error', 'cumulative_error_mol',
    'cumulative_relative_error', 'cumulative_vs_full_error_mol',
    'max_substep_error_mol', 'max_substep_relative_error', 'scale_mol',
)


def copy_to_record(record, result):
    for key in COMPONENT_KEYS:
        if key in result:
            record[key] = result[key]


class ComponentDiagnostics:
    """Collect adaptive transport diagnostics with two collective reductions/step."""

    def __init__(self, comm, x, volume, addition, discharge, steps):
        self.comm = comm
        self.steps = steps
        self.count = x.shape[1]
        self.volume = volume
        self.discharge = discharge
        initial = volume @ x
        initial_abs = np.sum(np.abs(volume[:, None] * x), axis=0)
        addition_sum = addition.sum(axis=0)
        addition_abs = np.sum(np.abs(addition), axis=0)
        packed = self._allsum(np.stack((initial, initial_abs, addition_sum, addition_abs)))
        self.initial_inventory = packed[0]
        self.initial_abs = packed[1]
        self.addition_sum = packed[2]
        self.addition_abs = packed[3]
        self.exported = np.zeros(self.count)
        self.exported_abs = np.zeros(self.count)
        self.cumulative = np.zeros(self.count)
        self.max_sub = np.zeros(self.count)
        self.max_sub_relative = np.zeros(self.count)
        self.substep_errors = []
        self.relative_max = np.zeros(self.count)
        self.relative_final = np.zeros(self.count)
        self.scaled_max = np.zeros(self.count)
        self.scaled_final = np.zeros(self.count)
        self.correction_max = np.zeros(self.count)
        self.relative_correction_max = np.zeros(self.count)
        self.correction_final = np.zeros(self.count)
        self.relative_correction_final = np.zeros(self.count)
        self.last_outlet = None
        self.last_base_scale = None

    def _allsum(self, local):
        out = np.empty_like(local, dtype=float)
        self.comm.Allreduce(np.ascontiguousarray(local, dtype=float), out, op=MPI.SUM)
        return out

    def _allmax(self, local):
        out = np.empty_like(local, dtype=float)
        self.comm.Allreduce(np.ascontiguousarray(local, dtype=float), out, op=MPI.MAX)
        return out

    def update(self, x_before, x_after, rhs, residual, ratio, addition, h, *, valid=True):
        """Record one completed substep with global component reductions."""
        started = perf_counter()
        abs_correction = np.abs(x_after - x_before)
        denominator = np.maximum(np.abs(x_before), np.abs(x_after))
        relative_correction = np.max(np.divide(
            abs_correction, denominator, out=np.zeros_like(abs_correction),
            where=denominator > 0), axis=0)
        local_correction = np.max(abs_correction, axis=0)
        local_scaled = np.max(ratio, axis=0) if valid else np.full(self.count, np.inf)
        residual_abs_max = np.max(np.abs(residual), axis=0) if valid else np.full(self.count, np.inf)
        maxima = self._allmax(np.stack((
            local_scaled, local_correction, relative_correction, residual_abs_max)))
        scaled, correction, relative, residual_max = maxima
        self.scaled_max = np.maximum(self.scaled_max, scaled)
        self.scaled_final = scaled
        self.correction_max = np.maximum(self.correction_max, correction)
        self.relative_correction_max = np.maximum(self.relative_correction_max, relative)
        self.correction_final = correction
        self.relative_correction_final = relative

        outlet_local = h * (self.discharge @ x_after)
        delta_local = self.volume @ (x_after - x_before)
        delta_abs_local = np.sum(np.abs(self.volume[:, None] * (x_after - x_before)), axis=0)
        scale_local = (delta_abs_local + np.sum(np.abs(addition), axis=0)
                       + np.abs(outlet_local))
        sums = self._allsum(np.stack((
            np.sum(residual * residual, axis=0),
            np.sum(rhs * rhs, axis=0),
            delta_local, outlet_local, delta_abs_local, scale_local)))
        residual2, rhs2, delta, outlet, delta_abs, step_scale = sums
        relative_norm = np.sqrt(residual2) / np.maximum(np.sqrt(rhs2), 1.e-300)
        self.relative_max = np.maximum(self.relative_max, relative_norm)
        self.relative_final = relative_norm
        self.exported += outlet
        self.exported_abs += np.abs(outlet)
        step_error = delta + outlet - self.addition_sum
        step_abs = np.abs(step_error)
        step_relative = step_abs / np.maximum(step_scale, 1.e-300)
        self.cumulative += step_error
        self.max_sub = np.maximum(self.max_sub, step_abs)
        self.max_sub_relative = np.maximum(self.max_sub_relative, step_relative)
        self.substep_errors.append([float(v) for v in step_error])
        self.last_outlet = outlet
        self.last_base_scale = step_scale - delta_abs
        self.wall = getattr(self, 'wall', 0.) + perf_counter() - started
        return dict(residual_relative=relative_norm, step_error=step_error,
                    step_relative=step_relative, scaled_defect=scaled,
                    residual_abs_max=residual_max)

    def repeat(self, count):
        """Account for exact stationary repeat steps without another solve."""
        if count <= 0:
            return
        started = perf_counter()
        if self.last_outlet is None or self.last_base_scale is None:
            raise ValueError('No stationary step to repeat')
        step_error = self.last_outlet - self.addition_sum
        step_abs = np.abs(step_error)
        step_relative = step_abs / np.maximum(self.last_base_scale, 1.e-300)
        row = [float(v) for v in step_error]
        self.cumulative += count * step_error
        self.max_sub = np.maximum(self.max_sub, step_abs)
        self.max_sub_relative = np.maximum(self.max_sub_relative, step_relative)
        self.substep_errors.extend([row[:] for _ in range(int(count))])
        self.exported += count * self.last_outlet
        self.exported_abs += count * np.abs(self.last_outlet)
        self.wall = getattr(self, 'wall', 0.) + perf_counter() - started

    def finish(self, x, diagnostic_s=0.):
        started = perf_counter()
        final_inventory = self.volume @ x
        final_abs = np.sum(np.abs(self.volume[:, None] * x), axis=0)
        final_packed = self._allsum(np.stack((final_inventory, final_abs,
                                              self.exported, self.exported_abs)))
        final_inventory, final_abs, exported, exported_abs = final_packed
        inlet = self.steps * self.addition_sum
        full_error = (final_inventory - self.initial_inventory + exported - inlet)
        full_scale = (self.initial_abs + final_abs + self.steps * self.addition_abs
                      + exported_abs)
        full_relative = np.abs(full_error) / np.maximum(full_scale, 1.e-300)
        cumulative_relative = np.abs(self.cumulative) / np.maximum(full_scale, 1.e-300)
        flux = dict(
            initial_inventory_mol=[float(v) for v in self.initial_inventory],
            final_inventory_mol=[float(v) for v in final_inventory],
            inlet_mol=[float(v) for v in inlet],
            exported_mol=[float(v) for v in exported],
            full_step_error_mol=[float(v) for v in full_error],
            full_step_relative_error=[float(v) for v in full_relative],
            cumulative_error_mol=[float(v) for v in self.cumulative],
            cumulative_relative_error=[float(v) for v in cumulative_relative],
            cumulative_vs_full_error_mol=[float(v) for v in self.cumulative - full_error],
            max_substep_error_mol=[float(v) for v in self.max_sub],
            max_substep_relative_error=[float(v) for v in self.max_sub_relative],
            substep_error_mol=self.substep_errors,
            scale_mol=[float(v) for v in full_scale])
        if len(self.substep_errors) != self.steps:
            raise ValueError('Incomplete transport flux substep ledger')
        elapsed = getattr(self, 'wall', 0.) + perf_counter() - started + float(diagnostic_s)
        return dict(
            component_relative_residual=[float(v) for v in self.relative_max],
            component_final_relative_residual=[float(v) for v in self.relative_final],
            component_local_scaled_defect=[float(v) for v in self.scaled_max],
            component_final_local_scaled_defect=[float(v) for v in self.scaled_final],
            component_correction_magnitude=[float(v) for v in self.correction_max],
            component_relative_correction=[float(v) for v in self.relative_correction_max],
            component_final_correction=[float(v) for v in self.correction_final],
            component_final_relative_correction=[float(v) for v in self.relative_correction_final],
            flux=flux, backward_limit=controls.BACKWARD, update_limit=controls.LINEAR,
            diagnostic_s=float(elapsed))


def merge_component_results(results, boundaries, steps):
    """Join disjoint component-group diagnostics into one full-column record."""
    if len(results) == 1:
        return {key: results[0][key] for key in COMPONENT_KEYS if key in results[0]}
    def joined(key):
        values = []
        for result, (lo, hi) in zip(results, zip(boundaries[:-1], boundaries[1:]), strict=True):
            array = np.asarray(result[key], dtype=float)
            if len(array) != hi - lo:
                raise ValueError('Component diagnostic width does not match its partition')
            values.append(array)
        return np.concatenate(values)
    merged = {}
    for key in ('component_relative_residual', 'component_final_relative_residual',
                'component_local_scaled_defect', 'component_final_local_scaled_defect',
                'component_correction_magnitude', 'component_relative_correction',
                'component_final_correction', 'component_final_relative_correction'):
        merged[key] = [float(v) for v in joined(key)]
    fluxes = [result['flux'] for result in results]
    flux = {}
    for key in FLUX_ARRAY_KEYS:
        flux[key] = [float(v) for v in joined_flux(fluxes, key)]
    substeps = []
    for row_index in range(steps):
        row = []
        for result, (lo, hi) in zip(results, zip(boundaries[:-1], boundaries[1:]), strict=True):
            block = result['flux']['substep_error_mol']
            if len(block) != steps:
                raise ValueError('Component flux substep count differs')
            if len(block[row_index]) != hi - lo:
                raise ValueError('Component flux width differs')
            row.extend(float(v) for v in block[row_index])
        substeps.append(row)
    flux['substep_error_mol'] = substeps
    merged['flux'] = flux
    merged['backward_limit'] = controls.BACKWARD
    merged['update_limit'] = controls.LINEAR
    merged['diagnostic_s'] = float(max(result.get('diagnostic_s', 0.) for result in results))
    return merged


def joined_flux(fluxes, key):
    values = []
    for flux in fluxes:
        values.extend(float(v) for v in flux[key])
    return values
