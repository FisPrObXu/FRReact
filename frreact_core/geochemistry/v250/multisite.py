"""Nested mobile precipitation supports with independent material ledgers.

The separate film owner has already been projected out of the mobile contacts.
The two inequalities (all growth, rock-only growth) suffice if the other
wetted classes in each cell admit the same subset of the rock phases.
Weights and priorities affect redistribution, never the available capacity.
"""
import numpy as np

from .interface_domains import ReactionOwners as SingleSiteOwners
from .class_precipitation import SharedBodyCapacity


def supports(ids, phases, configured, contact, volume_phases, *, labels=None, shape=None,
             body_ids=('2','3')):
    """Validate actual cell-local supports, reporting original CT codes when supplied."""
    body_ids = tuple(str(x) for x in body_ids)
    body = np.isin(ids, body_ids)
    if (not body_ids or body.sum() != len(body_ids)
            or len(configured[body]) < 1
            or not np.all(configured[body] == configured[body][0])
            or not volume_phases[body].all()):
        raise ValueError('原岩区须有相同的沉淀权限并启用全部矿相孔容反馈')
    wet = (contact > 0) & configured.any(axis=1)
    ordinary = wet & ~body
    multi = ordinary.sum(axis=1) > 1
    # Compare phase sets only where these classes actually coexist. An
    # empty/dry site supplies neither capacity nor a permission restriction.
    union = (ordinary.astype(float) @ configured) > 0
    rock = configured[body][0]
    rock_wet = wet[:, body].any(axis=1)
    bad = (rock_wet[:, None] & union & ~rock).any(axis=1)
    for group in np.flatnonzero(ordinary.any(axis=0)):
        bad |= multi & ordinary[:, group] & (union[:, ~configured[group]]).any(axis=1)
    if bad.any():
        i = int(np.flatnonzero(bad)[0])
        at = tuple(map(int, np.unravel_index(i, shape))) if shape else i
        codes = labels if labels is not None else ids
        classes = '、'.join(str(codes[j]) for j in np.flatnonzero(wet[i]))
        common = configured[wet[i]].all(axis=0)
        differences = '、'.join(str(phases[j]) for j in np.flatnonzero(union[i] & ~common))
        raise ValueError(f'共享孔容不兼容，共 {int(bad.sum())} 格，首格'
                         f'{" ZYX" if shape else ""} {at}，区 {classes}，'
                         f'沉淀权限冲突 {differences}。请核对分区反应权限')
    return body, wet, multi, union


class ReactionOwners(SingleSiteOwners):
    """Keep the qualified one-site operator and extend only multi-site cells."""

    def shared_body_capacity(self):
        m = self.mobile
        configured = m.weights > 0
        body, wet, multi, flexible = supports(m.ids, m.phases, configured, m.contact, m.volume_phases,
                                              body_ids=getattr(m, 'body_ids', ('2','3')))
        if not multi.any():
            return super().shared_body_capacity()
        rock = wet[:, body].any(axis=1)[:, None] & configured[body][0]
        mobile = rock | flexible
        exclusive = rock & ~flexible
        # Retain the original masks on single-site cells, including dry rock.
        enabled = rock.any(axis=1) | multi
        distinct = exclusive.any(axis=1) & (exclusive != mobile).any(axis=1)
        masks = np.stack((mobile & enabled[:, None], exclusive & distinct[:, None]), axis=1)
        sites = np.stack((wet, wet & body), axis=1)
        free = np.maximum(0., np.minimum(m.pore(), m.pore(selected=False)))
        releasable = (m.stock - m.fixed_stock) * m.vm

        def pad(values):
            return np.pad(values, [(0, len(self.cells))] + [(0, 0)] * (values.ndim-1))

        return SharedBodyCapacity(self.stock(), pad(np.einsum('ncg,ngp->ncp', sites, releasable)),
                                  pad(np.einsum('ncg,ng->nc', sites, free)), pad(masks), m.vm)
