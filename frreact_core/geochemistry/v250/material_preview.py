"""Observed and conditionally assigned ROI fields, available before any solver runs."""
import base64
import math

import numpy as np

from geochemistry.v200.structure import load_layer
from . import mineral_basis
from .native_structure import class_colors


def _encode(a,dtype):
    return base64.b64encode(np.ascontiguousarray(a,dtype=dtype).tobytes()).decode('ascii')


def class_x_support(labels, mask):
    """Count native ROI voxels and locate the first maximum-area yz plane per class."""
    support = {}
    for x in range(labels.shape[2]):
        plane = labels[:, :, x][mask[:, :, x] != 0]
        ids, counts = np.unique(plane, return_counts=True)
        for code, count in zip(ids, counts, strict=True):
            key, n = str(int(code)), int(count)
            row = support.setdefault(key, dict(voxels=0, first_x=x, last_x=x,
                                               peak_x=x, peak_voxels=0))
            row['voxels'] += n
            row['last_x'] = x
            if n > row['peak_voxels']:
                row.update(peak_x=x, peak_voxels=n)
    return dict(sorted(support.items(), key=lambda item: int(item[0])))


def scene(reg,layer,index=None):
    if layer not in ('phase','hydraulic'):
        raise ValueError('选择已登记的结构或水力类别')
    ref,labels=load_layer(reg,layer)
    _,gray=load_layer(reg,'ct')
    _,mask=load_layer(reg,'roi')
    display_dtype = '<u8' if labels.dtype.itemsize==8 else '<u4'
    info=dict(coordinates=reg.coordinates(),labels_sha256=ref['sha256'],label_dtype=display_dtype,
              view='−x toward +x, +z up, high y left')
    if index is not None:
        if not 0<=index<labels.shape[2]:
            raise ValueError('x 剖面超出范围')
        return info|dict(slice_x=index,display_shape=labels.shape[:2],gray=_encode(gray[:,:,index],'<u2'),
                         labels=_encode(labels[:,:,index],display_dtype),mask=_encode(mask[:,:,index]!=0,'u1'))
    step=max(1,math.ceil(max(labels.shape)/64))
    address=(slice(None,None,step),)*3
    support=class_x_support(labels,mask)
    return info|dict(step=step,display_shape=labels[address].shape,gray=_encode(gray[address],'<u2'),
                     labels=_encode(labels[address],display_dtype),mask=_encode(mask[address]!=0,'u1'),
                     gray_range=[int(gray.min()),int(gray.max())],counts={k:v['voxels'] for k,v in support.items()},
                     class_x_support=support,class_colors=class_colors(support),
                     molar_volume_cm3_mol=mineral_basis.SUPPORTED)
