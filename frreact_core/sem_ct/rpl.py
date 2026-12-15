"""Oxford RPL layout and bounded native EDS counts."""
import re

import numpy as np

RPL_KEY = re.compile(r'\(MLX::([A-Z-]+)\s+([^()]+)\)')


def layout(header, size):
    """Interpret the acquisition's explicit MLX RPL fields."""
    pairs = RPL_KEY.findall(header)
    meta = dict(pairs)
    if len(meta) != len(pairs):
        raise ValueError('RPL 含重复字段')
    try:
        shape = tuple(int(meta[key]) for key in ('DEPTH', 'HEIGHT', 'WIDTH'))
        offset = int(meta['OFFSET'])
        width = int(meta['DATA-LENGTH'])
        kind = {':signed': 'i', ':unsigned': 'u'}[meta['DATA-TYPE']]
        endian = {':little-endian': '<', ':big-endian': '>'}[meta['BYTE-ORDER']]
        order = {':image': 'CYX', ':vector': 'YXC'}[meta['RECORD-BY']]
    except (KeyError, ValueError) as exc:
        raise ValueError('RPL 缺少明确的整数数据布局') from exc
    depth, ny, nx = shape
    if min(shape) < 1 or width not in (1, 2, 4) or offset < 0 or offset+depth*ny*nx*width != size:
        raise ValueError('RPL 的尺寸或偏移与 RAW 字节数不符')
    return dict(shape_cyx=list(shape), offset=offset, dtype=endian+kind+str(width), storage_order=order)


def bounds(range_, maximum):
    if (not isinstance(range_, list) or len(range_) != 2
            or any(type(v) is not int for v in range_) or not 0 <= range_[0] < range_[1] <= maximum):
        raise ValueError('请输入半开区间 [起点,终点)，并限制在采集网格内')
    return range_


def counts(raw, spec, channels, u, v):
    depth, ny, nx = spec['shape_cyx']
    c0, c1 = bounds(channels, depth)
    u0, u1 = bounds(u, nx)
    v0, v1 = bounds(v, ny)
    if (u1-u0)*(v1-v0) > 1_048_576 or (u1-u0)*(v1-v0)*(c1-c0) > 2_147_483_648:
        raise ValueError('选区超出单次原生计数范围')
    shape = (depth, ny, nx) if spec['storage_order']=='CYX' else (ny,nx,depth)
    data = np.memmap(raw,dtype=spec['dtype'],mode='r',offset=spec['offset'],shape=shape)
    pixels = np.zeros((v1-v0,u1-u0),dtype=np.int64)
    spectrum = np.zeros(c1-c0,dtype=np.int64)
    for start in range(c0,c1,16):
        end = min(start+16,c1)
        if spec['storage_order']=='CYX':
            band = data[start:end,v0:v1,u0:u1]
        else:
            band = np.moveaxis(data[v0:v1,u0:u1,start:end], -1, 0)
        if int(band.min()) < 0:
            raise ValueError('选择范围含负计数，原生计数解释需要重新核查')
        pixels += band.sum(axis=0,dtype=np.int64)
        spectrum[start-c0:end-c0] = band.sum(axis=(1,2),dtype=np.int64)
    if pixels.sum(dtype=np.int64) != spectrum.sum(dtype=np.int64):
        raise ValueError('计数图与谱和不闭合')
    return pixels, spectrum


