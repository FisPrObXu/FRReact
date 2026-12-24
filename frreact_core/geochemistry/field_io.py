"""Shared scientific VTI reader/writer (extracted from the web workbench).

Kernel, native readback and analysis code import this module instead of
``gui.vti`` so the browser workbench can be retired without losing the
field reader.  Original scope: minimal standard-library VTI reader/writer.

Supports ImageData PointData and CellData, ASCII and inline base64 binary (UInt8/16/32/64,
Int32, Float32/64), UInt32/UInt64 length headers and both byte orders, including
the VTK zlib block compressor used by OpenLB's VTM writer.  This is a visualization
and import helper only; the authoritative reader remains OpenLB's
BlockVTIreader3D.
"""

from __future__ import annotations

import base64
import struct
import xml.etree.ElementTree as ET
import zlib
from pathlib import Path


def _extent(text: str) -> tuple[int, int, int, int, int, int]:
    values = [int(v) for v in text.split()]
    if len(values) != 6:
        raise ValueError(f"invalid VTK extent: {text!r}")
    return tuple(values)  # type: ignore[return-value]


def _attrs(node: ET.Element) -> dict:
    return {k: v for k, v in node.attrib.items()}


def parse_vti(path: Path, *, association: str = "PointData") -> dict:
    if association not in ("PointData", "CellData"):
        raise ValueError(f"unsupported VTI data association: {association}")
    root = ET.parse(path).getroot()
    image = root.find("ImageData")
    if image is None:
        raise ValueError("not an ImageData VTI")
    piece = image.find("Piece")
    if piece is None:
        raise ValueError("VTI has no Piece")
    whole = _extent(image.attrib.get("WholeExtent", "0 -1 0 -1 0 -1"))
    part = _extent(piece.attrib.get("Extent", image.attrib.get("WholeExtent", "0 -1 0 -1 0 -1")))
    extra = int(association == "PointData")
    nx = part[1] - part[0] + extra
    ny = part[3] - part[2] + extra
    nz = part[5] - part[4] + extra
    header = {
        "file": str(path),
        "whole_extent": whole,
        "piece_extent": part,
        "shape_xyz": [nx, ny, nz],
        "origin": [float(v) for v in image.attrib.get("Origin", "0 0 0").split()],
        "spacing": [float(v) for v in image.attrib.get("Spacing", "1 1 1").split()],
        "compressor": root.attrib.get("compressor", ""),
        "byte_order": root.attrib.get("byte_order", "LittleEndian"),
        "header_type": root.attrib.get("header_type", "UInt32"),
        "arrays": [],
    }
    associated_data = piece.find(association)
    if associated_data is None:
        return {"header": header, "arrays": {}}
    arrays = {}
    for node in associated_data.findall("DataArray"):
        name = node.attrib.get("Name", "")
        if not name:
            continue
        dtype = node.attrib.get("type", "Float32")
        ncomp = int(node.attrib.get("NumberOfComponents", "1"))
        if ncomp <= 0:
            raise ValueError(f"array {name}: NumberOfComponents must be positive")
        fmt = node.attrib.get("format", "ascii")
        text = (node.text or "").strip()
        values = _decode_values(text, fmt, dtype, header["compressor"], ncomp,
                                header["header_type"], header["byte_order"])
        expected = nx * ny * nz * ncomp
        if len(values) != expected:
            raise ValueError(f"array {name}: got {len(values)} values, expected {expected}")
        arrays[name] = {"type": dtype, "ncomp": ncomp, "values": values}
        header["arrays"].append({"name": name, "type": dtype, "ncomp": ncomp, "format": fmt})
    return {"header": header, "arrays": arrays}


def _binary_layout(header_type: str, byte_order: str) -> tuple[str, str, int]:
    if byte_order not in ("LittleEndian", "BigEndian"):
        raise ValueError(f"unsupported VTI byte_order: {byte_order}")
    if header_type not in ("UInt32", "UInt64"):
        raise ValueError(f"unsupported VTI header_type: {header_type}")
    return ("<" if byte_order == "LittleEndian" else ">",
            "I" if header_type == "UInt32" else "Q",
            4 if header_type == "UInt32" else 8)


def _decode_values(text: str, fmt: str, dtype: str, compressor: str, ncomp: int,
                   header_type: str = "UInt32", byte_order: str = "LittleEndian") -> list[int | float]:
    if fmt == "ascii":
        if dtype in ("UInt64", "uint64", "unsigned_long_long"):
            values = [int(token, 10) for token in text.split()]
            if any(value < 0 or value >= 2**64 for value in values):
                raise ValueError("UInt64 VTI value outside its unsigned range")
            return values
        return [float(v) for v in text.split()]
    # Appended arrays need offsets into AppendedData; they are not inline binary.
    if fmt != "binary":
        raise ValueError(f"unsupported VTI format: {fmt}")
    if compressor not in ("", "vtkZLibDataCompressor"):
        raise ValueError(f"unsupported VTI compressor: {compressor}")
    endian, word, header_bytes = _binary_layout(header_type, byte_order)
    types = {
        "Float32": "f", "float": "f", "Float64": "d", "double": "d",
        "UInt8": "B", "uint8": "B", "unsigned_char": "B",
        "UInt16": "H", "uint16": "H", "unsigned_short": "H",
        "UInt32": "I", "uint32": "I", "unsigned_int": "I",
        "UInt64": "Q", "uint64": "Q", "unsigned_long_long": "Q",
        "Int32": "i", "int32": "i",
    }
    if dtype not in types:
        raise ValueError(f"unsupported VTI dtype: {dtype}")
    raw = _decode_binary_payload(text, compressor)
    if compressor:
        raw = _zlib_blocks(raw, dtype, ncomp, header_type, byte_order)
    else:
        if len(raw) < header_bytes:
            raise ValueError(f"truncated VTI {header_type} length header")
        declared = struct.unpack_from(endian + word, raw)[0]
        actual = len(raw) - header_bytes
        if declared != actual:
            raise ValueError(f"VTI payload length {actual} != declared {declared}")
        raw = memoryview(raw)[header_bytes:]
    code = types[dtype]
    width = struct.calcsize(endian + code)
    if len(raw) % width:
        raise ValueError(f"{dtype} payload length is not divisible by {width}")
    # Avoid a per-voxel format string and a volume-sized intermediate tuple.
    return [value for (value,) in struct.iter_unpack(endian + code, raw)]


def _decode_binary_payload(text: str, compressor: str) -> bytes:
    """Decode continuous or separately padded VTK base64 segments.

    OpenLB encodes its zlib header and data separately. Some uncompressed VTK
    writers likewise encode the byte-length header separately from the values.
    Normalize XML whitespace before finding padding, and never discard a tail
    after the first padded segment.
    """
    encoded = "".join(text.split())
    parts = []
    start = 0
    while start < len(encoded):
        first = encoded.find("=", start)
        if first < 0:
            stop = len(encoded)
        else:
            stop = first + 1
            while stop < len(encoded) and encoded[stop] == "=":
                stop += 1
        try:
            parts.append(base64.b64decode(encoded[start:stop], validate=True))
        except ValueError as exc:
            raise ValueError("invalid VTI base64 payload") from exc
        start = stop
    return b"".join(parts)


def _zlib_blocks(raw: bytes, dtype: str, ncomp: int, header_type: str = "UInt32",
                 byte_order: str = "LittleEndian") -> bytes:
    endian, word, width = _binary_layout(header_type, byte_order)
    if len(raw) < 3 * width:
        raise ValueError("truncated VTK zlib header")
    nblocks, block_size, last_size = struct.unpack_from(endian + word * 3, raw)
    if nblocks <= 0 or nblocks > 1_000_000:
        raise ValueError(f"invalid VTK zlib block count: {nblocks}")
    if block_size <= 0 or last_size > block_size:
        raise ValueError("invalid VTK zlib block sizes")
    pos = (3 + nblocks) * width
    if len(raw) < pos:
        raise ValueError("truncated VTK zlib size table")
    sizes = struct.unpack_from(endian + str(nblocks) + word, raw, 3 * width)
    if sum(sizes) != len(raw) - pos:
        raise ValueError("VTK zlib compressed payload length differs from size table")
    out = bytearray()
    for i, size in enumerate(sizes):
        chunk = raw[pos:pos + size]
        pos += size
        expected = (last_size or block_size) if i == nblocks - 1 else block_size
        try:
            decoder = zlib.decompressobj()
            block = decoder.decompress(chunk, expected + 1)
        except zlib.error as exc:
            raise ValueError("invalid VTK zlib compressed block") from exc
        if not decoder.eof or decoder.unused_data or decoder.unconsumed_tail:
            raise ValueError("invalid VTK zlib compressed block boundary")
        if len(block) != expected:
            raise ValueError(f"VTK zlib block {i}: got {len(block)} bytes, expected {expected}")
        out.extend(block)
    return bytes(out)


def array_slice(vti: dict, name: str, component: int = 0, z_index: int | None = None,
                stride: int = 1) -> dict:
    arrays = vti["arrays"]
    if name not in arrays:
        raise ValueError(f"array not found: {name}")
    header = vti["header"]
    nx, ny, nz = header["shape_xyz"]
    arr = arrays[name]
    ncomp = arr["ncomp"]
    if component < 0 or component >= ncomp:
        raise ValueError(f"component out of range: {component}")
    if z_index is None:
        z_index = nz // 2
    z_index = max(0, min(nz - 1, int(z_index)))
    stride = max(1, int(stride))
    values = []
    for y in range(0, ny, stride):
        row = []
        for x in range(0, nx, stride):
            idx = ((z_index * ny + y) * nx + x) * ncomp + component
            row.append(arr["values"][idx])
        values.append(row)
    flat = [v for row in values for v in row]
    return {
        "array": name,
        "component": component,
        "ncomp": ncomp,
        "z_index": z_index,
        "shape_xyz": [nx, ny, nz],
        "slice_shape_yx": [len(values), len(values[0]) if values else 0],
        "stride": stride,
        "min": min(flat) if flat else None,
        "max": max(flat) if flat else None,
        "values": values,
    }


def write_label_vti(path: Path, values_xyz: list[int], nx: int, ny: int, nz: int,
                    spacing: list[float], origin: list[float]) -> None:
    """Write an ASCII VTI label volume with X fastest (values_xyz order)."""
    if len(values_xyz) != nx * ny * nz:
        raise ValueError("label count does not match shape")
    payload = " ".join(str(int(v)) for v in values_xyz)
    text = (
        '<?xml version="1.0"?>\n'
        '<VTKFile type="ImageData" version="0.1" byte_order="LittleEndian">\n'
        f'<ImageData WholeExtent="0 {nx - 1} 0 {ny - 1} 0 {nz - 1}" '
        f'Origin="{origin[0]:.17g} {origin[1]:.17g} {origin[2]:.17g}" '
        f'Spacing="{spacing[0]:.17g} {spacing[1]:.17g} {spacing[2]:.17g}">\n'
        f'<Piece Extent="0 {nx - 1} 0 {ny - 1} 0 {nz - 1}">\n'
        '<PointData Scalars="ctpro_flow_label">\n'
        '<DataArray type="Float32" Name="ctpro_flow_label" NumberOfComponents="1" '
        f'format="ascii">{payload}</DataArray>\n'
        '</PointData><CellData/></Piece></ImageData></VTKFile>\n'
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="ascii")


def write_binary_vti(path: Path, values_xyz: list[int], nx: int, ny: int, nz: int,
                     spacing: list[float], origin: list[float]) -> None:
    """Write a solver-readable 0/1 geometry VTI with X fastest order."""
    if len(values_xyz) != nx * ny * nz:
        raise ValueError("binary array count does not match shape")
    if any(int(v) not in (0, 1) for v in values_xyz):
        raise ValueError("binary geometry only accepts 0/1")
    payload = " ".join(str(int(v)) for v in values_xyz)
    text = (
        '<?xml version="1.0"?>\n'
        '<VTKFile type="ImageData" version="0.1" byte_order="LittleEndian">\n'
        f'<ImageData WholeExtent="0 {nx - 1} 0 {ny - 1} 0 {nz - 1}" '
        f'Origin="{origin[0]:.17g} {origin[1]:.17g} {origin[2]:.17g}" '
        f'Spacing="{spacing[0]:.17g} {spacing[1]:.17g} {spacing[2]:.17g}">\n'
        f'<Piece Extent="0 {nx - 1} 0 {ny - 1} 0 {nz - 1}">\n'
        '<PointData Scalars="ctpro_pore">\n'
        '<DataArray type="UInt8" Name="ctpro_pore" NumberOfComponents="1" '
        f'format="ascii">{payload}</DataArray>\n'
        '</PointData><CellData/></Piece></ImageData></VTKFile>\n'
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="ascii")


def raw_labels_to_vti(raw_path: Path, shape_zyx: list[int], out_path: Path,
                      spacing: list[float], origin: list[float]) -> dict:
    """Convert a ZYX C-order uint8 label RAW to a solver-readable VTI.

    The payload order z,y,x is exactly the X-fastest order expected by the VTI
    PointData array; no resampling or axis flipping is performed.
    """
    nz, ny, nx = [int(v) for v in shape_zyx]
    data = raw_path.read_bytes()
    expected = nx * ny * nz
    if len(data) != expected:
        raise ValueError(f"raw label size {len(data)} != shape product {expected}")
    allowed = {10, 20, 30, 40, 50, 0, 1}
    bad = sorted({int(v) for v in data if int(v) not in allowed})
    if bad:
        raise ValueError(f"raw labels contain unsupported values: {bad[:10]}")
    write_label_vti(out_path, [int(v) for v in data], nx, ny, nz, spacing, origin)
    return {"shape_zyx": [nz, ny, nx], "count": expected, "path": str(out_path)}
