"""One-to-one translation of observed CT codes to reviewed material IDs, before coarsening."""
from hashlib import sha256
import numpy as np


def label_mapping(labels, classes, spec, *, apply=False):
    """Return provenance and optionally the model mask. Never rewrite the native uint8 volume."""
    if labels.dtype != np.uint8 or not labels.flags.c_contiguous or not labels.size:
        raise ValueError('CT requires an unmodified, contiguous uint8 label volume')
    declared = spec.get('class_map', {})
    if not isinstance(declared, dict):
        raise ValueError('class_map must be an object mapping native CT codes to material IDs')
    codes = {str(i) for i in range(256)}
    if not set(classes) <= codes or not declared.keys() <= codes or any(
            not isinstance(v, str) or v not in codes for v in declared.values()):
        raise ValueError('Use canonical decimal strings from 0 to 255 for CT and material codes')
    table = declared or {k: k for k in classes}
    # The common capacity operator has two retained-rock slots. A specimen
    # can explicitly have only one rock. No CT label is invented for the other.
    empty = spec.get('empty_body_slots', [])
    if empty not in ([], ['3']) or (empty and (not declared or '3' not in classes)):
        raise ValueError('Only the second body slot may be declared empty')
    required = set(classes) - set(empty)
    if len(table) != len(required) or set(table.values()) != required:
        raise ValueError('class_map must cover every occupied material exactly once')
    site = spec['interface_class']
    if not {'2', '3', site} <= set(classes) or site in ('2', '3'):
        raise ValueError('Body classes and interface must be distinct, reviewed model IDs')
    reverse = {v: k for k, v in table.items()}
    lut = np.arange(256, dtype=np.uint8)
    for raw, model in table.items():
        lut[int(raw)] = int(model)
    raw_digest, model_digest = sha256(), sha256()
    counts = np.zeros(256, dtype=np.int64)
    flat = labels.reshape(-1)
    result = np.empty_like(flat) if apply else None
    # Bound the temporary storage even on large CT stacks. Index the original bytes once.
    for start in range(0, flat.size, 1 << 20):
        chunk = flat[start:start + (1 << 20)]
        counts += np.bincount(chunk, minlength=256)
        mapped = lut[chunk]
        raw_digest.update(chunk)
        model_digest.update(mapped)
        if apply:
            result[start:start + chunk.size] = mapped
    native = {str(i): int(counts[i]) for i in np.flatnonzero(counts)}
    if native.keys() != table.keys():
        raise ValueError('CT labels differ from the declared source codes. Supply an exact class_map')
    if raw_digest.hexdigest() != spec['labels']['sha256']:
        raise ValueError('Original CT bytes differ from the specimen record')
    record = dict(source_to_model=table, native_counts=native,
                  model_counts={v: native[k] for v, k in reverse.items()},
                  native_sha256=raw_digest.hexdigest(), model_sha256=model_digest.hexdigest(),
                  shared_body_source_labels=[reverse[k] for k in ('2', '3') if k in reverse],
                  interface_source_label=reverse[site])
    if empty:
        record['empty_body_slots'] = empty
        record['model_counts']['3'] = 0
    return record, result.reshape(labels.shape) if apply else None
