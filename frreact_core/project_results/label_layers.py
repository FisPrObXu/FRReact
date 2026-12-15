"""Resolve the signed A-package contract by layer name, independently of ID width."""

MAX_LABEL = 2**64 - 1
MAX_JS_INTEGER = 2**53 - 1


def valid_label_key(value):
    return (isinstance(value, str) and 0 < len(value) <= 20 and value.isascii() and value.isdecimal()
            and (value == '0' or value[0] != '0') and int(value) <= MAX_LABEL)


def json_label(code):
    """Expose wide identifiers without passing through JavaScript's rounded Number."""
    code = int(code)
    return code if code <= MAX_JS_INTEGER else str(code)


def label_path(members, stem):
    choices=[f'arrays/{stem}.{width}.raw' for width in ('uint8','uint16','uint32','uint64')]
    found=[p for p in choices if p in members]
    if len(found)>1:
        raise ValueError(f'A 包重复声明了 {stem} 标签层')
    return found[0] if found else choices[0]
