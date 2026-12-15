"""Preserve independent element totals when loading native SOLUTION_RAW."""
from contextlib import contextmanager
from io import StringIO
from pathlib import Path
import re
from tempfile import TemporaryDirectory


_TOTAL = re.compile(r'^\s*([A-Za-z][\w.+-]*)(\([+-]?\d+(?:\.\d+)?\))?\s+'
                    r'[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[Ee][+-]?\d+)?\s*(?:#.*)?$')


def _totals_text(rows):
    original = ''.join(line for line, _ in rows)
    qualified = {match[1][:-1]: index for index, (_, match) in enumerate(rows)
                 if match is not None and match[2] is not None}
    bare = {match[1]: index for index, (_, match) in enumerate(rows)
            if match is not None and match[2] is None}
    defer = bare.keys() & qualified.keys()
    if not any(bare[name] < qualified[name] for name in defer):
        return original, original

    # The native merge uses substr(0, pos - 1) for a qualified label.
    # It can erase a preceding unrelated bare total (Br(-1) erases B).
    # Move the affected element's rows together after the erasing rows.
    entries = [(line, match) for line, match in rows if match is not None]
    # Stable sorting retains the relative order of each element's rows.
    ordered = sorted(entries, key=lambda entry: (True, -len(entry[1][1]))
                     if entry[1][1] in defer else (False, 0))
    contents = iter(line.rstrip('\r\n') for line, _ in ordered)
    repaired = []
    for line, match in rows:
        if match is None:
            repaired.append(line)
        else:
            end = len(line.rstrip('\r\n'))
            repaired.append(next(contents) + line[end:])
    return original, ''.join(repaired)


def _native_blocks(lines):
    reading_solution = False
    totals = None
    for line in lines:
        stripped = line.strip()
        tokens = stripped.split(None, 1)
        token = tokens[0].upper() if tokens else ''
        if totals is not None:
            entry = _TOTAL.fullmatch(line.rstrip('\r\n'))
            if entry is not None or not stripped or stripped.startswith('#'):
                totals.append((line, entry))
                continue
            yield _totals_text(totals)
            totals = None
        if token == 'SOLUTION_RAW':
            reading_solution = True
        elif reading_solution and token == '-TOTALS':
            totals = []
            reading_solution = False
        elif token and not token.startswith(('-', '#')):
            reading_solution = False
        yield line, line
    if totals is not None:
        yield _totals_text(totals)


def normalize_native_input(text):
    """Reorder affected SOLUTION_RAW totals without changing chemical values."""
    if 'SOLUTION_RAW' not in text.upper():
        return text
    return ''.join(repaired for _, repaired in _native_blocks(StringIO(text, newline='')))


@contextmanager
def native_input_file(path):
    """Stage a corrected file only if needed, leaving the verified archive intact."""
    path = Path(path).resolve()
    with path.open(encoding='utf-8', newline='') as source:
        if not any(original != repaired for original, repaired in _native_blocks(source)):
            yield path
            return
        source.seek(0)
        with TemporaryDirectory(prefix='frlbm-native-raw-') as folder:
            corrected = Path(folder) / path.name
            with corrected.open('w', encoding='utf-8', newline='') as output:
                output.writelines(repaired for _, repaired in _native_blocks(source))
            yield corrected
