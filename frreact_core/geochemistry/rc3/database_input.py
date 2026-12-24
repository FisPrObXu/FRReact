"""Stage registered PHREEQC databases so a UTF-8 BOM cannot reach the parser.

PHREEQC's ``read_input`` only treats a line beginning with ``#`` as a comment.
A UTF-8 BOM before the first comment therefore makes the line look like
unrecognized input and emits ``Unknown input, no keyword has been specified.``
once per parser pass.  The registered Thermoddem asset carries such a BOM.
Never edit or re-hash the registered asset in place: stage a byte-identical
copy without the three BOM bytes for the duration of ``LoadDatabase`` only.
"""
from contextlib import contextmanager
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

_UTF8_BOM = b"\xef\xbb\xbf"


@contextmanager
def phreeqc_database(path):
    """Yield ``path`` or a temporary BOM-free copy with the same filename."""
    path = Path(path)
    with path.open("rb") as source:
        prefix = source.read(len(_UTF8_BOM))
    if prefix != _UTF8_BOM:
        yield path
        return
    with TemporaryDirectory(prefix="frreact-phreeqc-db-") as folder:
        staged = Path(folder) / path.name
        with path.open("rb") as source, staged.open("wb") as target:
            source.seek(len(_UTF8_BOM))
            shutil.copyfileobj(source, target)
        yield staged
