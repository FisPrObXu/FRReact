"""Stream MPI diagnostics and count known retries within each CT attempt."""
from datetime import datetime, timezone
import gzip
from hashlib import sha256
from pathlib import Path
import re
import subprocess
from uuid import uuid4


# Summarise only recognised solver messages. Preserve every
# other message, including any interleaved output on the MPI stdout pipe.
RM_RETRY_LINES = frozenset(
    message+ending for ending in (b'\n', b'\r\n') for message in (
        b'WARNING: Skipping optimize equations for first 5 iterations ...',
        b'WARNING: Adding inequality to make concentrations greater than zero.',
        b'WARNING: The program has failed to converge to a numerical solution.',
    )
)
REPEAT = re.compile(rb'\[[0-9-]+ [0-9:.]+\] \[ipm\] \[warning\] SolveIpmAugmented '
                    rb'(?:\(pa_IpmAugmentedKKT=2\): rank-deficient R at \d+ of \d+|'
                    rb'\(pa_IpmQrSortPivot\): rank-deficient, rank \d+ of \d+)\r?\n')
TNODE = re.compile(
    rb'\[[0-9-]+ [0-9:.]+\] \[tnode\] (?:'
    rb'\[warning\] GEM_run\(\): NEED_GEM_AOP/SOP/ROP requested but GEMS3K was not built with '
    rb'USE_OPTIMA_SOLVER - falling back to the equivalent native (?:AIA|SIA) solve|'
    rb'\[info\] GEM_run\(\): (?:'
    rb'(?:coldleg|cgseed) attempt failed \([34]\) - re-solved with the stall escape off|'
    rb'cold AOP failed - retried from the column-generation seed|'
    rb'warm Optima call \(mode 14\) failed \([38]\) - re-solved cold as AOP|'
    rb'mode 1 failed \([34]\) - rescue): still failed|'
    rb'\[info\] GEM_run\(\): mode 1 failed \(3\) - rescue: best attempt returned)\r?\n')
MASS = re.compile(
    rb'\[[0-9-]+ [0-9:.]+\] \[gems3k\] \[warning\] Mass balance is still off after repair '
    rb'\(worst element [A-Za-z]+ +, [0-9.eE+-]+x its tolerance\)\. Try: [^\[\]\r\n]{1,1536}'
    rb"clears the solver's floor\.\r?\n")
CHUNK = 1024*1024


def relay(source, log, archive, *, compact=True):
    """Hash the input. Production uses compact archives, legacy replay can keep raw bytes."""
    h = sha256()
    size = 0
    counts = {}
    block = bytearray()
    pending = 0

    def emit(line):
        log.write(line)
        if compact:
            block.extend(line)

    def flush_counts():
        for message, n in counts.items():
            if n > 1:
                emit(f'[FRReact] x {n} including first occurrence: '.encode()+message)
        counts.clear()

    def save():
        if not block:
            return
        archive.write(gzip.compress(block, compresslevel=2, mtime=0))
        archive.flush()
        block.clear()
    for line in source:
        size += len(line)
        h.update(line)
        pending += len(line)
        if not compact:
            block.extend(line)
        boundary = b"'event':" in line or b'"event":' in line or line.startswith((b'Traceback ',b'RM_HT '))
        truncated = not line.endswith(b'\n')
        if boundary or truncated:
            # Keep summaries before the result or any unterminated tail.
            flush_counts()
        rm = not truncated and (line.startswith((b'RM_FILM_ROUNDOFF ',b'WARNING: Maximum iterations exceeded',b'WARNING: Trying ',
                            b'WARNING: Numerical method failed',b'WARNING: Element '))
              or line in RM_RETRY_LINES or line.strip()==b'but is not in solution or other phases.')
        if rm or REPEAT.fullmatch(line) or TNODE.fullmatch(line) or MASS.fullmatch(line):
            message = line if rm else line.split(b'] ', 1)[1]
            if message not in counts:
                if len(counts) >= 256:
                    flush_counts()
                emit(line)
            counts[message] = counts.get(message, 0) + 1
        else:
            emit(line)
        if pending>=CHUNK or boundary:
            # Make diagnostics durable during a long solve. A gzip member
            # boundary does not start another attempt or reset its counts.
            if not compact:
                flush_counts()
            save()
            log.flush()
            pending = 0
    flush_counts()
    save()
    return size,h.hexdigest()


def launch(args, root, env):
    root = Path(root)
    logs = root/'logs'
    logs.mkdir(exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    name = stamp+'-'+uuid4().hex[:12]+'.log.gz'
    with (root/'worker.log').open('ab') as log, (logs/name).open('xb') as archive:
        log.write(f'\n[FRReact] MPI output (known retries counted): logs/{name}\n'.encode())
        log.flush()
        with subprocess.Popen(args,cwd=root,env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT) as proc:
            size,digest = relay(proc.stdout,log,archive,compact=True)
            code = proc.wait()
        log.write(f'\n[FRReact] {name} input_bytes={size} input_sha256={digest} gzip_bytes={archive.tell()} returncode={code}\n'.encode())
    return code
