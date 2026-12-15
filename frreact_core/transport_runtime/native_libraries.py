"""Check every loaded MPI and solver library against its qualification hash."""
from pathlib import Path
from project_results.store import sha256_file
def libraries(qualified):
    import phreeqcrm  # Load the native wrapper before checking the mapped shared objects.
    paths={line.split()[-1] for line in Path('/proc/self/maps').read_text().splitlines() if '/' in line}
    paths={p for p in paths if any(k in p for k in ('/libpetsc.so','/libmpi.so','/libsuperlu_dist.so','/_phreeqcrm.'))}
    actual={path:sha256_file(Path(path)) for path in paths}
    if actual!=qualified:
        raise RuntimeError(f'Mapped solver libraries differ from the qualified run {sorted(paths)}')
    return actual



