"""Read configuration and optional native load report, with no queue or reaction."""
import argparse
import json
import os
import sys
from pathlib import Path

from ..core.chemistry import check_review, review, GEMS
from frreact_core.geochemistry.v250.gem_system import register


def main():
    if sys.argv[1:2] == ["ht"]:
        # The desktop invokes this single-point command in its own process.
        # Loading the CT table adapter must not create an MPI communicator.
        os.environ.update(MPI4PY_RC_INITIALIZE="0", MPI4PY_RC_FINALIZE="0")
        from .continuous_ht import main as continuous
        return continuous(sys.argv[2:])
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("file", type=Path, help="Qt chemistry review or -j system list")
    parser.add_argument("--source", help="source and version for a new .lst binding")
    parser.add_argument("--mode", choices=["AIA", "SIA"])
    parser.add_argument("--load", action="store_true", help="read the system through a native worker")
    options = parser.parse_args()
    try:
        if options.file.suffix.lower() == ".lst":
            binding = register(options.file, options.source, options.mode or "AIA")
            record = review(dict(chemistry_engine=GEMS, gem_system=binding))
        else:
            if options.source or options.mode:
                parser.error("create a new review to change source or mode")
            record = json.loads(options.file.read_bytes())
        spec = check_review(record)
        if options.load:
            if spec["chemistry_engine"] != GEMS:
                parser.error("native system inspection requires a GEMS3K review")
            from geochemistry.v250.partitioned_reaction import ReactionWorker
            from geochemistry.v250.gem_amounts import audit_dbr
            from geochemistry.v250.gem_ranks import runtime_identity
            from geochemistry.v250.gem_system import fingerprint
            worker = ReactionWorker(0, 1)
            # Native spdlog writes to fd 1. Keep stdout machine-readable in this CLI.
            output = os.dup(1)
            try:
                sys.stdout.flush()
                os.dup2(2, 1)
                identity = worker.load_system({k:spec[k] for k in ("chemistry_engine","gem_system","resolved_phases")
                                               if k in spec})
                record = dict(record, native=identity, solved=False,
                              runtime_sha256=fingerprint(runtime_identity(identity)),
                              initial_dbr_audit=audit_dbr(spec["gem_system"],worker.engine.dump()))
            finally:
                os.dup2(output, 1)
                os.close(output)
                worker.close()
        print(json.dumps(record, ensure_ascii=False, indent=2, allow_nan=False))
    except (TypeError, KeyError, ValueError, RuntimeError, OSError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
