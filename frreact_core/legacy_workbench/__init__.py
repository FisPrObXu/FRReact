"""Legacy job-store and solver-scheduling backend extracted from the web GUI.

The scientific kernel (``geochemistry.v200``) still needs the historical project
directory, job journal and solver launcher that used to live in the browser
workbench.  Keeping that backend here lets the web frontend be retired without
rewriting validated kernel code; the module only exposes local file/job helpers
(the HTTP server and HTML views in ``flow_workbench`` are not started).
"""
from __future__ import annotations

import sys
from pathlib import Path

_PACKAGE = Path(__file__).resolve().parent
if str(_PACKAGE) not in sys.path:
    sys.path.insert(0, str(_PACKAGE))
