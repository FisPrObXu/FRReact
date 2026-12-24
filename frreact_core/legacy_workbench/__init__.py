"""Internal project readers and solver helpers. All interfaces use the same CT readers."""
import sys
from pathlib import Path

_gui = str(Path(__file__).resolve().parents[1] / "gui")
if _gui not in sys.path:
    sys.path.insert(0, _gui)
