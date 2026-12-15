#!/usr/bin/env python3
"""Read-only desktop index health check."""
from __future__ import annotations
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from frreact_desktop.core.catalog import Catalog
from frreact_desktop.core.index_health import (
    health_report, repair_run_output_dirs, report_text,
)


def main() -> int:
    deep = "--deep" in sys.argv
    catalog = Catalog()
    if "--fix-paths" in sys.argv:
        print("修复索引路径（只更新 output_dir，不移动科研文件）……")
        print(repair_run_output_dirs(catalog))
    report = health_report(catalog, deep_paths=deep)
    print(report_text(report))
    catalog.close()
    return 1 if report["issues"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
