#!/usr/bin/env python3
"""Per-figure result.md sidecar (all explanatory text lives here)."""
from __future__ import annotations

import re
from typing import Iterable

SECTIONS = ["Caption", "Result", "Scientific status", "Data provenance",
            "Variables", "Processing parameters", "Quality control",
            "Limitations", "Reproduction"]


def _bullets(items: Iterable[str]) -> str:
    items = [str(x) for x in items if x]
    return "\n".join(f"- {x}" for x in items) if items else "- none"


def build_result_md(*, number: str, title: str, caption: str, result: str,
                    status: str, provenance: dict, variables: list[str],
                    processing: dict, qc: list[str], limitations: list[str],
                    reproduction: str) -> str:
    proc = []
    for key, value in processing.items():
        if isinstance(value, (dict, list, tuple)):
            value = ", ".join(f"{k}={v}" for k, v in value.items()) if isinstance(value, dict) else ", ".join(map(str, value))
        proc.append(f"- **{key}**: {value}")
    prov = []
    for key, value in provenance.items():
        if isinstance(value, dict):
            prov.append(f"- **{key}**: `{value.get('path', '')}` (SHA-256 `{value.get('sha256', '')}`)")
        else:
            prov.append(f"- **{key}**: {value}")
    return f"""# Figure {number} — {title}

## Caption
{caption.strip()}

## Result
{result.strip()}

## Scientific status
{status}

## Data provenance
{chr(10).join(prov) if prov else '- none'}

## Variables
{_bullets(variables)}

## Processing parameters
{chr(10).join(proc) if proc else '- none'}

## Quality control
{_bullets(qc)}

## Limitations
{_bullets(limitations)}

## Reproduction
{reproduction.strip()}
"""


def parse_result_md(text: str) -> dict:
    out = {}
    current = None
    buf: list[str] = []
    for line in text.splitlines():
        m = re.match(r"^## (.+)$", line.strip())
        if m:
            if current:
                out[current] = "\n".join(buf).strip()
            current = m.group(1).strip()
            buf = []
        elif current:
            buf.append(line)
    if current:
        out[current] = "\n".join(buf).strip()
    title = text.splitlines()[0].lstrip("# ").strip() if text else ""
    out["_title"] = title
    return out
