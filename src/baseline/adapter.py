from __future__ import annotations

import sys
from pathlib import Path


def add_external_baseline_to_path(project_root: str | Path) -> Path:
    baseline_root = Path(project_root) / "external" / "baseline_2025"
    if not baseline_root.exists():
        raise FileNotFoundError(f"Missing official baseline at {baseline_root}")
    if str(baseline_root) not in sys.path:
        sys.path.insert(0, str(baseline_root))
    return baseline_root
