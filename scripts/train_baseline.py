from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

from _bootstrap import bootstrap


def main() -> None:
    bootstrap()
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-root", default=Path(__file__).resolve().parents[1])
    parser.add_argument("--data-path", required=True)
    parser.add_argument("--run-name", default="baseline_run")
    parser.add_argument("--max-behavior-len", type=int)
    parser.add_argument("--maxlen", type=int, default=None)
    args = parser.parse_args()
    maxlen = int(args.max_behavior_len) if args.max_behavior_len is not None else int(args.maxlen or 101)

    project_root = Path(args.project_root).resolve()
    baseline_root = project_root / "external" / "baseline_2025"
    env = os.environ.copy()
    env["TRAIN_DATA_PATH"] = args.data_path
    env["TRAIN_LOG_PATH"] = str(project_root / "outputs" / "logs" / args.run_name)
    env["TRAIN_TF_EVENTS_PATH"] = str(project_root / "outputs" / "logs" / f"{args.run_name}_tb")
    env["TRAIN_CKPT_PATH"] = str(project_root / "outputs" / "checkpoints" / args.run_name)
    subprocess.run(
        [sys.executable, str(baseline_root / "main.py"), "--maxlen", str(maxlen)],
        cwd=baseline_root,
        env=env,
        check=True,
    )


if __name__ == "__main__":
    main()
