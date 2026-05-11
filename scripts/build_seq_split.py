from __future__ import annotations

import argparse
import logging
from pathlib import Path

from _bootstrap import bootstrap

bootstrap()

from src.data.split_builder import write_seq_target_split_parquet
from src.utils.logging import setup_logging


def _resolve_path(path: str) -> str:
    return str(Path(path).expanduser().resolve())


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seq-path", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--batch-size", type=int, default=100_000)
    parser.add_argument("--train-name", default="train.parquet")
    parser.add_argument("--valid-name", default="valid.parquet")
    parser.add_argument("--test-name", default="test.parquet")
    args = parser.parse_args()
    seq_path = _resolve_path(args.seq_path)
    output_dir = _resolve_path(args.output_dir)

    setup_logging()
    logger = logging.getLogger(__name__)
    train_path, valid_path, test_path = write_seq_target_split_parquet(
        seq_path=seq_path,
        output_dir=output_dir,
        batch_size=int(args.batch_size),
        train_name=str(args.train_name),
        valid_name=str(args.valid_name),
        test_name=str(args.test_name),
    )
    logger.info("Sequence split completed: train=%s valid=%s test=%s", train_path, valid_path, test_path)


if __name__ == "__main__":
    main()
