from __future__ import annotations

from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.dataset as ds
import pyarrow.parquet as pq
from tqdm import tqdm


def _replace_seq(row: dict[str, Any], seq: list[Any]) -> dict[str, Any]:
    output = dict(row)
    output["seq"] = seq
    return output


def write_seq_target_split_parquet(
    seq_path: str | Path,
    output_dir: str | Path,
    batch_size: int = 100_000,
    train_name: str = "train.parquet",
    valid_name: str = "valid.parquet",
    test_name: str = "test.parquet",
) -> tuple[Path, Path, Path]:
    dataset = ds.dataset(str(seq_path), format="parquet")
    if dataset.schema.get_field_index("user_id") < 0:
        raise ValueError("Input parquet must contain column `user_id`")
    if dataset.schema.get_field_index("seq") < 0:
        raise ValueError("Input parquet must contain column `seq`")

    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    train_path = output_path / train_name
    valid_path = output_path / valid_name
    test_path = output_path / test_name

    train_writer: pq.ParquetWriter | None = None
    valid_writer: pq.ParquetWriter | None = None
    test_writer: pq.ParquetWriter | None = None

    train_rows = 0
    valid_rows = 0
    test_rows = 0
    skipped_rows = 0
    total_batches = (dataset.count_rows() + int(batch_size) - 1) // int(batch_size)
    scanner = dataset.scanner(batch_size=int(batch_size))

    try:
        for batch in tqdm(scanner.to_batches(), total=total_batches):
            train_rows_batch: list[dict[str, Any]] = []
            valid_rows_batch: list[dict[str, Any]] = []
            test_rows_batch: list[dict[str, Any]] = []
            for row in batch.to_pylist():
                seq = row.get("seq")
                if not seq or len(seq) < 3:
                    skipped_rows += 1
                    continue
                train_rows_batch.append(_replace_seq(row, list(seq[:-2])))
                valid_rows_batch.append(_replace_seq(row, [seq[-2]]))
                test_rows_batch.append(_replace_seq(row, [seq[-1]]))

            if train_rows_batch:
                train_table = pa.Table.from_pylist(train_rows_batch, schema=dataset.schema)
                valid_table = pa.Table.from_pylist(valid_rows_batch, schema=dataset.schema)
                test_table = pa.Table.from_pylist(test_rows_batch, schema=dataset.schema)
                if train_writer is None:
                    train_writer = pq.ParquetWriter(train_path, train_table.schema, compression="snappy")
                    valid_writer = pq.ParquetWriter(valid_path, valid_table.schema, compression="snappy")
                    test_writer = pq.ParquetWriter(test_path, test_table.schema, compression="snappy")
                train_writer.write_table(train_table)
                valid_writer.write_table(valid_table)
                test_writer.write_table(test_table)
                train_rows += train_table.num_rows
                valid_rows += valid_table.num_rows
                test_rows += test_table.num_rows
    finally:
        if train_writer is not None:
            train_writer.close()
        if valid_writer is not None:
            valid_writer.close()
        if test_writer is not None:
            test_writer.close()

    if train_rows == 0 or valid_rows == 0 or test_rows == 0:
        raise ValueError(
            f"Sequence split produced empty side: train_rows={train_rows} "
            f"valid_rows={valid_rows} test_rows={test_rows} skipped_rows={skipped_rows}."
        )

    return train_path, valid_path, test_path
