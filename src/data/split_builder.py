from __future__ import annotations

import hashlib
from pathlib import Path

import pyarrow as pa
import pyarrow.dataset as ds
import pyarrow.parquet as pq
from tqdm import tqdm



def _is_test_user(user_id: int, test_ratio: float, seed: int) -> bool:
    digest = hashlib.blake2b(f"{seed}:{int(user_id)}".encode("utf-8"), digest_size=8).digest()
    threshold = int(test_ratio * ((1 << 64) - 1))
    value = int.from_bytes(digest, byteorder="little", signed=False)
    return value <= threshold


def write_seq_user_split_parquet(
    seq_path: str | Path,
    output_dir: str | Path,
    test_ratio: float = 0.2,
    seed: int = 42,
    batch_size: int = 100_000,
    train_name: str = "train.parquet",
    test_name: str = "test.parquet",
) -> tuple[Path, Path]:
    if not (0.0 < float(test_ratio) < 1.0):
        raise ValueError(f"test_ratio must be in (0,1), got {test_ratio}")

    dataset = ds.dataset(str(seq_path), format="parquet")
    user_id_index = dataset.schema.get_field_index("user_id")
    if user_id_index < 0:
        raise ValueError("Input parquet must contain column `user_id`")
    scanner = dataset.scanner(batch_size=batch_size)

    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    train_path = output_path / train_name
    test_path = output_path / test_name

    train_writer: pq.ParquetWriter | None = None
    test_writer: pq.ParquetWriter | None = None

    train_rows = 0
    test_rows = 0
    total_batches = (dataset.count_rows() + batch_size - 1) // batch_size
    for batch in tqdm(scanner.to_batches(), total=total_batches):
        user_ids = batch.column(user_id_index).to_pylist()
        train_indices: list[int] = []
        test_indices: list[int] = []
        for row_idx, user_id in enumerate(user_ids):
            if user_id is None:
                train_indices.append(row_idx)
                continue
            if _is_test_user(int(user_id), test_ratio=float(test_ratio), seed=int(seed)):
                test_indices.append(row_idx)
            else:
                train_indices.append(row_idx)

        if train_indices:
            train_batch = batch.take(pa.array(train_indices, type=pa.int32()))
            if train_writer is None:
                train_writer = pq.ParquetWriter(train_path, train_batch.schema, compression="snappy")
            train_writer.write_batch(train_batch)
            train_rows += train_batch.num_rows
        if test_indices:
            test_batch = batch.take(pa.array(test_indices, type=pa.int32()))
            if test_writer is None:
                test_writer = pq.ParquetWriter(test_path, test_batch.schema, compression="snappy")
            test_writer.write_batch(test_batch)
            test_rows += test_batch.num_rows

    if train_writer is not None:
        train_writer.close()
    if test_writer is not None:
        test_writer.close()

    if train_rows == 0 or test_rows == 0:
        raise ValueError(
            f"Split produced empty side: train_rows={train_rows}, test_rows={test_rows}. "
            "Adjust test_ratio/seed."
        )

    return train_path, test_path
