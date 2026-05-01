from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pyarrow.dataset as ds
import torch


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mm-emb-path", required=True)
    parser.add_argument("--output-path", required=True)
    args = parser.parse_args()

    dataset = ds.dataset(str(args.mm_emb_path), format="parquet")
    table = dataset.to_table(columns=["emb"])
    data = table.to_pydict()
    embeddings = [
        np.asarray(embedding, dtype=np.float32)
        for embedding in data["emb"]
        if embedding is not None
    ]
    if not embeddings:
        raise RuntimeError(f"No embeddings found under {args.mm_emb_path}")

    output_path = Path(args.output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(torch.from_numpy(np.stack(embeddings, axis=0)), output_path)


if __name__ == "__main__":
    main()
