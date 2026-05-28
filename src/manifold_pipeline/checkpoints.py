from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd


class CheckpointManager:
    def __init__(self, checkpoint_dir: str):
        self.base = Path(checkpoint_dir)
        self.base.mkdir(parents=True, exist_ok=True)
        self.hidden_dir = self.base / "hidden_batches"
        self.hidden_dir.mkdir(parents=True, exist_ok=True)
        self.meta_path = self.base / "probe_records.jsonl"
        self.state_path = self.base / "run_state.json"

    def save_hidden_batch(self, batch_index: int, hidden_batch: np.ndarray) -> Path:
        path = self.hidden_dir / f"hidden_{batch_index:06d}.npy"
        np.save(path, hidden_batch.astype(np.float16))
        return path

    def list_hidden_batches(self) -> list[Path]:
        return sorted(self.hidden_dir.glob("hidden_*.npy"))

    def append_probe_records(self, records: Iterable[dict]) -> None:
        with self.meta_path.open("a", encoding="utf-8") as handle:
            for record in records:
                handle.write(json.dumps(record, ensure_ascii=True) + "\n")

    def load_probe_records(self) -> pd.DataFrame:
        if not self.meta_path.exists():
            return pd.DataFrame()
        df = pd.read_json(self.meta_path, lines=True)
        if "sample_id" in df.columns:
            df = df.drop_duplicates(subset=["sample_id"], keep="last").reset_index(drop=True)
        return df

    def save_state(self, state: dict) -> None:
        with self.state_path.open("w", encoding="utf-8") as handle:
            json.dump(state, handle, indent=2, ensure_ascii=True)

    def load_state(self) -> dict:
        if not self.state_path.exists():
            return {}
        with self.state_path.open("r", encoding="utf-8") as handle:
            return json.load(handle)

    def load_all_hidden(self) -> np.ndarray:
        batch_paths = self.list_hidden_batches()
        if not batch_paths:
            return np.empty((0, 0, 0), dtype=np.float16)
        hidden_arrays = [np.load(path, mmap_mode="r") for path in batch_paths]
        return np.concatenate(hidden_arrays, axis=0)

    def reset(self) -> None:
        for path in self.hidden_dir.glob("hidden_*.npy"):
            path.unlink(missing_ok=True)
        self.meta_path.unlink(missing_ok=True)
        self.state_path.unlink(missing_ok=True)
