"""Local result store: every notebook owns notebooks/<name>/results/ and can read the others' results/ folders."""
from __future__ import annotations

import gzip
import io
import json
import os
from pathlib import Path


def get_secret(name: str):
    if os.environ.get(name):
        return os.environ[name]
    try:
        from kaggle_secrets import UserSecretsClient
        return UserSecretsClient().get_secret(name)
    except Exception:
        return None


class ResultStore:
    def __init__(self, local_dir="./results", read_dirs=()):
        """Writes go to `local_dir` (this notebook's own results/). Reads look in `local_dir` first, then in
        `read_dirs` (the results/ folders of the other notebooks, e.g. the protocol lock written by 00)."""
        self.root = Path(local_dir)
        self.root.mkdir(parents=True, exist_ok=True)
        self.read_dirs = [Path(d) for d in read_dirs if Path(d).resolve() != self.root.resolve()]
        print(f"ResultStore: writes -> {self.root.resolve()}  ({sum(1 for p in self.root.rglob('*') if p.is_file())} files)")
        for d in self.read_dirs:
            print(f"             reads  <- {d}")

    def _p(self, key):
        return self.root / key

    def _find(self, key):
        for d in [self.root, *self.read_dirs]:
            if (d / key).exists():
                return d / key
        return None

    def exists(self, key) -> bool:
        return self._find(key) is not None

    def list(self, prefix=""):
        keys = set()
        for d in [self.root, *self.read_dirs]:
            keys |= {str(p.relative_to(d)) for p in d.rglob("*") if p.is_file() and str(p.relative_to(d)).startswith(prefix)}
        return sorted(keys)

    def _write(self, key, data: bytes, overwrite=True):
        p = self._p(key)
        if p.exists() and not overwrite:
            raise FileExistsError(key)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(data)

    def _read(self, key) -> bytes:
        p = self._find(key)
        if p is None:
            raise FileNotFoundError(f"{key} not found in {self.root} or {[str(d) for d in self.read_dirs]} "
                                    "(did you commit the earlier notebook's results/ folder and re-clone?)")
        return p.read_bytes()

    def save_json(self, key, obj, overwrite=False):
        raw = json.dumps(obj).encode()
        self._write(key, gzip.compress(raw) if key.endswith(".gz") else raw, overwrite=overwrite)

    def load_json(self, key):
        raw = self._read(key)
        return json.loads(gzip.decompress(raw) if key.endswith(".gz") else raw)

    def save_text(self, key, text, overwrite=True):
        self._write(key, text.encode(), overwrite=overwrite)

    def load_text(self, key):
        return self._read(key).decode()

    def save_df(self, key, df, overwrite=True):
        self._write(key, df.to_csv(index=False).encode(), overwrite=overwrite)

    def load_df(self, key):
        import pandas as pd
        return pd.read_csv(io.BytesIO(self._read(key)))
