"""Result store: local folder, optionally mirrored to a private HF *dataset* repo so that
notebooks never need manual output migration and long grids are resumable across Kaggle sessions."""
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
    def __init__(self, local_dir=None, hub_repo=None, token=None):
        default = "/kaggle/working/results" if os.path.isdir("/kaggle/working") else "./results"
        self.root = Path(local_dir or default)
        self.root.mkdir(parents=True, exist_ok=True)
        self.hub_repo, self.token = hub_repo, token
        self._remote = set()
        self.api = None
        if hub_repo:
            from huggingface_hub import HfApi
            self.api = HfApi(token=token)
            self.api.create_repo(hub_repo, repo_type="dataset", private=True, exist_ok=True)
            self.refresh()
        print(f"ResultStore: local={self.root} hub={hub_repo or 'none (results live only in this session!)'}")

    @classmethod
    def from_env(cls, local_dir=None):
        return cls(local_dir, get_secret("HF_RESULTS_REPO"), get_secret("HF_TOKEN"))

    def refresh(self):
        if self.api:
            self._remote = set(self.api.list_repo_files(self.hub_repo, repo_type="dataset"))

    # ---- core
    def _p(self, key):
        return self.root / key

    def exists(self, key) -> bool:
        return self._p(key).exists() or key in self._remote

    def list(self, prefix=""):
        keys = {k for k in self._remote if k.startswith(prefix)}
        keys |= {str(p.relative_to(self.root)) for p in self.root.rglob("*") if p.is_file()
                 and str(p.relative_to(self.root)).startswith(prefix)}
        return sorted(keys)

    def _write(self, key, data: bytes, overwrite=True):
        p = self._p(key)
        if p.exists() and not overwrite:
            raise FileExistsError(key)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(data)
        if self.api:
            self.api.upload_file(path_or_fileobj=io.BytesIO(data), path_in_repo=key, repo_id=self.hub_repo,
                                 repo_type="dataset", commit_message=f"add {key}")
            self._remote.add(key)

    def _read(self, key) -> bytes:
        p = self._p(key)
        if not p.exists():
            if key not in self._remote:
                raise FileNotFoundError(key)
            from huggingface_hub import hf_hub_download
            hf_hub_download(self.hub_repo, key, repo_type="dataset", token=self.token, local_dir=str(self.root))
        return p.read_bytes()

    # ---- typed helpers
    def save_json(self, key, obj, overwrite=False):
        raw = json.dumps(obj).encode()
        if key.endswith(".gz"):
            raw = gzip.compress(raw)
        self._write(key, raw, overwrite=overwrite)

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
