"""Matching keys (tautomer-canonical InChIKey14) computed on demand, with a persistent cache.

The key costs about 35 ms per molecule and a few molecules take far longer, so every
molecule runs under a timeout and only the keys we actually need are computed.
"""

import os
import time
from concurrent.futures import TimeoutError as FutureTimeout
from pathlib import Path

import polars as pl
from pebble import ProcessPool

from src.metric import structure_key

CACHE_PATH = Path("data/processed/match_key_cache.parquet")
TIMEOUT_SECONDS = 20
PROGRESS_EVERY = 5000
SAVE_EVERY_SECONDS = 30
SCHEMA = {"inchikey14": pl.String, "match_key": pl.String, "status": pl.String}


def default_workers() -> int:
    return max(1, (os.cpu_count() or 3) - 2)


def _entry(inchikey14: str, key: str | None, status: str) -> tuple[str, str]:
    """Cache value: on timeout or failure the plain inchikey14 stands in for the key."""
    return (key, status) if status == "ok" else (inchikey14, status)


def _compute_serial(key_fn, inchikey14s: list[str], smiles: list[str]) -> dict[str, tuple[str, str]]:
    out = {}
    for ik, smi in zip(inchikey14s, smiles):
        try:
            key = key_fn(smi)
        except Exception:
            key = None
        out[ik] = _entry(ik, key, "ok" if key else "failed")
    return out


class KeyCache:
    """inchikey14 -> matching key, persisted in a parquet file and filled only when asked.

    The worker pool stays alive between calls (starting it costs seconds on Windows).
    workers=0 runs in the calling process without timeout (used by tests).
    """

    def __init__(self, path: Path = CACHE_PATH, workers: int | None = None, timeout: float = TIMEOUT_SECONDS, key_fn=structure_key):
        self.key_fn = key_fn
        self.path = Path(path)
        self.workers = default_workers() if workers is None else workers
        self.timeout = timeout
        self.entries: dict[str, tuple[str, str]] = {}
        if self.path.exists():
            table = pl.read_parquet(self.path)
            self.entries = dict(zip(table["inchikey14"], zip(table["match_key"], table["status"])))
        self.computed = {"ok": 0, "timeout": 0, "failed": 0}
        self.compute_seconds = 0.0
        self._pool = None
        self._dirty = False
        self._last_save = time.time()

    def __len__(self) -> int:
        return len(self.entries)

    def __enter__(self) -> "KeyCache":
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def get_many(self, inchikey14s, smiles) -> list[str]:
        """Matching keys in the order of the inputs; missing ones are computed and saved."""
        missing = {}
        for ik, smi in zip(inchikey14s, smiles):
            if ik not in self.entries and ik not in missing:
                missing[ik] = smi
        if missing:
            self._fill(list(missing), list(missing.values()))
        return [self.entries[ik][0] for ik in inchikey14s]

    def mapping(self) -> dict[str, str]:
        """inchikey14 -> matching key for everything in the cache."""
        return {ik: key for ik, (key, _) in self.entries.items()}

    def summary(self) -> str:
        done = sum(self.computed.values())
        return (
            f"{done} keys computed in {self.compute_seconds:.0f} s "
            f"({self.computed['timeout']} timeouts, {self.computed['failed']} failed), {len(self)} in the cache"
        )

    def flush(self) -> None:
        """Write the cache to disk if anything changed."""
        if not self._dirty:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        rows = [(ik, key, status) for ik, (key, status) in self.entries.items()]
        pl.DataFrame(rows, schema=SCHEMA, orient="row").write_parquet(self.path)
        self._dirty = False
        self._last_save = time.time()

    def start(self) -> None:
        """Start the workers now, while the process is still small and has no other threads."""
        if self.workers and self._pool is None:
            self._pool = ProcessPool(max_workers=self.workers)

    def close(self) -> None:
        self.flush()
        if self._pool is not None:
            self._pool.stop()
            self._pool.join()
            self._pool = None

    def _fill(self, inchikey14s: list[str], smiles: list[str]) -> None:
        start = time.time()
        for ik, entry in self._compute(inchikey14s, smiles):
            self.entries[ik] = entry
            self._dirty = True
            self.computed[entry[1]] += 1
            total = sum(self.computed.values())
            if total % PROGRESS_EVERY == 0:
                elapsed = self.compute_seconds + time.time() - start
                print(f"  keys: {total} done, {elapsed:.0f} s", flush=True)
        self.compute_seconds += time.time() - start
        if time.time() - self._last_save > SAVE_EVERY_SECONDS:
            self.flush()

    def _compute(self, inchikey14s: list[str], smiles: list[str]):
        if self.workers == 0:
            yield from _compute_serial(self.key_fn, inchikey14s, smiles).items()
            return
        self.start()
        results = self._pool.map(self.key_fn, smiles, timeout=self.timeout).result()
        for ik in inchikey14s:
            yield ik, self._next(results, ik)

    @staticmethod
    def _next(results, ik: str) -> tuple[str, str]:
        try:
            key = next(results)
        except FutureTimeout:
            return _entry(ik, None, "timeout")
        except Exception:
            return _entry(ik, None, "failed")
        return _entry(ik, key, "ok" if key else "failed")
