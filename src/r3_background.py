"""Background half of the products step (T-071): the CPU stages run in a separate process, started with the notebook.

The process reads a config file, lowers its own priority, and works through the test molecules:
  1. test frame and library (the shifted-cosine search store);
  2. seeds, mass and top inferred formulas of every molecule, then the molecules are ordered by their best library cosine,
     lowest first (the molecules with a strong library match come last);
  3. per batch in that order: enumeration of the products, PubChem filter, one result file.
Files in the output folder: plan.json (order and early outcomes), batch_NNN.json (outcome of every molecule of the batch),
stats.json (progress and stage times), done.json (end of the run). Each is written under a temporary name and renamed, so
a reader never sees half a file. The process never touches the GPU, and a failure only ends this process: the notebook
keeps the list of notebook A for every molecule that has no result.

The top level imports only the standard library so that the notebook can load this file without importing the products module.
"""

import contextlib
import importlib
import json
import os
import subprocess
import sys
import time
import traceback
import types
from pathlib import Path

SEED_S, ENUM_S = 60, 90                  # seconds allowed per molecule: seeds and formulas, enumeration
FILTER_S, FILTER_FIXED_S = 20, 240       # PubChem filter stage: per molecule, plus a fixed part for the index scan
BATCH_SIZE = 50                          # molecules per batch, in order of increasing library cosine
PRODUCT_LIMIT = 3000                     # products kept per molecule before the PubChem filter (a safety valve)
MIN_FREE_MB = 8000                       # free memory wanted before the library build, the memory peak of this process
MEMORY_WAIT_S, MEMORY_STEP_S = 3600, 30  # longest wait for it, and the pause between two looks
PROTECTED_CORES = 1                      # cores left to notebook A
NICENESS = 19
OOM_SCORE = 1000                         # killed first if the machine runs out of memory, never notebook A

ENTRY_SCRIPT = (
    "import sys\n"
    "sys.path.insert(0, {stash!r})\n"
    "from src.r3_background import main\n"
    "if __name__ == '__main__':\n"
    "    main(sys.argv[1])\n"
)


# ---------------------------------------------------------------------------------------------------- files

def write_json(path, payload) -> None:
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(payload, default=str))
    os.replace(tmp, path)


def read_json(path):
    try:
        return json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return None


def outcome(status: str, reason: str = "", **extra) -> dict:
    return dict(status=status, reason=reason, **extra)


def order_by_cosine(cosine: dict, position: dict) -> list:
    """Molecule ids by increasing best library cosine; ties keep the input order."""
    return sorted(cosine, key=lambda mid: (cosine[mid], position[mid]))


# ------------------------------------------------------------------------------------------------ machine

def memory_report() -> dict:
    report = {}
    try:
        for line in Path("/proc/self/status").read_text().splitlines():
            if line.startswith("VmRSS:"):
                report["rss_mb"] = int(line.split()[1]) // 1024
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemAvailable:"):
                report["available_mb"] = int(line.split()[1]) // 1024
    except (OSError, ValueError):
        pass
    return report


def available_memory_mb():
    """Memory still free for this process: MemAvailable, or what is left under the container limit when that is smaller. None if unknown."""
    values = []
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemAvailable:"):
                values.append(int(line.split()[1]) // 1024)
    except (OSError, ValueError):
        pass
    for limit_file, usage_file in (("/sys/fs/cgroup/memory.max", "/sys/fs/cgroup/memory.current"),
                                   ("/sys/fs/cgroup/memory/memory.limit_in_bytes", "/sys/fs/cgroup/memory/memory.usage_in_bytes")):
        try:
            limit, usage = int(Path(limit_file).read_text()), int(Path(usage_file).read_text())
        except (OSError, ValueError):
            continue
        if limit < 1 << 50:
            values.append((limit - usage) // 2 ** 20)
    return min(values) if values else None


def current_cores() -> list:
    """The cores this process is allowed to run on now."""
    if hasattr(os, "sched_getaffinity"):
        return sorted(os.sched_getaffinity(0))
    return list(range(os.cpu_count() or 1))


def usable_cores(keep: int = PROTECTED_CORES) -> list:
    """The cores this process may use: all the allowed ones but the first `keep` (kept for notebook A) when there are several."""
    cores = current_cores()
    return cores[keep:] if len(cores) > keep else cores


def lower_priority() -> dict:
    """Lowest scheduling priority, the cores of notebook A left alone, first in line for the out-of-memory killer. Best effort."""
    notes = {}
    try:
        notes["niceness"] = os.nice(NICENESS) if hasattr(os, "nice") else None
    except OSError as exc:
        notes["niceness_error"] = repr(exc)
    cores = usable_cores()
    if hasattr(os, "sched_setaffinity"):
        try:
            os.sched_setaffinity(0, cores)
        except OSError as exc:
            notes["affinity_error"] = repr(exc)
    notes["cores"] = cores
    try:
        Path("/proc/self/oom_score_adj").write_text(str(OOM_SCORE))
        notes["oom_score_adj"] = OOM_SCORE
    except OSError:
        pass
    return notes


# --------------------------------------------------------------------------------------------- background run

class Background:
    def __init__(self, config: dict):
        self.cfg = config
        self.out = Path(config["out_dir"])
        self.cores = current_cores()           # lower_priority has already left a core to notebook A
        self.workers = max(1, min(int(config["workers"]), len(self.cores)))
        self.position = {mid: i for i, mid in enumerate(config["ids"])}
        self.stats = dict(started_s=round(self.elapsed(), 1), seconds={}, batches=[], memory={}, crash=None, workers=self.workers,
                          ids=len(config["ids"]), ready_molecules=0, with_products=0)

    def elapsed(self) -> float:
        return time.time() - self.cfg["t_start"]

    def over(self) -> bool:
        return self.elapsed() >= self.cfg["limit_s"]

    def budget(self, seconds: float) -> float:
        """A time budget of this process, stretched by the config's budget_scale: the process runs at the lowest priority, and next to
        busy notebooks a wall-clock budget measures the starvation more than the work."""
        return seconds * float(self.cfg.get("budget_scale", 1))

    def stage_end(self, seconds: float) -> float:
        """Absolute end of a stage: its own budget, never later than the time limit of the whole run."""
        return min(self.cfg["t_start"] + self.cfg["limit_s"], time.time() + seconds)

    def write_stats(self) -> None:
        write_json(self.out / "stats.json", self.stats)

    @contextlib.contextmanager
    def timed(self, name: str):
        began = time.time()
        try:
            yield
        finally:
            seconds = self.stats["seconds"]
            seconds[name] = round(seconds.get(name, 0.0) + time.time() - began, 1)
            self.stats["memory"][name] = memory_report()
            print(f"R3_BG_STEP {name} {seconds[name]} s (kernel elapsed {self.elapsed():.0f} s)", flush=True)
            self.write_stats()

    def wait_for_memory(self) -> None:
        """Hold back the library build (the memory peak of this process) while the machine is short of memory because notebook A is
        using it, at most MEMORY_WAIT_S."""
        needed, began = int(self.cfg.get("min_free_mb", MIN_FREE_MB)), time.time()
        free = available_memory_mb()
        while free is not None and free < needed and time.time() - began < MEMORY_WAIT_S and not self.over():
            time.sleep(MEMORY_STEP_S)
            free = available_memory_mb()
        self.stats.update(memory_wait_s=round(time.time() - began, 1), memory_free_mb=free, memory_needed_mb=needed)
        self.write_stats()

    def fail_rest(self, mids, results: dict, reason: str) -> None:
        """Molecules a stage left without an outcome: failed when the stage ran out of its own budget; not reached (no outcome)
        when the time limit of the whole run is what stopped it."""
        for mid in mids:
            if mid not in results and not self.over():
                results[mid] = outcome("failed", reason)

    # ------------------------------------------------------------------------------------------ stages
    def seed_stage(self, c3, seeds, index):
        """Mass, top formulas and library seeds of every molecule. Returns (ready, early): the data of the molecules that can go on
        and the outcome of those that cannot."""
        ready, early = {}, {}
        for mid in self.cfg["ids"]:
            if self.over():
                break
            began = time.time()
            try:
                mass = seeds.mass(mid)
                formulas = c3.top_formulas(mass, c3.window_formulas(index, mass, began + self.budget(SEED_S)))
                found = seeds.seeds(mid)
                if time.time() - began > self.budget(SEED_S):
                    raise TimeoutError("over the molecule budget")
                ready[mid] = dict(seeds=found, mass=mass, formulas=formulas, cosine=float(found[0][1]) if found else 0.0)
            except c3.NoSpectra as exc:
                early[mid] = outcome("skipped", f"no usable spectrum: {exc}")
            except Exception as exc:
                early[mid] = outcome("failed", f"seeds: {exc!r}")
        return ready, early

    def enumeration_stage(self, c3, jobs: list, results: dict) -> dict:
        found = {}
        if not jobs:
            return found
        import multiprocessing as mp

        end = self.stage_end(self.budget(ENUM_S * len(jobs) / self.workers + 120))
        try:
            with mp.get_context("spawn").Pool(self.workers) as pool:
                done, _ = c3.pool_collect(pool, c3.enumerate_job, jobs, end)
        except Exception as exc:
            print("R3_BG enumeration pool failed", repr(exc), flush=True)
            done = []
        for mid, products in done:
            if products is None:
                results[mid] = outcome("failed", "enumeration")
            else:
                found[mid] = products
        self.fail_rest([job[0] for job in jobs if job[0] not in found], results, "enumeration stage budget")
        return found

    def filter_stage(self, c3, found: dict, results: dict) -> dict:
        """Products absent from PubChem, capped. Molecules left with none are done (outcome unchanged)."""
        capped = {}
        pending = {mid: c3.cap_products(products, PRODUCT_LIMIT) for mid, products in found.items() if products}
        for mid, products in found.items():
            if not products:
                results[mid] = outcome("unchanged", "no products")
        if not pending:
            return capped
        end = self.stage_end(self.budget(FILTER_FIXED_S + FILTER_S * len(pending)))
        try:
            kept = c3.filter_products(self.cfg["index_dir"], pending, workers=self.workers, deadline=end)
        except Exception as exc:
            self.fail_rest(list(pending), results, f"filter: {exc!r}")
            return capped
        for mid in pending:
            if kept.get(mid):
                capped[mid] = c3.cap_products(kept[mid])
            else:
                results[mid] = outcome("unchanged", "no product left after the PubChem filter")
        return capped

    def batch_stage(self, c3, batch: list, ready: dict) -> dict:
        results = {}
        jobs = [(mid, ready[mid]["seeds"], ready[mid]["mass"], ready[mid]["formulas"], self.budget(ENUM_S)) for mid in batch]
        with self.timed("enumeration"):
            found = self.enumeration_stage(c3, jobs, results)
        with self.timed("filter"):
            capped = self.filter_stage(c3, found, results)
        for mid, products in capped.items():
            results[mid] = outcome("products", "", products=products)
        return results

    def run_batches(self, c3, order: list, ready: dict) -> None:
        size = int(self.cfg.get("batch_size", BATCH_SIZE))
        for number, start in enumerate(range(0, len(order), size)):
            if self.over():
                break
            batch = order[start:start + size]
            began = self.elapsed()
            results = self.batch_stage(c3, batch, ready)
            with_products = sum(v["status"] == "products" for v in results.values())
            write_json(self.out / f"batch_{number:03d}.json", dict(index=number, molecules=results, started_s=round(began), ended_s=round(self.elapsed())))
            self.stats["batches"].append(dict(index=number, size=len(batch), outcomes=len(results), with_products=with_products,
                                               started_s=round(began), ended_s=round(self.elapsed())))
            self.stats["ready_molecules"] += len(results)
            self.stats["with_products"] += with_products
            self.write_stats()

    def execute(self) -> None:
        import pandas as pd
        import polars as pl

        c3 = importlib.import_module("src.class3_products")
        comp = Path(self.cfg["comp_dir"])
        with self.timed("setup"):
            test, audit = c3.sanitize_test_frame(pd.read_parquet(comp / "test.parquet"), set(self.cfg["ids"]))
            self.stats["test_audit"] = audit
            structures = pl.read_parquet(self.cfg["structures_path"])
            index = c3.Index(self.cfg["index_dir"])
        self.wait_for_memory()
        with self.timed("library"):
            seeds = c3.AnalogSeeds(comp / "train.parquet", test, structures, self.cfg["store_dir"])
        with self.timed("seeds"):
            ready, early = self.seed_stage(c3, seeds, index)
        order = order_by_cosine({mid: v["cosine"] for mid, v in ready.items()}, self.position)
        write_json(self.out / "plan.json", dict(order=order, cosine={mid: ready[mid]["cosine"] for mid in order}, outcomes=early,
                                                 ids=self.cfg["ids"], ready_s=round(self.elapsed())))
        self.stats.update(planned=len(order), early_outcomes=len(early))
        self.write_stats()
        self.run_batches(c3, order, ready)

    def finish(self, crash=None) -> None:
        self.stats.update(ended_s=round(self.elapsed()), crash=crash, time_stopped=self.over())
        self.write_stats()
        write_json(self.out / "done.json", dict(ended_s=self.stats["ended_s"], crash=crash, ready_molecules=self.stats["ready_molecules"]))


def stub_pebble() -> None:
    """src/candidates.py imports pebble for nothing the products step uses."""
    stub = types.ModuleType("pebble")
    stub.ProcessPool = None
    sys.modules.setdefault("pebble", stub)


def main(config_path: str) -> None:
    config = json.loads(Path(config_path).read_text())
    notes = lower_priority()
    stub_pebble()
    run = Background(config)
    run.stats["machine"] = notes
    run.write_stats()
    print("R3_BG_START", json.dumps(notes), flush=True)
    try:
        run.execute()
    except BaseException as exc:
        traceback.print_exc()
        run.finish(f"{exc!r}")
        raise SystemExit(1)
    run.finish()
    print("R3_BG_DONE", flush=True)


# ------------------------------------------------------------------------------------- notebook side

def background_env(threads: int, numba_cache: str) -> dict:
    """Environment of the background process: no GPU, as many threads as it has cores."""
    count = str(max(1, threads))
    return dict(CUDA_VISIBLE_DEVICES="", NUMBA_NUM_THREADS=count, OMP_NUM_THREADS=count, OPENBLAS_NUM_THREADS=count,
                MKL_NUM_THREADS=count, NUMBA_CACHE_DIR=numba_cache, PYTHONHASHSEED="0", PYTHONUNBUFFERED="1")


def launch(config: dict, stash, log_path) -> subprocess.Popen:
    """Write the config and the entry script, then start the background process in its own session."""
    out = Path(config["out_dir"])
    out.mkdir(parents=True, exist_ok=True)
    write_json(out / "config.json", config)
    script = out / "run_background.py"
    script.write_text(ENTRY_SCRIPT.format(stash=str(stash)))
    (out / "numba_cache").mkdir(exist_ok=True)
    env = {**os.environ, **background_env(len(usable_cores()), str(out / "numba_cache"))}
    log = open(log_path, "ab")
    return subprocess.Popen([sys.executable, "-u", str(script), str(out / "config.json")], stdout=log, stderr=subprocess.STDOUT, env=env,
                            start_new_session=True)


class Results:
    """What the notebook sees of the background run: the plan, the outcome of each molecule, the end marker."""

    def __init__(self, out_dir):
        self.out = Path(out_dir)
        self.outcomes = {}
        self._seen = set()

    def plan(self):
        return read_json(self.out / "plan.json")

    def refresh(self) -> dict:
        for path in sorted(self.out.glob("batch_*.json")):
            if path.name in self._seen:
                continue
            data = read_json(path)
            if data:
                self.outcomes.update(data["molecules"])
                self._seen.add(path.name)
        return self.outcomes

    def done(self):
        return read_json(self.out / "done.json")

    def stats(self):
        return read_json(self.out / "stats.json")
