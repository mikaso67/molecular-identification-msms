"""Our own PubChem mass index and popularity prior, built from the official NLM FTP files.

Stages: download (resumable, md5 checked), filter on formula and mass, group by InChIKey first block,
write row-aligned arrays sorted by mass that can be memory-mapped.
"""

import hashlib
import json
import re
import shutil
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.csv as pacsv
import requests

FTP_URL = "https://ftp.ncbi.nlm.nih.gov/pubchem/Compound/Extras"
SOURCE_FILES = ("CID-Mass", "CID-SMILES", "CID-InChI-Key", "CID-PMID", "CID-SID")
MIN_FREE_GB = 60
MASS_RANGE = (100.0, 1500.0)
FORMULA_PATTERN = re.compile(r"(?:(?:Cl|Br|C|H|N|O|P|S|F|I)\d*)+")
CHUNK_BYTES = 1 << 20
SEGMENTS = 8
WORKERS = 32
BUCKETS = 64
GATHER_ROWS = 1 << 22
SMILES_ROWS = 1 << 18
RECORD = np.dtype([("cid", "<u4"), ("ik", "S14")])
BLOCK_COLUMNS = {
    "cid": np.uint32,
    "mass": np.float64,
    "ik14": np.dtype("S14"),
    "lsid": np.float16,
    "lpmid": np.float16,
    "lcid": np.float16,
}
INDEX_FILES = ("mass", "off", "smiles", "ik14", "cid", "lsid", "lpmid", "lcid")
PPM = 1e-6


@dataclass(frozen=True)
class Index:
    mass: np.ndarray
    off: np.ndarray
    smiles: np.ndarray
    ik14: np.ndarray
    cid: np.ndarray
    lsid: np.ndarray
    lpmid: np.ndarray
    lcid: np.ndarray

    def __len__(self):
        return len(self.mass)

    def smiles_at(self, row):
        return bytes(self.smiles[self.off[row] : self.off[row + 1]]).decode()


def free_gb(path):
    return shutil.disk_usage(path).free / 2**30


def check_disk(path, minimum=MIN_FREE_GB):
    free = free_gb(path)
    if free < minimum:
        raise RuntimeError(f"only {free:.1f} GB free, need {minimum} GB")
    return free


def remote_md5(name):
    text = requests.get(f"{FTP_URL}/{name}.gz.md5", timeout=60).text
    return text.split()[0]


def file_md5(path):
    digest = hashlib.md5()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(CHUNK_BYTES), b""):
            digest.update(block)
    return digest.hexdigest()


def remote_size(url):
    return int(requests.head(url, timeout=60, allow_redirects=True).headers["Content-Length"])


def segment_bounds(size, segments):
    """Inclusive byte ranges that split `size` bytes into `segments` nearly equal parts."""
    edges = [size * i // segments for i in range(segments + 1)]
    return [(edges[i], edges[i + 1] - 1) for i in range(segments)]


def download_all(names, folder, segments=SEGMENTS, workers=WORKERS, log=print):
    """Download FTP files `name`.gz with parallel resumable segments, md5 checked. Returns report rows."""
    folder = Path(folder)
    expected = {name: remote_md5(name) for name in names}
    jobs, starts = [], {}
    for name in names:
        final = folder / f"{name}.gz"
        if final.exists():
            continue
        url = f"{FTP_URL}/{name}.gz"
        starts[name] = time.time()
        for index, (lo, hi) in enumerate(segment_bounds(remote_size(url), segments)):
            jobs.append((url, folder / f"{name}.gz.part{index}", lo, hi))
    with ThreadPoolExecutor(workers) as pool:
        for _ in pool.map(lambda job: _fetch_segment(*job), jobs):
            pass
    report = []
    for name in names:
        final = folder / f"{name}.gz"
        if not final.exists():
            _join_segments(folder, name, segments)
        if file_md5(final) != expected[name]:
            final.unlink()
            raise RuntimeError(f"md5 mismatch for {name}")
        seconds = time.time() - starts[name] if name in starts else 0.0
        report.append({"file": name, "gb": final.stat().st_size / 2**30, "seconds": seconds, "md5": expected[name]})
        log(report[-1])
    return report


def _join_segments(folder, name, segments):
    final = folder / f"{name}.gz"
    parts = [folder / f"{name}.gz.part{i}" for i in range(segments)]
    with open(folder / f"{name}.gz.tmp", "wb") as out:
        for part in parts:
            with open(part, "rb") as handle:
                shutil.copyfileobj(handle, out, CHUNK_BYTES)
    (folder / f"{name}.gz.tmp").rename(final)
    for part in parts:
        part.unlink()


def _fetch_segment(url, part, lo, hi):
    for attempt in range(50):
        try:
            if _fetch_range(url, part, lo, hi):
                return
        except (requests.RequestException, OSError):
            time.sleep(min(60, 2**attempt))
    raise RuntimeError(f"giving up on {url} {lo}-{hi}")


def _fetch_range(url, part, lo, hi):
    """Resume one segment from the bytes already on disk. True when the segment is complete."""
    done = part.stat().st_size if part.exists() else 0
    if lo + done > hi:
        return True
    headers = {"Range": f"bytes={lo + done}-{hi}"}
    with requests.get(url, headers=headers, stream=True, timeout=60) as response:
        response.raise_for_status()
        if response.status_code != 206:
            raise OSError("server ignored the Range header")
        with open(part, "ab") as handle:
            for block in response.iter_content(CHUNK_BYTES):
                handle.write(block)
    return part.stat().st_size == hi - lo + 1


def allowed_formulas(formulas):
    """Boolean mask over unique formulas: only C H N O P S F Cl Br I and no charge sign."""
    return np.array([FORMULA_PATTERN.fullmatch(f) is not None for f in formulas], dtype=bool)


def read_tsv_blocks(path, names, types, columns):
    """Stream a tab separated gz file as pyarrow record batches with the given column types."""
    reader = pacsv.open_csv(
        path,
        read_options=pacsv.ReadOptions(column_names=names, block_size=1 << 26),
        parse_options=pacsv.ParseOptions(delimiter="\t", quote_char=False),
        convert_options=pacsv.ConvertOptions(column_types=types, include_columns=columns),
    )
    yield from reader


def flagged(mask, cid):
    """mask[cid] for CIDs that can exceed the mask length (False beyond it)."""
    inside = cid < len(mask)
    out = np.zeros(len(cid), dtype=bool)
    out[inside] = mask[cid[inside]]
    return out


def stream_mass(path, work):
    """Keep neutral rows inside the mass range with allowed elements. Writes cid.bin and mass.bin."""
    types = {"cid": pa.int64(), "formula": pa.string(), "exact": pa.string(), "mono": pa.float64()}
    last, kept = -1, 0
    with open(work / "cid.bin", "wb") as cid_out, open(work / "mass.bin", "wb") as mass_out:
        for batch in read_tsv_blocks(path, list(types), types, ["cid", "formula", "mono"]):
            cid = batch.column("cid").to_numpy()
            mono = batch.column("mono").to_numpy(zero_copy_only=False)
            if cid[0] <= last or np.any(np.diff(cid) <= 0):
                raise ValueError("CID-Mass is not sorted by CID")
            last = int(cid[-1])
            keep = (mono >= MASS_RANGE[0]) & (mono <= MASS_RANGE[1]) & formula_mask(batch.column("formula"))
            cid[keep].astype(np.uint32).tofile(cid_out)
            mono[keep].tofile(mass_out)
            kept += int(keep.sum())
    return kept, last


def formula_mask(formula_column):
    codes, uniques = pd.factorize(formula_column.to_numpy(zero_copy_only=False))
    return allowed_formulas(uniques)[codes]


def key_to_s14(key_column):
    """First block of the InChIKey as a fixed width S14 numpy array."""
    first = pc.utf8_slice_codeunits(key_column, 0, 14)
    fixed = pc.cast(pc.cast(first, pa.binary()), pa.binary(14))
    data = np.frombuffer(fixed.buffers()[1], dtype="S14", count=len(fixed) + fixed.offset)
    return data[fixed.offset :]


def bucket_of(ik):
    """Bucket number from the first two letters of the key, spreading the keys over BUCKETS files."""
    letters = np.ascontiguousarray(ik).view(np.uint8).reshape(len(ik), 14).astype(np.int64)
    return ((letters[:, 0] - 65) * 26 + (letters[:, 1] - 65)) % BUCKETS


def stream_ik14(path, work, kept_mask):
    """Write (cid, ik14) records of the kept CIDs into BUCKETS files by key prefix."""
    types = {"cid": pa.int64(), "inchi": pa.string(), "key": pa.string()}
    handles = [open(work / f"bucket_{b:02d}.bin", "wb") for b in range(BUCKETS)]
    try:
        for batch in read_tsv_blocks(path, list(types), types, ["cid", "key"]):
            cid = batch.column("cid").to_numpy()
            key = batch.column("key")
            valid = pc.equal(pc.utf8_length(key), 27).fill_null(False).to_numpy(zero_copy_only=False)
            keep = flagged(kept_mask, cid) & valid
            if keep.any():
                _write_buckets(handles, cid[keep], key_to_s14(key.filter(pa.array(keep))))
    finally:
        for handle in handles:
            handle.close()


def _write_buckets(handles, cid, ik):
    records = np.empty(len(cid), dtype=RECORD)
    records["cid"], records["ik"] = cid, ik
    bucket = bucket_of(ik)
    records = records[np.argsort(bucket, kind="stable")]
    sizes = np.bincount(bucket, minlength=BUCKETS)
    ends = np.cumsum(sizes)
    for number in np.flatnonzero(sizes):
        records[ends[number] - sizes[number] : ends[number]].tofile(handles[number])


def count_rows_per_cid(path, out_path, max_cid):
    """Rows per CID of CID-SID or CID-PMID as a uint32 memmap file indexed by CID."""
    counts = np.lib.format.open_memmap(out_path, mode="w+", dtype=np.uint32, shape=(max_cid + 1,))
    types = {"cid": pa.int64(), "other": pa.string(), "flag": pa.string()}
    for batch in read_tsv_blocks(path, list(types), types, ["cid"]):
        cid = batch.column("cid").to_numpy()
        values, repeats = np.unique(cid[cid <= max_cid], return_counts=True)
        counts[values] += repeats.astype(np.uint32)
    counts.flush()
    return counts


def key_words(ik):
    """Two big-endian uint64 words per S14 key, so keys can be sorted as numbers."""
    raw = np.zeros((len(ik), 16), dtype=np.uint8)
    raw[:, :14] = np.ascontiguousarray(ik).view(np.uint8).reshape(len(ik), 14)
    words = raw.view(">u8").reshape(len(ik), 2).astype(np.uint64)
    return words[:, 0], words[:, 1]


def group_block_rows(cid, ik, n_sid, n_pmid):
    """Collapse CID rows of one bucket into one row per InChIKey first block.

    The representative is the CID with the most SIDs (lowest CID on a tie).
    Returns the representative positions and the summed n_sid, n_pmid and the CID count per block.
    """
    high, low = key_words(ik)
    order = np.lexsort((cid, -n_sid.astype(np.int64), low, high))
    first = np.ones(len(order), dtype=bool)
    first[1:] = (high[order][1:] != high[order][:-1]) | (low[order][1:] != low[order][:-1])
    block = np.cumsum(first) - 1
    size = int(block[-1]) + 1 if len(block) else 0
    sums = [np.bincount(block, weights=values[order], minlength=size) for values in (n_sid, n_pmid)]
    return order[first], sums[0], sums[1], np.bincount(block, minlength=size)


def block_columns(bucket_path, sid, pmid, cid_all, mass_all):
    """Block rows of one bucket file as a dict of arrays, popularity already as log1p float16."""
    records = np.fromfile(bucket_path, dtype=RECORD)
    cid, ik = records["cid"], records["ik"]
    reps, n_sid, n_pmid, n_cid = group_block_rows(cid, ik, np.asarray(sid[cid]), np.asarray(pmid[cid]))
    rep_cid = cid[reps]
    return {
        "cid": rep_cid,
        "mass": np.asarray(mass_all[np.searchsorted(cid_all, rep_cid)]),
        "ik14": ik[reps],
        "lsid": np.log1p(n_sid).astype(np.float16),
        "lpmid": np.log1p(n_pmid).astype(np.float16),
        "lcid": np.log1p(n_cid).astype(np.float16),
    }


def stream_blocks(work, sid, pmid):
    """Group every bucket and append the block columns to blocks_<column>.bin. Returns the block count."""
    cid_all = np.fromfile(work / "cid.bin", dtype=np.uint32)
    mass_all = np.memmap(work / "mass.bin", dtype=np.float64, mode="r")
    handles = {name: open(work / f"blocks_{name}.bin", "wb") for name in BLOCK_COLUMNS}
    total = 0
    try:
        for number in range(BUCKETS):
            path = work / f"bucket_{number:02d}.bin"
            if path.stat().st_size == 0:
                continue
            columns = block_columns(path, sid, pmid, cid_all, mass_all)
            for name, values in columns.items():
                values.astype(BLOCK_COLUMNS[name]).tofile(handles[name])
            total += len(columns["cid"])
    finally:
        for handle in handles.values():
            handle.close()
    return total


def stream_smiles(path, work):
    """Keep the SMILES of block representatives without a '.'; write smiles_cid, smiles_len, smiles bytes."""
    block_cid = np.fromfile(work / "blocks_cid.bin", dtype=np.uint32)
    wanted = np.zeros(int(block_cid.max()) + 1, dtype=bool)
    wanted[block_cid] = True
    types = {"cid": pa.int64(), "smiles": pa.string()}
    names = ("smiles_cid.bin", "smiles_len.bin", "smiles.bin")
    with open(work / names[0], "wb") as cid_out, open(work / names[1], "wb") as len_out, open(
        work / names[2], "wb"
    ) as data_out:
        for batch in read_tsv_blocks(path, list(types), types, ["cid", "smiles"]):
            cid = batch.column("cid").to_numpy()
            keep = flagged(wanted, cid)
            text = batch.column("smiles").filter(pa.array(keep))
            single = pc.invert(pc.match_substring(text, ".")).to_numpy(zero_copy_only=False)
            text = pc.cast(text.filter(pa.array(single)), pa.large_string())
            cid[keep][single].astype(np.uint32).tofile(cid_out)
            lengths, data = string_bytes(text)
            lengths.astype(np.uint32).tofile(len_out)
            data.tofile(data_out)


def string_bytes(text):
    """Lengths and concatenated utf-8 bytes of a pyarrow large_string array."""
    if len(text) == 0:
        return np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.uint8)
    offsets = np.frombuffer(text.buffers()[1], dtype=np.int64)[text.offset : text.offset + len(text) + 1]
    data = np.frombuffer(text.buffers()[2], dtype=np.uint8)
    return np.diff(offsets), data[offsets[0] : offsets[-1]]


def finalize(work, out):
    """Sort the block rows that have a SMILES by mass and write the final .npy files. Returns the row count."""
    out.mkdir(parents=True, exist_ok=True)
    cid = np.fromfile(work / "blocks_cid.bin", dtype=np.uint32)
    smiles_cid = np.fromfile(work / "smiles_cid.bin", dtype=np.uint32)
    source = np.searchsorted(smiles_cid, cid)
    present = smiles_cid[np.minimum(source, len(smiles_cid) - 1)] == cid
    rows = np.flatnonzero(present)
    mass = np.fromfile(work / "blocks_mass.bin", dtype=np.float64)
    perm = rows[np.argsort(mass[rows], kind="stable")]
    del mass, rows, present, cid
    for name, dtype in BLOCK_COLUMNS.items():
        _gather_column(work / f"blocks_{name}.bin", out / f"{name}.npy", dtype, perm)
    _gather_smiles(work, out, source[perm])
    return len(perm)


def _gather_column(src_path, dst_path, dtype, perm):
    source = np.memmap(src_path, dtype=dtype, mode="r")
    target = np.lib.format.open_memmap(dst_path, mode="w+", dtype=dtype, shape=(len(perm),))
    for start in range(0, len(perm), GATHER_ROWS):
        target[start : start + GATHER_ROWS] = source[perm[start : start + GATHER_ROWS]]
    target.flush()


def _gather_smiles(work, out, source_rows):
    lengths = np.fromfile(work / "smiles_len.bin", dtype=np.uint32)
    starts = np.zeros(len(lengths) + 1, dtype=np.int64)
    np.cumsum(lengths, out=starts[1:])
    raw = np.memmap(work / "smiles.bin", dtype=np.uint8, mode="r")
    offsets = np.lib.format.open_memmap(out / "off.npy", mode="w+", dtype=np.int64, shape=(len(source_rows) + 1,))
    offsets[0] = 0
    for start in range(0, len(source_rows), SMILES_ROWS):
        part = lengths[source_rows[start : start + SMILES_ROWS]].astype(np.int64)
        offsets[start + 1 : start + 1 + len(part)] = offsets[start] + np.cumsum(part)
    data = np.lib.format.open_memmap(out / "smiles.npy", mode="w+", dtype=np.uint8, shape=(int(offsets[-1]),))
    for start in range(0, len(source_rows), SMILES_ROWS):
        rows = source_rows[start : start + SMILES_ROWS]
        part = lengths[rows].astype(np.int64)
        within = np.arange(int(part.sum())) - np.repeat(np.cumsum(part) - part, part)
        low = int(offsets[start])
        data[low : low + len(within)] = raw[np.repeat(starts[rows], part) + within]
    offsets.flush()
    data.flush()


def load_index(folder):
    folder = Path(folder)
    return Index(**{name: np.load(folder / f"{name}.npy", mmap_mode="r") for name in INDEX_FILES})


def window(index, mass, ppm=10.0):
    """Row range [lo, hi) of the index within +-ppm of a neutral mass, and the SMILES of those rows."""
    tolerance = mass * ppm * PPM
    lo = int(np.searchsorted(index.mass, mass - tolerance, side="left"))
    hi = int(np.searchsorted(index.mass, mass + tolerance, side="right"))
    return lo, hi, [index.smiles_at(row) for row in range(lo, hi)]


def build_index(source_folder, out_folder, work_folder, log=print):
    """Full build from the downloaded gz files. Returns the counts for the README and the report."""
    source, work, out = Path(source_folder), Path(work_folder), Path(out_folder)
    work.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    n_mass, max_cid = stream_mass(source / "CID-Mass.gz", work)
    log(f"mass filter: {n_mass} CIDs kept ({time.time() - t0:.0f} s)")
    kept = np.zeros(max_cid + 1, dtype=bool)
    kept[np.fromfile(work / "cid.bin", dtype=np.uint32)] = True
    stream_ik14(source / "CID-InChI-Key.gz", work, kept)
    del kept
    log(f"inchikey buckets written ({time.time() - t0:.0f} s)")
    sid = count_rows_per_cid(source / "CID-SID.gz", work / "sid.npy", max_cid)
    pmid = count_rows_per_cid(source / "CID-PMID.gz", work / "pmid.npy", max_cid)
    log(f"sid and pmid counts ({time.time() - t0:.0f} s)")
    n_blocks = stream_blocks(work, sid, pmid)
    log(f"blocks: {n_blocks} ({time.time() - t0:.0f} s)")
    stream_smiles(source / "CID-SMILES.gz", work)
    rows = finalize(work, out)
    log(f"written {rows} rows ({time.time() - t0:.0f} s)")
    mass = np.load(out / "mass.npy", mmap_mode="r")
    return {
        "rows": int(rows),
        "cids_after_filter": int(n_mass),
        "blocks": int(n_blocks),
        "blocks_without_single_smiles": int(n_blocks - rows),
        "mass_min": float(mass[0]),
        "mass_max": float(mass[-1]),
        "build_seconds": time.time() - t0,
    }


def write_meta(folder, meta):
    Path(folder, "build.json").write_text(json.dumps(meta, indent=2))


def found_mask(index, keys, chunk=1 << 23):
    """For each InChIKey first block in `keys` (bytes), whether it appears in the index."""
    wanted = np.unique(np.array(keys, dtype="S14"))
    hit = np.zeros(len(wanted), dtype=bool)
    for start in range(0, len(index), chunk):
        hit |= np.isin(wanted, np.asarray(index.ik14[start : start + chunk]))
    return np.isin(np.array(keys, dtype="S14"), wanted[hit])


def release_dates(names=SOURCE_FILES):
    heads = {name: requests.head(f"{FTP_URL}/{name}.gz", timeout=60) for name in names}
    return {name: head.headers.get("Last-Modified", "unknown") for name, head in heads.items()}


README = """# Own PubChem mass index and popularity prior

Built from the official PubChem FTP files only (NCBI/NLM), with `src/pubchem_index.py`.

## Sources (https://ftp.ncbi.nlm.nih.gov/pubchem/Compound/Extras/)
{sources}

## What the rows are
One row per InChIKey first block (connectivity layer). Representative CID: the CID with the most SIDs
in the block (lowest CID on a tie). Popularity is summed over all kept CIDs of the block and stored as log1p.

## Filters
- Formula with only C, H, N, O, P, S, F, Cl, Br, I and no charge sign (net neutral).
- Monoisotopic mass from {low:.0f} to {high:.0f} Da (CID-Mass, fourth column).
- SMILES (CID-SMILES, isomeric) without a '.' (single component); representatives without one are dropped.

## Counts
- CIDs after formula and mass filter: {cids_after_filter}
- InChIKey blocks: {blocks}
- Rows written (blocks with a single component SMILES): {rows}
- Mass range of the rows: {mass_min:.5f} to {mass_max:.5f} Da

## Files (row aligned, sorted by mass, memory mappable with np.load(..., mmap_mode="r"))
- `mass.npy` float64 neutral monoisotopic mass
- `off.npy` int64 offsets (rows + 1) into `smiles.npy`; `smiles.npy` uint8 concatenated utf-8 SMILES
- `ik14.npy` S14 InChIKey first block, `cid.npy` uint32 representative CID
- `lsid.npy`, `lpmid.npy`, `lcid.npy` float16 log1p of the number of substances (SIDs), PubMed citations (CID-PMID rows) and CIDs of the block

## Attribution
Data from PubChem, National Center for Biotechnology Information (NCBI), National Library of Medicine (NLM),
National Institutes of Health (NIH): https://pubchem.ncbi.nlm.nih.gov. PubChem data are made available by NLM
for public use; see https://www.nlm.nih.gov/web_policies.html and https://pubchem.ncbi.nlm.nih.gov/docs/downloads.
Individual records may carry the rights of their depositors. NLM does not endorse this work.
Reference: Kim S. et al., PubChem 2023 update, Nucleic Acids Research 51(D1), D1373-D1380 (2023).
Built {built}.
"""


def write_readme(folder, meta, dates, built):
    sources = "\n".join(f"- `{name}.gz`, last modified {date}" for name, date in dates.items())
    text = README.format(sources=sources, low=MASS_RANGE[0], high=MASS_RANGE[1], built=built, **meta)
    Path(folder, "README.md").write_text(text)
