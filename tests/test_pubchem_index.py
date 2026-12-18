import gzip
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import numpy as np
import pytest

from src import pubchem_index as pi

CAFFEINE_MASS = 194.080376
CAFFEINE_SMILES = "CN1C=NC2=C1C(=O)N(C(=O)N2C)C"
ROOT = Path(__file__).resolve().parents[1]

MASS = """\
1\tC8H10N4O2\t194.08037556\t194.08037556
2\tC8H10N4O2\t194.08037556\t194.08037556
3\tC9H18NO4+\t204.12358306\t204.12358306
4\tCH4\t16.0313\t16.0313
5\tC6H12O6\t180.06338810\t180.06338810
6\tC7H5NaO2\t144.0187\t144.0187
8\tC6H7ClO\t130.0185\t130.0185
"""
SMILES = f"""\
1\t{CAFFEINE_SMILES}
2\tCN1C=NC2=C1C(=O)N(C(=O)N2C)[2H]
3\tCC(=O)OC(CC(=O)O)C[N+](C)(C)C
4\tC
5\tC([C@@H]1[C@H]([C@@H]([C@H](C(O1)O)O)O)O)O
6\t[Na+].C1=CC=C(C=C1)C(=O)[O-]
8\tc1ccccc1O.Cl
"""
INCHIKEY = """\
1\tInChI=1S/x\tRYYVLZVUVIJVGH-UHFFFAOYSA-N
2\tInChI=1S/x\tRYYVLZVUVIJVGH-AAAAAAAAAA-N
3\tInChI=1S/x\tRDHQFKQIGNGIED-UHFFFAOYSA-O
4\tInChI=1S/x\tVNWKTOKETHGBQD-UHFFFAOYSA-N
5\tInChI=1S/x\tWQZGKKKJIJFFOK-GASJEMHNSA-N
6\tInChI=1S/x\tWBYWAXJHAXSJNI-UHFFFAOYSA-M
8\tInChI=1S/x\tXXXXXXXXXXXXXX-UHFFFAOYSA-N
"""
SID = "".join(f"{cid}\t{100 + i}\t1\n" for cid, n in {1: 5, 2: 2, 5: 3, 8: 1}.items() for i in range(n))
PMID = "1\t11\t1\n1\t12\t1\n2\t11\t1\n"


@pytest.fixture(scope="module")
def tiny_index(tmp_path_factory):
    root = tmp_path_factory.mktemp("pubchem")
    source = root / "raw"
    source.mkdir()
    texts = {"CID-Mass": MASS, "CID-SMILES": SMILES, "CID-InChI-Key": INCHIKEY, "CID-SID": SID, "CID-PMID": PMID}
    for name, text in texts.items():
        with gzip.open(source / f"{name}.gz", "wt") as handle:
            handle.write(text)
    meta = pi.build_index(source, root / "own", root / "work", log=lambda message: None)
    return pi.load_index(root / "own"), meta


def test_allowed_formulas_keep_chnopsfclbri_and_drop_charge_and_other_elements():
    mask = pi.allowed_formulas(["C8H10N4O2", "C9H18NO4+", "C7H5NaO2", "C6H5ClBrIFPS", "H2O", "C2H3O2-"])
    assert mask.tolist() == [True, False, False, True, True, False]


def test_group_block_rows_picks_the_cid_with_most_sids_then_lowest_cid():
    ik = np.array([b"AAAAAAAAAAAAAA", b"BBBBBBBBBBBBBB", b"AAAAAAAAAAAAAA", b"BBBBBBBBBBBBBB"], dtype="S14")
    cid = np.array([10, 20, 30, 40], dtype=np.uint32)
    sid = np.array([1, 4, 5, 4], dtype=np.uint32)
    pmid = np.array([1, 0, 2, 0], dtype=np.uint32)
    reps, n_sid, n_pmid, n_cid = pi.group_block_rows(cid, ik, sid, pmid)
    assert cid[reps].tolist() == [30, 20]
    assert n_sid.tolist() == [6, 8]
    assert n_pmid.tolist() == [3, 0]
    assert n_cid.tolist() == [2, 2]


def test_key_to_s14_and_bucket_range():
    import pyarrow as pa

    keys = pa.array(["RYYVLZVUVIJVGH-UHFFFAOYSA-N", "WQZGKKKJIJFFOK-GASJEMHNSA-N"])
    ik = pi.key_to_s14(keys)
    assert ik.tolist() == [b"RYYVLZVUVIJVGH", b"WQZGKKKJIJFFOK"]
    assert ((pi.bucket_of(ik) >= 0) & (pi.bucket_of(ik) < pi.BUCKETS)).all()


def test_segment_bounds_cover_the_file_without_gaps():
    bounds = pi.segment_bounds(1003, 8)
    assert bounds[0][0] == 0 and bounds[-1][1] == 1002
    assert all(bounds[i][1] + 1 == bounds[i + 1][0] for i in range(7))


def test_index_keeps_neutral_single_component_chnops_in_range(tiny_index):
    index, meta = tiny_index
    assert meta["cids_after_filter"] == 4
    assert meta["blocks"] == 3
    assert meta["rows"] == 2
    assert index.cid.tolist() == [5, 1]
    assert np.all(np.diff(index.mass) >= 0)


def test_blocks_merge_cids_and_sum_popularity(tiny_index):
    index, _ = tiny_index
    assert index.ik14[1] == b"RYYVLZVUVIJVGH"
    assert float(index.lsid[1]) == pytest.approx(np.log1p(7), abs=1e-2)
    assert float(index.lpmid[1]) == pytest.approx(np.log1p(3), abs=1e-2)
    assert float(index.lcid[1]) == pytest.approx(np.log1p(2), abs=1e-2)


def test_caffeine_window_returns_only_caffeine(tiny_index):
    index, _ = tiny_index
    lo, hi, smiles = pi.window(index, 194.0804, ppm=10.0)
    assert hi - lo == 1
    assert smiles == [CAFFEINE_SMILES]


def test_caffeine_window_edges_follow_ppm(tiny_index):
    index, _ = tiny_index
    shifted = CAFFEINE_MASS * (1 + 12e-6)
    assert pi.window(index, shifted, ppm=10.0)[2] == []
    assert pi.window(index, shifted, ppm=20.0)[2] == [CAFFEINE_SMILES]


class RangeHandler(BaseHTTPRequestHandler):
    payload = bytes(range(256)) * 400

    def do_GET(self):
        start, end = self.headers["Range"].removeprefix("bytes=").split("-")
        start, end = int(start), int(end)
        body = self.payload[start : end + 1]
        self.send_response(206)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):
        pass


def test_segment_download_resumes_from_the_partial_file(tmp_path):
    server = HTTPServer(("127.0.0.1", 0), RangeHandler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{server.server_port}/file.gz"
    part = tmp_path / "file.gz.part0"
    low, high = 100, 5099
    part.write_bytes(RangeHandler.payload[low : low + 1234])
    pi._fetch_segment(url, part, low, high)
    server.shutdown()
    assert part.read_bytes() == RangeHandler.payload[low : high + 1]


@pytest.mark.skipif(not (ROOT / "data/external/pubchem_own/mass.npy").exists(), reason="index not built")
def test_real_index_caffeine_window_contains_caffeine():
    index = pi.load_index(ROOT / "data/external/pubchem_own")
    lo, hi, _ = pi.window(index, 194.0804, ppm=10.0)
    assert b"RYYVLZVUVIJVGH" in set(index.ik14[lo:hi].tolist())
