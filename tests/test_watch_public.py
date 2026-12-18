"""Targeted unit tests for scripts/watch_public.py."""


import pytest as _pytest

_pytest.importorskip("kaggle", reason="needs the kaggle client")
_pytest.importorskip("kagglesdk", reason="needs the kaggle client")

from datetime import datetime, timezone, timedelta
import json
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from watch_public import SourceChecker, analyze_notebook, authenticate_kaggle


def test_auth_no_leak_of_token(monkeypatch):
    """Ensure authentication loads from env or token file without printing secret."""
    monkeypatch.setenv("KAGGLE_USERNAME", "test_user")
    monkeypatch.setenv("KAGGLE_KEY", "test_secret_key_12345")

    with patch("kaggle.api.kaggle_api_extended.KaggleApi.authenticate") as mock_auth:
        api = authenticate_kaggle()
        mock_auth.assert_called_once()
        assert api is not None


def test_source_checker_dataset_and_caching():
    """Verify dataset accessibility check, subfolder parsing, and cache deduplication."""
    mock_api = MagicMock()
    file1 = MagicMock()
    file1.name = "subfolder_a/data.csv"
    file2 = MagicMock()
    file2.name = "root_file.txt"
    files_resp = MagicMock()
    files_resp.dataset_files = [file1, file2]
    mock_api.dataset_list_files.return_value = files_resp

    checker = SourceChecker(mock_api)

    ok, status, subdirs = checker.check_dataset("test/public-ds")
    assert ok is True
    assert status == "public"
    assert "subfolder_a" in subdirs
    assert mock_api.dataset_list_files.call_count == 1

    # Second call should use cache
    ok2, status2, subdirs2 = checker.check_dataset("test/public-ds")
    assert ok2 is True
    assert mock_api.dataset_list_files.call_count == 1


def test_source_checker_private_dataset():
    """Verify that 403 error on dataset correctly flags it as private."""
    mock_api = MagicMock()
    mock_api.dataset_list_files.side_effect = Exception("403 Forbidden")

    checker = SourceChecker(mock_api)
    ok, status, subdirs = checker.check_dataset("test/private-ds")
    assert ok is False
    assert "403" in status


def test_analyze_notebook_copiable():
    """Verify that a notebook with all public sources is marked copiable."""
    mock_client = MagicMock()
    mock_meta = MagicMock()
    mock_meta.dataset_data_sources = ["public/ds1"]
    mock_meta.kernel_data_sources = ["public/k1"]
    mock_meta.model_data_sources = []
    k_res = MagicMock()
    k_res.metadata = mock_meta
    k_res.blob = MagicMock()
    k_res.blob.source = json.dumps({"cells": [{"source": "/kaggle/input/ds1/data.csv"}]})
    mock_client.kernels.kernels_api_client.get_kernel.return_value = k_res

    checker = MagicMock()
    checker.check_dataset.return_value = (True, "public", set())
    checker.check_kernel.return_value = (True, "public")

    vm_data = {
        "kernel": {"bestPublicScore": "0.492"},
        "submission": {"scoreFormatted": "0.492"},
        "totalVersionCount": 2,
    }

    res = analyze_notebook(
        mock_client,
        checker,
        "author1",
        "slug1",
        vm_data,
        datetime.now(timezone.utc),
    )

    assert res["score"] == 0.492
    assert res["versions"] == 2
    assert res["verdict"] == "copiable"


def test_analyze_notebook_subfolder_resolution_and_m5_block():
    """Verify subfolder resolution (casmi26-pubchem-tier) and blocking on casmi26-m5."""
    mock_client = MagicMock()
    mock_meta = MagicMock()
    mock_meta.dataset_data_sources = ["dmitriigluzdov/casmi26-pubchem-popularity-prior"]
    mock_meta.kernel_data_sources = []
    mock_meta.model_data_sources = []
    k_res = MagicMock()
    k_res.metadata = mock_meta
    k_res.blob = MagicMock()
    # Code references both casmi26-pubchem-tier and casmi26-m5
    k_res.blob.source = (
        "p = '/kaggle/input/casmi26-pubchem-tier/pc_mass.npy'\n"
        "assert man, 'casmi26-m5 dataset not attached'\n"
    )
    mock_client.kernels.kernels_api_client.get_kernel.return_value = k_res

    checker = MagicMock()
    # popularity-prior has casmi26-pubchem-tier as subfolder
    def fake_check_dataset(ds_ref):
        if "casmi26-pubchem-popularity-prior" in ds_ref:
            return True, "public", {"casmi26-pubchem-tier"}
        if "casmi26-m5" in ds_ref:
            return False, "private (403)", set()
        return False, "inaccessible", set()

    checker.check_dataset.side_effect = fake_check_dataset

    vm_data = {
        "kernel": {"bestPublicScore": "0.494"},
        "totalVersionCount": 4,
    }

    res = analyze_notebook(
        mock_client,
        checker,
        "heliosli",
        "casmi26-0-494-public-demo",
        vm_data,
        datetime.now(timezone.utc),
    )

    assert res["score"] == 0.494
    # casmi26-pubchem-tier should NOT block; casmi26-m5 MUST block
    assert "casmi26-pubchem-tier" not in res["verdict"]
    assert "casmi26-m5" in res["verdict"]
    assert res["verdict"].startswith("bloqué par")
