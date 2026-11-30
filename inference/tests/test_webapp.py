"""Webapp endpoint tests for PCB Detect_Inference.

Tests /health and /upload endpoints without requiring a running model.
Uses Flask test client (no network needed).
"""
import json
import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

PROJECT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT / "webapp"))
sys.path.insert(0, str(PROJECT / "infer"))


@pytest.fixture
def app_client():
    """Create a Flask test client with a mocked pipeline."""
    with patch("pipeline.InferencePipeline") as MockPipeline:
        mock_pipeline = MagicMock()
        mock_pipeline.is_ready.return_value = False
        mock_pipeline.device = "cpu"
        mock_pipeline.dtype = "fp32"
        mock_pipeline.batch_size = 8
        mock_pipeline.classes = ["SH", "SP", "SC", "OP", "MB", "HB", "CS", "CFO", "BMFO"]
        MockPipeline.return_value = mock_pipeline

        # Import app after patching
        import importlib
        import app as app_module
        importlib.reload(app_module)
        app_module.pipeline = mock_pipeline
        app_module._rate_limiter = MagicMock()
        app_module._rate_limiter.allow.return_value = True

        client = app_module.app.test_client()
        yield client, mock_pipeline


def test_health_model_not_loaded(app_client):
    """GET /health returns 503 when model is not loaded."""
    client, mock_pipeline = app_client
    mock_pipeline.is_ready.return_value = False
    resp = client.get("/health")
    assert resp.status_code == 503
    data = json.loads(resp.data)
    assert data["model_loaded"] is False
    assert data["status"] == "model_not_loaded"


def test_health_model_loaded(app_client):
    """GET /health returns 200 when model is loaded."""
    client, mock_pipeline = app_client
    mock_pipeline.is_ready.return_value = True
    resp = client.get("/health")
    assert resp.status_code == 200
    data = json.loads(resp.data)
    assert data["model_loaded"] is True
    assert data["status"] == "ok"


def test_upload_no_files(app_client):
    """POST /upload with no files returns 400."""
    client, _ = app_client
    resp = client.post("/upload")
    assert resp.status_code == 400
    data = json.loads(resp.data)
    assert "error" in data


def test_upload_empty_file_list(app_client):
    """POST /upload with empty files returns 400."""
    client, _ = app_client
    resp = client.post("/upload", data={"files": []}, content_type="multipart/form-data")
    assert resp.status_code == 400


def test_rate_limit_enforced(app_client):
    """POST /upload returns 429 when rate limit is exceeded."""
    client, mock_pipeline = app_client
    mock_pipeline._rate_limiter = MagicMock()
    # Simulate rate limit exceeded
    import app as app_module
    app_module._rate_limiter.allow.return_value = False

    resp = client.post("/upload", data={
        "files": (b"fake image data", "test.jpg"),
    }, content_type="multipart/form-data")
    assert resp.status_code == 429
    data = json.loads(resp.data)
    assert "rate limit" in data["error"].lower()


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
