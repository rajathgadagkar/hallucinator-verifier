"""Tests for the CLI and FastAPI REST server."""

from __future__ import annotations

import json
from pathlib import Path

from fastapi.testclient import TestClient

from hallucination_verifier.cli import main
from hallucination_verifier.server import create_app


def test_cli_check_formats_and_exit_codes(tmp_path: Path, capsys: object) -> None:
    ctx_file = tmp_path / "ctx.txt"
    ctx_file.write_text("Water boils at 100 degrees Celsius at sea level.")
    out_html = tmp_path / "report.html"

    rc = main(["check", "Water boils at 100 degrees Celsius.", "-c", f"@{ctx_file}", "-f", "json"])
    assert rc == 0
    captured = capsys.readouterr()  # type: ignore[attr-defined]
    data = json.loads(captured.out)
    assert data["is_hallucinated"] is False

    rc_fail = main(
        [
            "check",
            "Water boils at 50 degrees Celsius.",
            "-c",
            f"@{ctx_file}",
            "-f",
            "html",
            "-o",
            str(out_html),
            "--fail-on-hallucination",
        ]
    )
    assert rc_fail == 1
    assert "<!doctype html>" in out_html.read_text()


def test_cli_batch_eval_and_calibrate(tmp_path: Path, capsys: object) -> None:
    dataset = tmp_path / "data.jsonl"
    rows = [
        {"id": "1", "text": "Paris is in France.", "context": "Paris is the capital of France.", "label": 0},
        {"id": "2", "text": "Paris is in Spain.", "context": "Paris is the capital of France.", "label": 1},
    ]
    dataset.write_text("\n".join(json.dumps(r) for r in rows) + "\n")

    batch_out = tmp_path / "out.jsonl"
    assert main(["batch", str(dataset), "-o", str(batch_out)]) == 0
    out_rows = [json.loads(line) for line in batch_out.read_text().splitlines() if line.strip()]
    assert len(out_rows) == 2
    assert out_rows[0]["is_hallucinated"] is False
    assert out_rows[1]["is_hallucinated"] is True

    assert main(["eval", str(dataset), "-f", "json"]) == 0
    eval_data = json.loads(capsys.readouterr().out)  # type: ignore[attr-defined]
    assert eval_data["accuracy"] == 1.0

    cal_path = tmp_path / "cal.json"
    assert main(["calibrate", str(dataset), "-o", str(cal_path), "-m", "platt"]) == 0
    assert json.loads(cal_path.read_text())["method"] == "platt"


def test_fastapi_server_endpoints() -> None:
    client = TestClient(create_app())

    r = client.get("/health")
    assert r.status_code == 200 and r.json()["status"] == "ok"

    r_ui = client.get("/")
    assert r_ui.status_code == 200 and "hallucination-verifier" in r_ui.text

    r_ext = client.post("/v1/extract", json={"text": "Mars has two moons. Phobos is the larger one."})
    assert r_ext.status_code == 200 and len(r_ext.json()["claims"]) == 2

    r_det = client.post(
        "/v1/detect",
        json={
            "text": "The Eiffel Tower was completed in 1887.",
            "context": "The Eiffel Tower was completed in 1889.",
            "compute_coverage": True,
        },
    )
    assert r_det.status_code == 200
    body = r_det.json()
    assert body["is_hallucinated"] is True
    assert body["coverage"] is not None

    r_html = client.post(
        "/v1/detect/html",
        json={"text": "Paris is in France.", "context": "Paris is in France."},
    )
    assert r_html.status_code == 200 and "<!doctype html>" in r_html.text

    r_batch = client.post(
        "/v1/batch",
        json={
            "items": [
                {"text": "Water boils at 100 C.", "context": "Water boils at 100 C."},
                {"text": "Water boils at 20 C.", "context": "Water boils at 100 C."},
            ]
        },
    )
    assert r_batch.status_code == 200
    results = r_batch.json()["results"]
    assert results[0]["is_hallucinated"] is False
    assert results[1]["is_hallucinated"] is True
