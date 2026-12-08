"""FastAPI REST service and built-in interactive playground (optional ``[server]`` extra)."""

from typing import Any

from hallucination_verifier import __version__
from hallucination_verifier.detector import Detector, DetectorConfig
from hallucination_verifier.types import DetectionReport

_PLAYGROUND_HTML = """<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>hallucination-verifier playground</title>
<style>
body{font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',Roboto,sans-serif;max-width:960px;margin:2rem auto;
padding:0 1rem;color:#101828;line-height:1.5}
textarea{width:100%;box-sizing:border-box;font:inherit;padding:.65rem;border:1px solid #d0d5dd;border-radius:8px}
label{display:block;font-weight:600;margin:.9rem 0 .25rem}
button{margin-top:1rem;background:#1570ef;color:#fff;border:0;padding:.6rem 1.2rem;border-radius:8px;
font-weight:600;cursor:pointer}button:hover{background:#175cd3}
#out{margin-top:1.5rem}
.row{display:flex;gap:.75rem;align-items:center;flex-wrap:wrap;margin-top:.75rem}
</style></head><body>
<h1>hallucination-verifier</h1>
<p>Claim-level hallucination detection. Paste an LLM response and reference context below.</p>
<label for="text">Response to verify</label>
<textarea id="text" rows="4">The Eiffel Tower is in Paris and was completed in 1887.
It is 330 metres tall.</textarea>
<label for="ctx">Reference context</label>
<textarea id="ctx" rows="4">The Eiffel Tower is a wrought-iron lattice tower in Paris, France.
It was completed in 1889 and stands 330 metres tall.</textarea>
<div class="row">
  <label style="margin:0"><input id="cov" type="checkbox"> Include coverage</label>
  <button id="go">Verify</button>
</div>
<div id="out"></div>
<script>
document.getElementById('go').onclick = async () => {
  const out = document.getElementById('out');
  out.textContent = 'Checking...';
  const res = await fetch('/v1/detect/html', {
    method: 'POST', headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({
      text: document.getElementById('text').value,
      context: document.getElementById('ctx').value,
      compute_coverage: document.getElementById('cov').checked
    })
  });
  out.innerHTML = await res.text();
};
</script></body></html>"""


def create_app(detector: Detector | None = None, backend: str = "lexical") -> Any:
    """Create a FastAPI application exposing ``/v1/detect``, ``/v1/batch``, ``/v1/extract``."""
    try:
        from fastapi import FastAPI, HTTPException
        from fastapi.responses import HTMLResponse
        from pydantic import BaseModel, Field
    except ImportError as exc:  # pragma: no cover - optional extra
        raise ImportError(
            "The REST server requires extra dependencies: pip install 'hallucination-verifier[server]'"
        ) from exc

    det = detector or Detector(DetectorConfig(backend=backend))

    class DetectRequest(BaseModel):
        text: str = Field(..., min_length=1)
        context: str | list[str] | None = None
        sources: list[str] | None = None
        samples: list[str] | None = None
        evidence: str | list[str] | None = None
        threshold: float | None = Field(default=None, ge=0.0, le=1.0)
        compute_coverage: bool = False

    class BatchRequest(BaseModel):
        items: list[DetectRequest] = Field(..., min_length=1, max_length=100)

    class ExtractRequest(BaseModel):
        text: str = Field(..., min_length=1)

    app = FastAPI(
        title="hallucination-verifier", version=__version__, description="Claim-level hallucination detection API"
    )

    def _run(req: DetectRequest) -> DetectionReport:
        runner = det
        if req.threshold is not None or req.compute_coverage != det.config.compute_coverage:
            cfg = DetectorConfig.from_dict(
                {
                    **det.config.to_dict(),
                    "threshold": req.threshold if req.threshold is not None else det.config.threshold,
                    "compute_coverage": req.compute_coverage,
                }
            )
            runner = Detector(config=cfg, backend=det.backend, extractor=det.extractor)
        return runner.detect(
            text=req.text,
            context=req.context,
            samples=req.samples,
            sources=req.sources,
            evidence=req.evidence,
        )

    @app.get("/", response_class=HTMLResponse)
    def playground() -> str:
        return _PLAYGROUND_HTML

    @app.get("/health")
    def health() -> dict[str, Any]:
        return {"status": "ok", "version": __version__, "backend": det.backend.name}

    @app.post("/v1/extract")
    def extract_endpoint(req: ExtractRequest) -> dict[str, Any]:
        return {"claims": [c.to_dict() for c in det.extract(req.text)]}

    @app.post("/v1/detect")
    def detect_endpoint(req: DetectRequest) -> dict[str, Any]:
        try:
            return _run(req).to_dict()
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/v1/detect/html", response_class=HTMLResponse)
    def detect_html_endpoint(req: DetectRequest) -> str:
        return _run(req).to_html()

    @app.post("/v1/batch")
    def batch_endpoint(req: BatchRequest) -> dict[str, Any]:
        return {"results": [_run(item).to_dict() for item in req.items]}

    return app


def run_server(host: str = "127.0.0.1", port: int = 8000, backend: str = "lexical") -> None:  # pragma: no cover
    try:
        import uvicorn
    except ImportError as exc:
        raise ImportError("Running the server requires: pip install 'hallucination-verifier[server]'") from exc
    uvicorn.run(create_app(backend=backend), host=host, port=port)
