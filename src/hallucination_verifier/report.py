"""Render :class:`~hallucination_verifier.types.DetectionReport` objects as text, Markdown or HTML."""

from __future__ import annotations

import html

from hallucination_verifier.types import DetectionReport, Label

_ICON = {Label.SUPPORTED: "\u2705", Label.CONTRADICTED: "\u274c", Label.UNVERIFIABLE: "\u26a0\ufe0f"}
_ANSI = {Label.SUPPORTED: "\033[32m", Label.CONTRADICTED: "\033[31m", Label.UNVERIFIABLE: "\033[33m"}
_RESET = "\033[0m"
_BG = {Label.SUPPORTED: "#d1fadf", Label.CONTRADICTED: "#fecdca", Label.UNVERIFIABLE: "#fef0c7"}
_FG = {Label.SUPPORTED: "#05603a", Label.CONTRADICTED: "#912018", Label.UNVERIFIABLE: "#93370d"}


def render_text(report: DetectionReport, color: bool = False) -> str:
    verdict = "HALLUCINATION RISK" if report.is_hallucinated else "OK"
    lines = [
        f"hallucination-verifier | score={report.score:.3f} | verdict={verdict} | "
        f"flagged={len(report.flagged)}/{len(report.claims)} | modes={','.join(report.modes)} | "
        f"backend={report.backend} | {report.elapsed_ms:.0f} ms",
        "",
    ]
    for r in report.claims:
        tag = r.label.value.upper()
        if color:
            tag = f"{_ANSI[r.label]}{tag}{_RESET}"
        lines.append(f"[{r.claim.index}] {tag:<12} {r.score:.2f}  {r.claim.text}")
        for reason in r.reasons:
            lines.append(f"      - {reason}")
        if r.evidence and r.label != Label.SUPPORTED:
            ev = r.evidence[0].text.replace("\n", " ")
            lines.append(f"      evidence[{r.evidence[0].source}]: {ev[:160]}{'...' if len(ev) > 160 else ''}")
    if report.coverage:
        lines += ["", f"coverage={report.coverage.coverage:.2f} omission_risk={report.coverage.omission_risk:.2f}"]
        for m in report.coverage.missing[:5]:
            lines.append(f"      missing: {m}")
    if report.citations:
        c = report.citations
        lines += ["", f"citation_recall={c.citation_recall:.2f} citation_precision={c.citation_precision:.2f}"]
        for issue in c.issues:
            lines.append(f"      - {issue}")
    return "\n".join(lines)


def render_markdown(report: DetectionReport) -> str:
    verdict = "\u274c Hallucination risk" if report.is_hallucinated else "\u2705 No hallucination detected"
    out = [
        "## hallucination-verifier report",
        "",
        f"**Verdict:** {verdict}  ",
        f"**Score:** `{report.score:.3f}` (threshold `{report.threshold}`)  ",
        f"**Claims:** {len(report.claims)} total, {len(report.flagged)} flagged  ",
        f"**Modes:** {', '.join(report.modes)} | **Backend:** `{report.backend}`",
        "",
        "| # | Verdict | Score | Claim | Reasons |",
        "|---|---------|-------|-------|---------|",
    ]
    for r in report.claims:
        reasons = "<br>".join(_md_escape(x) for x in r.reasons) or ""
        out.append(
            f"| {r.claim.index} | {_ICON[r.label]} {r.label.value} | {r.score:.2f} | {_md_escape(r.claim.text)} "
            f"| {reasons} |"
        )
    if report.coverage:
        cov = report.coverage
        out += ["", f"**Coverage:** {cov.coverage:.0%} (omission risk {cov.omission_risk:.0%})"]
        if cov.missing:
            out.append("")
            out.append("Missing facts:")
            out += [f"- {_md_escape(m)}" for m in cov.missing]
    if report.citations:
        c = report.citations
        out += [
            "",
            f"**Citations:** recall {c.citation_recall:.0%}, precision {c.citation_precision:.0%} "
            f"({c.cited_claims}/{c.total_claims} claims cited)",
        ]
        out += [f"- {_md_escape(i)}" for i in c.issues]
    return "\n".join(out) + "\n"


def _md_escape(s: str) -> str:
    return s.replace("|", "\\|").replace("\n", " ")


_CSS = """
body{font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',Roboto,sans-serif;max-width:960px;margin:2rem auto;
padding:0 1rem;color:#101828;line-height:1.6}
h1{font-size:1.5rem;margin-bottom:.25rem}.meta{color:#475467;font-size:.9rem}
.score{display:inline-block;padding:.2rem .6rem;border-radius:999px;font-weight:600;color:#fff}
.text{border:1px solid #eaecf0;border-radius:12px;padding:1rem 1.25rem;margin:1.25rem 0;white-space:pre-wrap}
mark{border-radius:4px;padding:0 2px;cursor:help}
table{border-collapse:collapse;width:100%;font-size:.92rem}th,td{border-bottom:1px solid #eaecf0;padding:.5rem;
text-align:left;vertical-align:top}th{background:#f9fafb}.pill{border-radius:999px;padding:.1rem .5rem;
font-size:.8rem;font-weight:600}ul{margin:.25rem 0;padding-left:1.1rem}.ev{color:#475467;font-size:.85rem}
"""


def render_html(report: DetectionReport, title: str = "hallucination-verifier report") -> str:
    """Self-contained HTML page with the response highlighted claim by claim."""
    text = report.text
    spans = sorted(
        {(r.claim.start, r.claim.end): r for r in report.claims if 0 <= r.claim.start < r.claim.end}.items()
    )
    pieces: list[str] = []
    cursor = 0
    for (start, end), r in spans:
        if start < cursor:
            continue
        pieces.append(html.escape(text[cursor:start]))
        tip = html.escape(f"{r.label.value} ({r.score:.2f})" + ("\n" + "\n".join(r.reasons) if r.reasons else ""))
        pieces.append(
            f'<mark style="background:{_BG[r.label]};color:{_FG[r.label]}" title="{tip}">'
            f"{html.escape(text[start:end])}</mark>"
        )
        cursor = end
    pieces.append(html.escape(text[cursor:]))
    color = "#d92d20" if report.is_hallucinated else "#039855"
    rows = []
    for r in report.claims:
        reasons = "".join(f"<li>{html.escape(x)}</li>" for x in r.reasons)
        ev = html.escape(r.evidence[0].text[:300]) if r.evidence else ""
        rows.append(
            f"<tr><td>{r.claim.index}</td><td><span class='pill' style='background:{_BG[r.label]};"
            f"color:{_FG[r.label]}'>{r.label.value}</span></td><td>{r.score:.2f}</td>"
            f"<td>{html.escape(r.claim.text)}<ul>{reasons}</ul></td><td class='ev'>{ev}</td></tr>"
        )
    extra = ""
    if report.coverage:
        missing = "".join(f"<li>{html.escape(m)}</li>" for m in report.coverage.missing)
        extra += (
            f"<h2>Coverage</h2><p>{report.coverage.coverage:.0%} of reference facts conveyed "
            f"(omission risk {report.coverage.omission_risk:.0%}).</p><ul>{missing}</ul>"
        )
    if report.citations:
        c = report.citations
        issues = "".join(f"<li>{html.escape(i)}</li>" for i in c.issues)
        extra += (
            f"<h2>Citations</h2><p>Recall {c.citation_recall:.0%} &middot; precision "
            f"{c.citation_precision:.0%}</p><ul>{issues}</ul>"
        )
    return f"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>{html.escape(title)}</title>
<style>{_CSS}</style></head><body>
<h1>{html.escape(title)}</h1>
<div class="meta"><span class="score" style="background:{color}">score {report.score:.2f}</span>
&nbsp;{len(report.flagged)}/{len(report.claims)} claims flagged &middot; modes: {", ".join(report.modes)}
&middot; backend: {html.escape(report.backend)} &middot; {report.elapsed_ms:.0f} ms</div>
<div class="text">{"".join(pieces)}</div>
<table><thead><tr><th>#</th><th>Verdict</th><th>Score</th><th>Claim</th><th>Best evidence</th></tr></thead>
<tbody>{"".join(rows)}</tbody></table>{extra}
</body></html>"""
