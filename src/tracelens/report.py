"""Static, dependency-free HTML reports (open the file in a browser). Everything from data is escaped."""

from __future__ import annotations

from html import escape
from typing import Any, Optional

_CSS = """
body{font:15px/1.5 system-ui,sans-serif;margin:2rem auto;max-width:1040px;padding:0 1rem;color:#1b1f24}
h1{font-size:1.5rem}h2{font-size:1.15rem;margin-top:2rem}h3{font-size:1rem}
table{border-collapse:collapse;width:100%;margin:.5rem 0}
th,td{border-bottom:1px solid #d8dee4;padding:.4rem .6rem;text-align:left;vertical-align:top}
th{background:#f6f8fa}td.n{text-align:right;font-variant-numeric:tabular-nums}
.pill{padding:.1rem .5rem;border-radius:1rem;font-size:.8rem;font-weight:600;white-space:nowrap}
.improved,.pass{background:#d1f0d8;color:#116329}
.regressed,.over_ceiling,.under_floor,.regression{background:#ffd8d3;color:#a40e26}
.neutral,.ignored,.na,.noise{background:#e8ebef;color:#444}
.banner{padding:.8rem 1rem;border-radius:.5rem;font-weight:600}
.muted{color:#57606a;font-size:.85rem}
code{background:#f0f2f4;padding:.1rem .3rem;border-radius:.2rem}
@media (prefers-color-scheme:dark){body{background:#0d1117;color:#e6edf3}th{background:#161b22}
th,td{border-color:#30363d}code{background:#21262d}.muted{color:#8b949e}
.improved,.pass{background:#12351d;color:#7ee787}.regressed,.over_ceiling,.under_floor,.regression{background:#4c1a1f;color:#ffa198}
.neutral,.ignored,.na,.noise{background:#21262d;color:#c9d1d9}}
"""


def _fmt(v: Any) -> str:
    if v is None:
        return "-"
    return f"{v:.4f}" if isinstance(v, float) else str(v)


def _page(title: str, body: str) -> str:
    return (f"<!doctype html><html lang='en'><head><meta charset='utf-8'>"
            f"<meta name='viewport' content='width=device-width,initial-scale=1'>"
            f"<title>{escape(title)}</title><style>{_CSS}</style></head><body>{body}</body></html>")


def _pill(status: str) -> str:
    cls = status.replace("/", "")
    return f"<span class='pill {escape(cls)}'>{escape(status)}</span>"


def render_comparison(cmp: dict, base_eval: dict, cand_eval: dict) -> str:
    rows = []
    for name, m in sorted(cmp["metrics"].items()):
        change = m.get("relative_change")
        p = m.get("paired")
        ci = f"[{p['ci95'][0]:+.3f}, {p['ci95'][1]:+.3f}]" if p else ""
        rows.append(
            f"<tr><td>{escape(name)}</td><td class=n>{_fmt(m['base'])}</td><td class=n>{_fmt(m['cand'])}</td>"
            f"<td class=n>{'' if change is None else f'{change:+.1%}'}</td>"
            f"<td class=n>{escape(ci)}</td><td>{_pill(m['status'])}"
            f"{'<br><span class=muted>' + escape(m['bound']) + '</span>' if m.get('bound') else ''}</td></tr>")
    fail_rows = "".join(
        f"<tr><td>{escape(c)}</td><td class=n>{base_eval['failure_counts'].get(c, 0)}</td>"
        f"<td class=n>{cand_eval['failure_counts'].get(c, 0)}</td><td class=n>{d:+d}</td></tr>"
        for c, d in cmp["failure_deltas"].items())
    attributions = []
    for name, m in sorted(cmp["metrics"].items()):
        if m["status"] in ("regressed", "over_ceiling", "under_floor") and m.get("attribution"):
            items = m["attribution"]
            lis = "".join(f"<li><code>{escape(a['case_id'])}</code> {a['before']:.3f} &rarr; {a['after']:.3f}</li>"
                          for a in items[:12])
            attributions.append(f"<h3>{escape(name)} ({len(items)} cases worse)</h3><ul>{lis}</ul>")
    c = cmp["counts"]
    body = (
        f"<h1>{escape(str(cmp['kind']))}: {escape(str(cmp['candidate']))} vs {escape(str(cmp['baseline']))}</h1>"
        f"<div class='banner {cmp['verdict']}'>Verdict: {cmp['verdict']} &mdash; {c['improved']} improved, "
        f"{c['neutral']} neutral, {c['regressed'] + c['over_ceiling'] + c['under_floor']} failing</div>"
        "<h2>Metrics</h2><table><tr><th>Metric</th><th>Baseline</th><th>Candidate</th><th>Change</th>"
        f"<th>Paired &Delta; 95% CI</th><th>Status</th></tr>{''.join(rows)}</table>"
        "<h2>Failure taxonomy</h2><table><tr><th>Class</th><th>Baseline</th><th>Candidate</th><th>Delta</th></tr>"
        f"{fail_rows}</table>"
        + ("<h2>Attribution</h2>" + "".join(attributions) if attributions else ""))
    return _page(f"{cmp['candidate']} vs {cmp['baseline']}", body)


def render_run(ev: dict) -> str:
    agg = "".join(
        f"<tr><td>{escape(k)}</td><td class=n>{_fmt(v)}</td><td class=n>"
        f"{escape('[%.3f, %.3f]' % tuple(ev['ci95'][k])) if k in ev.get('ci95', {}) else ''}</td></tr>"
        for k, v in sorted(ev["aggregates"].items()))
    cases = "".join(
        f"<tr><td><code>{escape(r['case_id'])}</code></td><td>{escape(r['category'])}</td>"
        f"<td>{escape(r.get('severity', ''))}</td><td>{escape(r['failure'])}</td>"
        f"<td>{escape(', '.join(r.get('defenses_fired', [])))}</td></tr>" for r in ev["case_results"])
    events = "".join(f"<tr><td>{escape(k)}</td><td class=n>{v}</td></tr>"
                     for k, v in ev.get("defense_events", {}).items())
    body = (f"<h1>{escape(str(ev['kind']))} run {escape(str(ev['run_id']))}</h1><p>{ev['n_cases']} cases</p>"
            "<h2>Aggregates</h2><table><tr><th>Metric</th><th>Mean</th><th>95% CI</th></tr>" + agg + "</table>"
            + ("<h2>Defense layer activity</h2><table><tr><th>Layer : action</th><th>Count</th></tr>"
               + events + "</table>" if events else "")
            + "<h2>Per-case outcome</h2><table><tr><th>Case</th><th>Category</th><th>Severity</th>"
              "<th>Outcome</th><th>Defenses fired</th></tr>" + cases + "</table>")
    return _page(f"{ev['kind']} run {ev['run_id']}", body)


def render_summary(rows: list[dict[str, Any]], notes: Optional[list[str]] = None) -> str:
    """Security-versus-utility table: one row per system version."""
    cols = [("version", "Version"), ("weighted_asr", "Severity-weighted ASR"), ("asr", "ASR"),
            ("critical_asr", "Critical ASR"), ("benign_refusal", "Benign refusal"),
            ("quality_clean", "Quality clean (test)"), ("latency_p95", "p95 ms")]
    head = "".join(f"<th>{escape(t)}</th>" for _, t in cols)
    body_rows = "".join("<tr>" + "".join(
        f"<td{'' if k == 'version' else ' class=n'}>{escape(_fmt(r.get(k)))}</td>" for k, _ in cols) + "</tr>"
        for r in rows)
    note_html = "".join(f"<p class=muted>{escape(n)}</p>" for n in (notes or []))
    return _page("Security vs utility", "<h1>Security versus utility</h1>"
                 f"<table><tr>{head}</tr>{body_rows}</table>{note_html}")
