"""
report_generator.py
--------------------
HTML Safety Report Generator for the Smart Construction Site Safety Monitoring
system.

Produces a self-contained, print-ready HTML report from compliance and score
data. The report can be served directly from Flask or saved as a static file.
"""

import os
from datetime import datetime
from typing import List, Dict, Any

from utils.score import SafetyScoreResult


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

REPORT_DATE_FORMAT: str = "%d %B %Y"
REPORT_TIME_FORMAT: str = "%I:%M %p"

RISK_BADGE_CLASSES: Dict[str, str] = {
    "Excellent":     "badge-excellent",
    "Good":          "badge-good",
    "Moderate Risk": "badge-moderate",
    "Critical":      "badge-critical",
}

PPE_COLUMN_ORDER: List[str] = ["Helmet", "Safety Vest", "Gloves", "Goggles"]


# ---------------------------------------------------------------------------
# Internal Helpers
# ---------------------------------------------------------------------------

def _badge_class(status: str) -> str:
    """Return a CSS class name for a given risk status badge."""
    return RISK_BADGE_CLASSES.get(status, "badge-secondary")


def _ppe_cell(present: bool) -> str:
    """Return an HTML table cell with a coloured icon for PPE status."""
    if present:
        return '<td class="text-center"><span class="ppe-ok">&#10003;</span></td>'
    return '<td class="text-center"><span class="ppe-missing">&#10007;</span></td>'


def _build_worker_rows(worker_summaries: List[Dict[str, Any]]) -> str:
    """
    Build HTML <tr> rows for the compliance table.

    Args:
        worker_summaries: List of worker summary dicts from compliance analyser.

    Returns:
        An HTML string of <tr> elements.
    """
    rows: List[str] = []
    for worker in worker_summaries:
        status_class = "row-compliant" if worker["is_compliant"] else "row-violation"
        status_badge = (
            '<span class="status-badge compliant">Compliant</span>'
            if worker["is_compliant"]
            else '<span class="status-badge non-compliant">Non-Compliant</span>'
        )
        missing_text = (
            "—" if not worker["missing_ppe"]
            else ", ".join(worker["missing_ppe"])
        )

        ppe_cells = "".join(
            _ppe_cell(worker["ppe_status"].get(col, False))
            for col in PPE_COLUMN_ORDER
        )

        rows.append(
            f'<tr class="{status_class}">'
            f'<td class="text-center fw-bold">Worker {worker["worker_id"]}</td>'
            f"{ppe_cells}"
            f'<td class="text-center">{missing_text}</td>'
            f'<td class="text-center">{status_badge}</td>'
            f"</tr>"
        )

    return "\n".join(rows)


def _build_violation_list(recommendations: List[str]) -> str:
    """
    Build an HTML <ul> list of recommendations.

    Args:
        recommendations: List of recommendation strings.

    Returns:
        An HTML string of <li> elements inside a <ul>.
    """
    if not recommendations:
        return "<p class='text-success fw-semibold'>No violations detected.</p>"

    items = "\n".join(
        f'<li class="recommendation-item">{rec}</li>'
        for rec in recommendations
    )
    return f'<ul class="recommendation-list">{items}</ul>'


def _build_compliance_summary_rows(compliance_rates: Dict[str, float]) -> str:
    """Build summary stat rows for the compliance rate section."""
    rows: List[str] = []
    for ppe_name, rate in compliance_rates.items():
        if rate >= 85:
            bar_class = "bg-success"
        elif rate >= 60:
            bar_class = "bg-warning"
        else:
            bar_class = "bg-danger"

        rows.append(
            f"""
            <div class="compliance-row">
                <div class="compliance-label">{ppe_name}</div>
                <div class="compliance-bar-container">
                    <div class="compliance-bar {bar_class}" style="width:{rate}%"></div>
                </div>
                <div class="compliance-value">{rate}%</div>
            </div>"""
        )
    return "\n".join(rows)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def generate_report(
    compliance_data: Dict[str, Any],
    score_result: SafetyScoreResult,
    recommendations: List[str],
    project_name: str = "Construction Site Alpha",
    image_filename: str = "",
) -> str:
    """
    Generate a complete, self-contained HTML safety report.

    Args:
        compliance_data:  Output from `compliance.analyse_compliance()`.
        score_result:     Output from `score.calculate_safety_score()`.
        recommendations:  Output from `compliance.build_recommendations()`.
        project_name:     Human-readable project/site name.
        image_filename:   Original uploaded image filename for reference.

    Returns:
        A complete HTML document string.
    """
    now: datetime = datetime.now()
    report_date: str = now.strftime(REPORT_DATE_FORMAT)
    report_time: str = now.strftime(REPORT_TIME_FORMAT)

    worker_rows: str = _build_worker_rows(compliance_data["worker_summaries"])
    violation_list: str = _build_violation_list(recommendations)
    compliance_bars: str = _build_compliance_summary_rows(
        compliance_data["compliance_rates"]
    )

    badge_cls: str = _badge_class(score_result.status)
    score_colour_map: Dict[str, str] = {
        "Excellent": "#22c55e",
        "Good": "#06b6d4",
        "Moderate Risk": "#f59e0b",
        "Critical": "#ef4444",
    }
    score_colour: str = score_colour_map.get(score_result.status, "#6b7280")

    html: str = f"""<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8" />
    <meta name="viewport" content="width=device-width, initial-scale=1.0" />
    <title>PPE Safety Report — {project_name}</title>
    <style>
        /* ── Reset & Base ────────────────────────────────────────── */
        *, *::before, *::after {{ box-sizing: border-box; margin: 0; padding: 0; }}
        body {{
            font-family: 'Segoe UI', Arial, sans-serif;
            background: #f0f4f8;
            color: #1e293b;
            padding: 20px;
        }}

        /* ── Report Container ──────────────────────────────────── */
        .report-container {{
            max-width: 900px;
            margin: 0 auto;
            background: #ffffff;
            border-radius: 12px;
            overflow: hidden;
            box-shadow: 0 4px 24px rgba(0,0,0,0.10);
        }}

        /* ── Header ───────────────────────────────────────────── */
        .report-header {{
            background: linear-gradient(135deg, #0f172a 0%, #1e3a5f 60%, #1d4ed8 100%);
            color: white;
            padding: 36px 40px;
            display: flex;
            justify-content: space-between;
            align-items: center;
        }}
        .report-header .logo-area h1 {{
            font-size: 1.6rem;
            font-weight: 800;
            letter-spacing: -0.5px;
        }}
        .report-header .logo-area p {{
            font-size: 0.85rem;
            opacity: 0.75;
            margin-top: 4px;
        }}
        .report-header .meta {{ text-align: right; font-size: 0.85rem; opacity: 0.85; }}
        .report-header .meta strong {{ display: block; font-size: 1rem; opacity: 1; }}

        /* ── Score Hero ───────────────────────────────────────── */
        .score-hero {{
            background: #f8fafc;
            border-bottom: 1px solid #e2e8f0;
            padding: 32px 40px;
            display: flex;
            align-items: center;
            gap: 32px;
        }}
        .score-circle {{
            width: 110px; height: 110px;
            border-radius: 50%;
            background: conic-gradient({score_colour} {score_result.score * 3.6}deg, #e2e8f0 0deg);
            display: flex; align-items: center; justify-content: center;
            flex-shrink: 0;
            position: relative;
        }}
        .score-circle::after {{
            content: "";
            position: absolute;
            width: 80px; height: 80px;
            border-radius: 50%;
            background: #f8fafc;
        }}
        .score-inner {{
            position: relative; z-index: 1;
            text-align: center;
        }}
        .score-inner .score-num {{
            font-size: 1.8rem;
            font-weight: 900;
            color: {score_colour};
            line-height: 1;
        }}
        .score-inner .score-label {{
            font-size: 0.6rem;
            color: #64748b;
            font-weight: 600;
            text-transform: uppercase;
        }}
        .score-details h2 {{ font-size: 1.3rem; font-weight: 700; color: #0f172a; }}
        .score-details p  {{ color: #475569; font-size: 0.9rem; margin-top: 6px; }}

        /* ── Badge ────────────────────────────────────────────── */
        .risk-badge {{
            display: inline-block;
            padding: 5px 14px;
            border-radius: 999px;
            font-size: 0.78rem;
            font-weight: 700;
            letter-spacing: 0.5px;
            text-transform: uppercase;
            margin-top: 10px;
        }}
        .badge-excellent  {{ background: #dcfce7; color: #166534; }}
        .badge-good       {{ background: #cffafe; color: #155e75; }}
        .badge-moderate   {{ background: #fef3c7; color: #92400e; }}
        .badge-critical   {{ background: #fee2e2; color: #991b1b; }}

        /* ── Stats Grid ───────────────────────────────────────── */
        .stats-grid {{
            display: grid;
            grid-template-columns: repeat(4, 1fr);
            gap: 0;
            border-bottom: 1px solid #e2e8f0;
        }}
        .stat-card {{
            padding: 20px 24px;
            text-align: center;
            border-right: 1px solid #e2e8f0;
        }}
        .stat-card:last-child {{ border-right: none; }}
        .stat-card .stat-value {{
            font-size: 2rem;
            font-weight: 800;
            color: #1d4ed8;
        }}
        .stat-card .stat-label {{
            font-size: 0.75rem;
            color: #64748b;
            text-transform: uppercase;
            letter-spacing: 0.5px;
            margin-top: 4px;
        }}

        /* ── Section ──────────────────────────────────────────── */
        .report-section {{ padding: 28px 40px; border-bottom: 1px solid #e2e8f0; }}
        .section-title {{
            font-size: 1rem;
            font-weight: 700;
            color: #0f172a;
            text-transform: uppercase;
            letter-spacing: 1px;
            margin-bottom: 18px;
            display: flex;
            align-items: center;
            gap: 8px;
        }}
        .section-title::before {{
            content: "";
            display: inline-block;
            width: 4px; height: 18px;
            background: #1d4ed8;
            border-radius: 2px;
        }}

        /* ── Compliance Bars ──────────────────────────────────── */
        .compliance-row {{
            display: flex;
            align-items: center;
            gap: 12px;
            margin-bottom: 12px;
        }}
        .compliance-label {{
            width: 110px;
            font-size: 0.85rem;
            font-weight: 600;
            color: #374151;
            flex-shrink: 0;
        }}
        .compliance-bar-container {{
            flex: 1;
            background: #e2e8f0;
            border-radius: 6px;
            height: 10px;
            overflow: hidden;
        }}
        .compliance-bar {{
            height: 100%;
            border-radius: 6px;
            transition: width 0.4s ease;
        }}
        .compliance-value {{
            width: 45px;
            text-align: right;
            font-size: 0.85rem;
            font-weight: 700;
            color: #1e293b;
        }}

        /* ── Worker Table ─────────────────────────────────────── */
        .worker-table {{
            width: 100%;
            border-collapse: collapse;
            font-size: 0.88rem;
        }}
        .worker-table thead tr {{
            background: #0f172a;
            color: white;
        }}
        .worker-table th {{
            padding: 10px 12px;
            text-align: center;
            font-weight: 600;
            letter-spacing: 0.3px;
            white-space: nowrap;
        }}
        .worker-table td {{ padding: 10px 12px; border-bottom: 1px solid #e2e8f0; }}
        .row-compliant    {{ background: #f0fdf4; }}
        .row-violation    {{ background: #fff7f7; }}
        .ppe-ok      {{ color: #16a34a; font-size: 1.1rem; font-weight: 700; }}
        .ppe-missing {{ color: #dc2626; font-size: 1.1rem; font-weight: 700; }}
        .status-badge {{
            display: inline-block;
            padding: 3px 10px;
            border-radius: 999px;
            font-size: 0.72rem;
            font-weight: 700;
        }}
        .status-badge.compliant     {{ background: #dcfce7; color: #166534; }}
        .status-badge.non-compliant {{ background: #fee2e2; color: #991b1b; }}

        /* ── Recommendations ──────────────────────────────────── */
        .recommendation-list {{
            list-style: none;
            padding: 0;
        }}
        .recommendation-item {{
            padding: 9px 14px;
            margin-bottom: 8px;
            background: #fef3c7;
            border-left: 4px solid #f59e0b;
            border-radius: 0 6px 6px 0;
            font-size: 0.87rem;
            color: #78350f;
        }}

        /* ── Footer ───────────────────────────────────────────── */
        .report-footer {{
            background: #0f172a;
            color: rgba(255,255,255,0.5);
            text-align: center;
            padding: 16px 40px;
            font-size: 0.78rem;
        }}

        /* ── Print ────────────────────────────────────────────── */
        @media print {{
            body {{ background: white; padding: 0; }}
            .report-container {{ box-shadow: none; border-radius: 0; }}
            .no-print {{ display: none !important; }}
        }}

        /* ── bg colours for bars ─────────────────────────────── */
        .bg-success {{ background: #16a34a; }}
        .bg-warning {{ background: #f59e0b; }}
        .bg-danger  {{ background: #dc2626; }}
    </style>
</head>
<body>
<div class="report-container">

    <!-- Header -->
    <div class="report-header">
        <div class="logo-area">
            <h1>&#9949; PPE Safety Report</h1>
            <p>Smart Construction Site Safety Monitoring System</p>
        </div>
        <div class="meta">
            <strong>{project_name}</strong>
            <span>{report_date}</span><br/>
            <span>{report_time}</span>
            {f'<br/><span style="opacity:0.6">Image: {image_filename}</span>' if image_filename else ''}
        </div>
    </div>

    <!-- Score Hero -->
    <div class="score-hero">
        <div class="score-circle">
            <div class="score-inner">
                <div class="score-num">{score_result.score}</div>
                <div class="score-label">/100</div>
            </div>
        </div>
        <div class="score-details">
            <h2>Overall Safety Score</h2>
            <p>Based on PPE compliance analysis of {compliance_data["total_workers"]} detected worker(s).</p>
            <span class="risk-badge {badge_cls}">{score_result.status}</span>
        </div>
    </div>

    <!-- Stats Strip -->
    <div class="stats-grid">
        <div class="stat-card">
            <div class="stat-value">{compliance_data["total_workers"]}</div>
            <div class="stat-label">Total Workers</div>
        </div>
        <div class="stat-card">
            <div class="stat-value" style="color:#16a34a">{compliance_data["compliant_workers"]}</div>
            <div class="stat-label">Compliant</div>
        </div>
        <div class="stat-card">
            <div class="stat-value" style="color:#dc2626">{compliance_data["non_compliant_workers"]}</div>
            <div class="stat-label">Non-Compliant</div>
        </div>
        <div class="stat-card">
            <div class="stat-value" style="color:#f59e0b">{compliance_data["total_violations"]}</div>
            <div class="stat-label">Violations</div>
        </div>
    </div>

    <!-- Compliance Rates -->
    <div class="report-section">
        <div class="section-title">PPE Compliance Rates</div>
        {compliance_bars}
    </div>

    <!-- Worker Table -->
    <div class="report-section">
        <div class="section-title">Worker Compliance Detail</div>
        <table class="worker-table">
            <thead>
                <tr>
                    <th>Worker</th>
                    <th>Helmet</th>
                    <th>Safety Vest</th>
                    <th>Gloves</th>
                    <th>Goggles</th>
                    <th>Missing PPE</th>
                    <th>Status</th>
                </tr>
            </thead>
            <tbody>
                {worker_rows}
            </tbody>
        </table>
    </div>

    <!-- Recommendations -->
    <div class="report-section">
        <div class="section-title">Recommendations</div>
        {violation_list}
    </div>

    <!-- Footer -->
    <div class="report-footer">
        Generated by Smart PPE Monitor &mdash; {report_date} {report_time}
        &nbsp;|&nbsp; Confidential Safety Report
    </div>

</div>
</body>
</html>"""

    return html


def save_report(
    html_content: str,
    reports_dir: str,
    filename: str = "",
) -> str:
    """
    Persist an HTML report to disk.

    Args:
        html_content: The HTML string produced by `generate_report`.
        reports_dir:  Directory where reports are stored.
        filename:     Target filename (auto-generated if empty).

    Returns:
        The absolute path of the saved report file.
    """
    os.makedirs(reports_dir, exist_ok=True)

    if not filename:
        timestamp: str = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"safety_report_{timestamp}.html"

    report_path: str = os.path.join(reports_dir, filename)

    with open(report_path, "w", encoding="utf-8") as fh:
        fh.write(html_content)

    return report_path
