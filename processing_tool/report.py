"""
Batch report generation for Magic Georeferencer Processing algorithms.

Writes a per-image summary (matches, confidence, transform, RMSE, status)
as CSV (Excel-friendly) or HTML depending on the file extension.
"""

import csv
import html
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import List, Optional


@dataclass
class TargetReport:
    """Processing result for a single target image."""

    name: str
    source: str
    status: str = 'pending'          # ok | failed | skipped | cancelled
    matches_filtered: int = 0
    gcps_used: int = 0
    mean_confidence: Optional[float] = None
    geometric_score: Optional[float] = None
    distribution_quality: Optional[float] = None
    transform_used: str = ''
    rmse_map_units: Optional[float] = None
    rmse_source_px: Optional[float] = None
    output_crs: str = ''
    output_path: str = ''
    windows_tested: int = 0
    elapsed_s: float = 0.0
    error: str = ''


# Column order used in both CSV and HTML output.
_COLUMNS = [
    'name', 'status', 'matches_filtered', 'gcps_used', 'mean_confidence',
    'geometric_score', 'distribution_quality', 'transform_used',
    'rmse_map_units', 'rmse_source_px', 'output_crs', 'output_path',
    'windows_tested', 'elapsed_s', 'error', 'source',
]


def _fmt(value):
    if value is None:
        return ''
    if isinstance(value, float):
        return f'{value:.4f}'
    return str(value)


def summarize(reports: List[TargetReport]) -> dict:
    """Count statuses across the batch."""
    summary = {'total': len(reports), 'ok': 0, 'failed': 0, 'skipped': 0, 'cancelled': 0}
    for rep in reports:
        if rep.status in summary:
            summary[rep.status] += 1
    return summary


def write_csv(reports: List[TargetReport], path: Path):
    """Write the batch report as UTF-8 CSV with BOM (opens cleanly in Excel)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, 'w', encoding='utf-8-sig', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(_COLUMNS)
        for rep in reports:
            data = asdict(rep)
            writer.writerow([_fmt(data.get(col)) for col in _COLUMNS])


def write_html(reports: List[TargetReport], path: Path):
    """Write the batch report as a small standalone HTML page."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    summary = summarize(reports)

    status_colors = {
        'ok': '#1a7f37',
        'failed': '#cf222e',
        'skipped': '#9a6700',
        'cancelled': '#57606a',
        'pending': '#57606a',
    }

    rows = []
    for rep in reports:
        data = asdict(rep)
        cells = []
        for col in _COLUMNS:
            value = html.escape(_fmt(data.get(col)))
            if col == 'status':
                color = status_colors.get(rep.status, '#57606a')
                value = f'<span style="color:{color};font-weight:600">{value}</span>'
            cells.append(f'<td>{value}</td>')
        rows.append('<tr>' + ''.join(cells) + '</tr>')

    header = ''.join(f'<th>{html.escape(col)}</th>' for col in _COLUMNS)
    document = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Magic Georeferencer - batch report</title>
<style>
  body {{ font-family: Segoe UI, Arial, sans-serif; margin: 24px; }}
  h1 {{ font-size: 20px; }}
  p.summary {{ font-size: 14px; }}
  table {{ border-collapse: collapse; font-size: 12px; width: 100%; }}
  th, td {{ border: 1px solid #d0d7de; padding: 4px 8px; text-align: left; }}
  th {{ background: #f6f8fa; }}
  tr:nth-child(even) {{ background: #fafbfc; }}
</style>
</head>
<body>
<h1>Magic Georeferencer - batch report</h1>
<p class="summary">Total: {summary['total']} |
OK: {summary['ok']} | Failed: {summary['failed']} |
Skipped: {summary['skipped']} | Cancelled: {summary['cancelled']}</p>
<table>
<thead><tr>{header}</tr></thead>
<tbody>
{''.join(rows)}
</tbody>
</table>
</body>
</html>
"""
    with open(path, 'w', encoding='utf-8') as f:
        f.write(document)


def write_report(reports: List[TargetReport], path: Path):
    """Dispatch to CSV or HTML writer based on the file extension."""
    path = Path(path)
    if path.suffix.lower() in ('.html', '.htm'):
        write_html(reports, path)
    else:
        write_csv(reports, path)
