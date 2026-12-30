"""Visualization Engine: interactive plotly charts + verification dashboard."""
import re
from pathlib import Path
from typing import Dict, List

import pandas as pd


def _slug(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9_\-]", "_", str(text))[:80] or "eq"


class VisualizationEngine:

    # Binary classification — a single color for all anomaly markers
    ANOMALY_COLORS = {
        "anomaly": "#e74c3c",
    }

    def __init__(self, output_dir: str):
        self.output_dir = Path(output_dir)
        self.plot_dir = self.output_dir / "plots"
        self.plot_dir.mkdir(parents=True, exist_ok=True)

    # ---- per-equipment interactive plot ------------------------------

    def create_time_series_plot(
        self,
        data: pd.DataFrame,
        threshold: float = 0.95,
        equipment_id: str = "",
    ) -> str:
        try:
            import plotly.graph_objects as go
            from plotly.subplots import make_subplots
        except ImportError:
            return self._fallback_plot(data, equipment_id)

        df = data.sort_values("timestamp").copy()
        fig = make_subplots(
            rows=2, cols=1, shared_xaxes=True,
            row_heights=[0.7, 0.3], vertical_spacing=0.08,
            subplot_titles=("Sensor value", "Anomaly score"),
        )

        fig.add_trace(go.Scatter(
            x=df["timestamp"], y=df["value"],
            mode="lines", name="value",
            line=dict(color="#2c3e50", width=1.4),
            hovertemplate="%{x}<br>value: %{y:.4g}<extra></extra>",
        ), row=1, col=1)

        if "is_alert" in df.columns:
            alerts_df = df[df["is_alert"]]
            if not alerts_df.empty:
                fig.add_trace(go.Scatter(
                    x=alerts_df["timestamp"], y=alerts_df["value"],
                    mode="markers", name="anomaly",
                    marker=dict(color=self.ANOMALY_COLORS["anomaly"],
                                size=10, symbol="x", linewidth=1),
                    customdata=alerts_df["normalized_score"],
                    hovertemplate=(
                        "%{x}<br>value: %{y:.4g}"
                        "<br>score: %{customdata:.3f}<extra></extra>"),
                ), row=1, col=1)

        if "normalized_score" in df.columns:
            fig.add_trace(go.Scatter(
                x=df["timestamp"], y=df["normalized_score"],
                mode="lines", name="score",
                line=dict(color="#7f8c8d", width=1),
                hovertemplate="%{x}<br>score: %{y:.3f}<extra></extra>",
            ), row=2, col=1)
            fig.add_hline(
                y=threshold, line_dash="dash", line_color="#e74c3c",
                opacity=0.7, row=2, col=1,
                annotation_text=f"threshold = {threshold:.3f}",
                annotation_position="top right",
            )

        fig.update_layout(
            title=equipment_id or "Time Series",
            height=620, margin=dict(l=40, r=20, t=60, b=40),
            legend=dict(orientation="h", y=1.08, x=0),
            hovermode="x unified",
            template="plotly_white",
        )
        path = self.plot_dir / f"{_slug(equipment_id or 'plot')}.html"
        fig.write_html(str(path), include_plotlyjs="cdn")
        return str(path)

    def _fallback_plot(self, data, equipment_id):
        path = self.plot_dir / f"{_slug(equipment_id or 'plot')}.txt"
        n_alerts = (int(data["is_alert"].sum())
                    if "is_alert" in data.columns else 0)
        path.write_text(
            f"{equipment_id}\nrows: {len(data)}  alerts: {n_alerts}\n",
            encoding="utf-8")
        return str(path)

    # ---- dashboard index ---------------------------------------------

    def create_dashboard(self, scores_df: pd.DataFrame,
                         alerts: List[Dict],
                         threshold: float) -> str:
        plot_links: Dict[str, str] = {}
        if not scores_df.empty and "equipment_id" in scores_df.columns:
            for eq_id, grp in scores_df.groupby("equipment_id"):
                if "is_alert" in grp.columns and not grp["is_alert"].any():
                    continue
                try:
                    path = self.create_time_series_plot(
                        grp, threshold=threshold,
                        equipment_id=str(eq_id))
                    rel = Path(path).relative_to(self.output_dir).as_posix()
                    plot_links[str(eq_id)] = rel
                except Exception:
                    continue

        n_rows = len(scores_df)
        n_alerts = len(alerts)
        n_eq_total = (scores_df["equipment_id"].nunique()
                      if not scores_df.empty
                      and "equipment_id" in scores_df.columns else 0)
        n_eq_with_alerts = len(plot_links)
        alert_rate = 100 * n_alerts / n_rows if n_rows else 0.0
        if not scores_df.empty and "timestamp" in scores_df.columns:
            ts = pd.to_datetime(scores_df["timestamp"], errors="coerce",
                                format="mixed")
            d_min, d_max = ts.min(), ts.max()
            date_range = (f"{d_min:%Y-%m-%d %H:%M} → {d_max:%Y-%m-%d %H:%M}"
                          if pd.notna(d_min) and pd.notna(d_max) else "")
        else:
            date_range = ""

        html = [self._header(n_rows, n_alerts, alert_rate, n_eq_total,
                             n_eq_with_alerts, threshold, date_range)]
        html.append(self._alert_table(alerts, plot_links))
        html.append(self._equipment_table(plot_links, alerts))
        html.append("</body></html>")
        path = self.output_dir / "dashboard.html"
        path.write_text("\n".join(html), encoding="utf-8")
        return str(path)

    def _header(self, n_rows, n_alerts, alert_rate, n_eq_total,
                n_eq_with_alerts, threshold, date_range) -> str:
        warn_cls = "warn" if n_alerts else ""
        return f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8" />
<title>HVAC Anomaly Dashboard</title>
<style>
 body{{font-family:-apple-system,"Helvetica Neue",sans-serif;margin:24px;
       color:#2c3e50;background:#f9fafb;}}
 h1{{margin:0 0 4px 0;}} .sub{{color:#7f8c8d;margin-bottom:24px;}}
 .cards{{display:grid;grid-template-columns:repeat(auto-fit,minmax(180px,1fr));
         gap:12px;margin-bottom:24px;}}
 .card{{background:#fff;border-radius:8px;padding:16px;
        box-shadow:0 1px 3px rgba(0,0,0,.06);}}
 .card .v{{font-size:28px;font-weight:600;}}
 .card .l{{color:#7f8c8d;font-size:12px;text-transform:uppercase;
          letter-spacing:.04em;}}
 .card.warn .v{{color:#e74c3c;}}
 table{{border-collapse:collapse;width:100%;background:#fff;border-radius:8px;
        overflow:hidden;box-shadow:0 1px 3px rgba(0,0,0,.06);margin-bottom:24px;}}
 th,td{{padding:8px 12px;text-align:left;border-bottom:1px solid #ecf0f1;}}
 th{{background:#f3f4f6;font-size:12px;text-transform:uppercase;
     letter-spacing:.04em;color:#7f8c8d;}}
 tr:hover td{{background:#f9fafb;}}
 a{{color:#3498db;text-decoration:none;}} a:hover{{text-decoration:underline;}}
 .pill{{display:inline-block;padding:2px 8px;border-radius:12px;
        font-size:12px;font-weight:500;}}
 .pill.anomaly{{background:#fadbd8;color:#c0392b;}}
 .pill.none{{background:#ecf0f1;color:#566573;}}
 .pill.high{{background:#fadbd8;color:#c0392b;}}
 .pill.medium{{background:#fdebd0;color:#b9770e;}}
 .pill.low{{background:#d5f5e3;color:#1e8449;}}
 h2{{margin-top:32px;}} .scroll{{max-height:480px;overflow-y:auto;}}
</style></head><body>
<h1>HVAC Anomaly Dashboard</h1>
<div class="sub">{date_range} &nbsp;•&nbsp; threshold {threshold:.3f}</div>
<div class="cards">
 <div class="card"><div class="l">Rows scanned</div><div class="v">{n_rows:,}</div></div>
 <div class="card {warn_cls}"><div class="l">Anomalies</div><div class="v">{n_alerts:,}</div></div>
 <div class="card"><div class="l">Anomaly rate</div><div class="v">{alert_rate:.2f}%</div></div>
 <div class="card"><div class="l">Sensors</div><div class="v">{n_eq_total:,}</div></div>
 <div class="card"><div class="l">Sensors w/ anomalies</div><div class="v">{n_eq_with_alerts:,}</div></div>
</div>"""

    def _alert_table(self, alerts, plot_links) -> str:
        if not alerts:
            return "<h2>Anomalies</h2><p>No anomalies for this period.</p>"
        srt = sorted(alerts, key=lambda a: -float(a.get("confidence_score", 0)))
        rows = []
        for i, a in enumerate(srt):
            eq = str(a.get("equipment_id", ""))
            sev = a.get("severity_level", "medium")
            score = float(a.get("confidence_score", 0))
            ts = a.get("timestamp", "")
            link = plot_links.get(eq)
            eq_cell = (f'<a href="{link}">{eq}</a>' if link
                       else f"{eq} <span style='color:#aaa'>(no plot)</span>")
            rows.append(
                f"<tr><td>{i+1}</td><td>{ts}</td><td>{eq_cell}</td>"
                f"<td><span class='pill anomaly'>anomaly</span></td>"
                f"<td>{score:.3f}</td>"
                f"<td><span class='pill {sev}'>{sev}</span></td></tr>"
            )
        more = (f'<p style="color:#7f8c8d">Showing first 2,000 of {len(alerts):,}.</p>'
                if len(alerts) > 2000 else "")
        return (f"<h2>Anomalies ({len(alerts):,})</h2><div class='scroll'>"
                f"<table><thead><tr><th>#</th><th>Timestamp</th>"
                f"<th>Equipment / sensor</th><th>Class</th><th>Score</th>"
                f"<th>Severity</th></tr></thead>"
                f"<tbody>{''.join(rows[:2000])}</tbody></table></div>{more}")

    def _equipment_table(self, plot_links, alerts) -> str:
        if not plot_links:
            return ""
        per_eq: Dict[str, int] = {}
        for a in alerts:
            eq = str(a.get("equipment_id", ""))
            per_eq[eq] = per_eq.get(eq, 0) + 1
        rows = []
        for eq, link in sorted(plot_links.items(),
                               key=lambda kv: -per_eq.get(kv[0], 0)):
            rows.append(
                f'<tr><td><a href="{link}">{eq}</a></td>'
                f'<td>{per_eq.get(eq, 0)}</td></tr>'
            )
        return (f"<h2>Equipment with anomalies ({len(plot_links):,})</h2>"
                f"<div class='scroll'><table><thead>"
                f"<tr><th>Equipment / sensor</th><th>Anomalies</th></tr></thead>"
                f"<tbody>{''.join(rows[:2000])}</tbody></table></div>")

    # ---- compat -------------------------------------------------------

    def create_hierarchical_view(self, system_data, equipment_data) -> str:
        path = self.output_dir / "hierarchy.html"
        lines = ["<html><body><h1>Hierarchical View</h1><ul>"]
        for sys_id, eqs in system_data.items():
            lines.append(f"<li>{sys_id}<ul>")
            for eq in eqs:
                lines.append(f"<li>{eq}</li>")
            lines.append("</ul></li>")
        lines.append("</ul></body></html>")
        path.write_text("\n".join(lines), encoding="utf-8")
        return str(path)

    def update_visualization(self, new_data, new_anomalies) -> str:
        return self.create_dashboard(pd.DataFrame(), [], threshold=0.95)
