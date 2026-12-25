"""Visualization Engine: interactive HTML dashboards + text fallback."""
from pathlib import Path
from typing import Dict

import pandas as pd


class VisualizationEngine:

    ANOMALY_COLORS = {
        "failure": "#e74c3c",
        "inefficiency": "#f39c12",
        "temporal": "#3498db",
        "silent": "#9b59b6",
    }

    def __init__(self, output_dir: str):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

    # ---- time-series plot ---------------------------------------------

    def create_time_series_plot(self, data: pd.DataFrame,
                                 anomalies: pd.DataFrame) -> str:
        try:
            import plotly.graph_objects as go
        except ImportError:
            return self._fallback_plot(data, anomalies)

        fig = go.Figure()
        if "timestamp" in data.columns and "value" in data.columns:
            fig.add_trace(go.Scatter(
                x=data["timestamp"], y=data["value"],
                mode="lines", name="value"))
        if not anomalies.empty and "timestamp" in anomalies.columns:
            type_col = (anomalies["anomaly_type"]
                        if "anomaly_type" in anomalies.columns
                        else pd.Series(["unknown"] * len(anomalies),
                                       index=anomalies.index))
            for a_type, group in anomalies.groupby(type_col):
                color = self.ANOMALY_COLORS.get(a_type, "#7f8c8d")
                y = (group["value"] if "value" in group.columns
                     else [0] * len(group))
                fig.add_trace(go.Scatter(
                    x=group["timestamp"], y=y,
                    mode="markers", name=str(a_type),
                    marker=dict(color=color, size=8)))
        path = self.output_dir / "time_series.html"
        fig.write_html(str(path))
        return str(path)

    def _fallback_plot(self, data: pd.DataFrame,
                       anomalies: pd.DataFrame) -> str:
        path = self.output_dir / "time_series.txt"
        path.write_text(
            f"Data points: {len(data)}, Anomalies: {len(anomalies)}\n",
            encoding="utf-8")
        return str(path)

    # ---- hierarchy view -----------------------------------------------

    def create_hierarchical_view(self, system_data: Dict,
                                  equipment_data: Dict) -> str:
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

    # ---- dashboard -----------------------------------------------------

    def create_dashboard(self, all_data: Dict,
                         all_anomalies: Dict) -> str:
        path = self.output_dir / "dashboard.html"
        parts = ["<html><body><h1>HVAC Anomaly Dashboard</h1>"]
        for eq, df in all_data.items():
            parts.append(f"<h2>{eq}</h2>")
            parts.append(f"<p>Records: {len(df)}</p>")
        parts.append("</body></html>")
        path.write_text("\n".join(parts), encoding="utf-8")
        return str(path)

    def update_visualization(self, new_data: pd.DataFrame,
                             new_anomalies: pd.DataFrame) -> str:
        return self.create_dashboard(
            {"new": new_data}, {"new": new_anomalies})
