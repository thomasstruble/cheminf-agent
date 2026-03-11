from __future__ import annotations

from datetime import datetime
from html import escape
from pathlib import Path
from typing import Iterable

import json
import uuid
import pandas as pd
import plotly.express as px
from langchain_core.tools import tool
from langgraph.prebuilt import InjectedState
from typing_extensions import Annotated
from rdkit import Chem
from rdkit.Chem.Draw import rdMolDraw2D

from cix_agent.data_agent.tools import DATASETS, get_default_primary_dataset_name

# Module-level thread_id — set by call_visualization_agent before invoking the sub-agent.
# This is the only reliable way to pass the session ID into tools since
# LangChain does NOT auto-inject RunnableConfig into @tool functions.
_CURRENT_THREAD_ID: str = "default"


def set_current_thread_id(thread_id: str) -> None:
    global _CURRENT_THREAD_ID
    _CURRENT_THREAD_ID = thread_id


def _default_report_path(prefix: str) -> str:
    timestamp = datetime.utcnow().strftime("%Y%m%d_%H%M%S")
    short_id = uuid.uuid4().hex[:6]
    session_id = _CURRENT_THREAD_ID or "default"
    return f"sessions/{session_id}/{prefix}_{timestamp}_{short_id}.json"


def _ensure_parent(path: str) -> Path:
    report_path = Path(path)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    return report_path


def _to_html_table(df: pd.DataFrame, max_rows: int = 20) -> str:
    return df.head(max_rows).to_html(index=False, escape=True)


def _resolve_dataset_name(dataset_name: str | None) -> tuple[str | None, str | None]:
    resolved_name = dataset_name or get_default_primary_dataset_name()
    if not resolved_name:
        return None, "No dataset is loaded yet. Please load a dataset first."
    if resolved_name not in DATASETS:
        return None, f"Dataset '{resolved_name}' not found."
    return resolved_name, None


@tool
def create_dataset_report(
    dataset_name: str | None = None,
    output_path: str | None = None,
    title: str | None = None,
    task_summary: str | None = None,
    max_numeric: int = 6,
    max_categorical: int = 4,
    message_id: str | None = None,
    state: Annotated[dict, InjectedState()] | None = None,
) -> str:
    """
    Create an HTML report with dataset overview and Plotly visuals.
    Includes summary stats, head table, numeric distributions, and categorical counts.
    """
    resolved_name, error = _resolve_dataset_name(dataset_name)
    if error:
        return error

    df = DATASETS[resolved_name]
    report_title = title or f"Dataset report: {resolved_name}"
    output_path = output_path or _default_report_path("dataset_report")
    report_path = _ensure_parent(output_path)

    report_payload = {
        "type": "dataset_report",
        "title": report_title,
        "task_summary": task_summary,
        "tables": [],
        "figures": []
    }

    report_payload["tables"].append({
        "title": "Dataset Overview",
        "html": _to_html_table(pd.DataFrame({'column': df.columns, 'dtype': [str(t) for t in df.dtypes]}))
    })

    missing = df.isna().sum().reset_index()
    missing.columns = ["column", "missing"]
    report_payload["tables"].append({
        "title": "Missing Values",
        "html": _to_html_table(missing)
    })

    report_payload["tables"].append({
        "title": "Preview",
        "html": _to_html_table(df)
    })

    numeric_cols = [c for c in df.select_dtypes(include="number").columns][:max_numeric]
    for col in numeric_cols:
        fig = px.histogram(df, x=col, title=f"Distribution: {col}")
        report_payload["figures"].append(json.loads(fig.to_json()))

    cat_cols = [c for c in df.columns if df[c].dtype == "object"][:max_categorical]
    for col in cat_cols:
        counts = df[col].value_counts().head(20).reset_index()
        counts.columns = [col, "count"]
        fig = px.bar(counts, x=col, y="count", title=f"Top values: {col}")
        report_payload["figures"].append(json.loads(fig.to_json()))

    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report_payload, f)
        
    return f"Report written to {report_path} using dataset '{resolved_name}'."


@tool
def create_scatter_report(
    x: str,
    y: str,
    dataset_name: str | None = None,
    color: str | None = None,
    output_path: str | None = None,
    title: str | None = None,
    task_summary: str | None = None,
    message_id: str | None = None,
    state: Annotated[dict, InjectedState()] | None = None,
) -> str:
    """
    Create an HTML report with a Plotly scatter plot for two columns.
    """
    resolved_name, error = _resolve_dataset_name(dataset_name)
    if error:
        return error
    df = DATASETS[resolved_name]
    for col in [x, y] + ([color] if color else []):
        if col and col not in df.columns:
            return f"Column '{col}' not found in dataset '{resolved_name}'."

    report_title = title or f"Scatter report: {resolved_name}"
    output_path = output_path or _default_report_path("scatter_report")
    report_path = _ensure_parent(output_path)

    fig = px.scatter(df, x=x, y=y, color=color, title=f"{y} vs {x}")
    report_payload = {
        "type": "scatter_report",
        "title": report_title,
        "task_summary": task_summary,
        "figures": [json.loads(fig.to_json())]
    }
    
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report_payload, f)
        
    return f"Report written to {report_path} using dataset '{resolved_name}'."

@tool
def create_distribution_report(
    column: str,
    dataset_name: str | None = None,
    output_path: str | None = None,
    title: str | None = None,
    task_summary: str | None = None,
    message_id: str | None = None,
    state: Annotated[dict, InjectedState()] | None = None,
) -> str:
    """
    Create an HTML report with a Plotly distribution plot for a column.
    """
    resolved_name, error = _resolve_dataset_name(dataset_name)
    if error:
        return error
    df = DATASETS[resolved_name]
    if column not in df.columns:
        return f"Column '{column}' not found in dataset '{resolved_name}'."

    report_title = title or f"Distribution report: {resolved_name}"
    output_path = output_path or _default_report_path("distribution_report")
    report_path = _ensure_parent(output_path)

    fig = px.histogram(df, x=column, title=f"Distribution: {column}")
    report_payload = {
        "type": "distribution_report",
        "title": report_title,
        "task_summary": task_summary,
        "figures": [json.loads(fig.to_json())]
    }
    
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report_payload, f)
        
    return f"Report written to {report_path} using dataset '{resolved_name}'."

@tool
def create_molecule_card_report(
    smiles_column: str,
    dataset_name: str | None = None,
    data_columns: list[str] | None = None,
    output_path: str | None = None,
    title: str | None = None,
    max_rows: int = 20,
    task_summary: str | None = None,
    state: Annotated[dict, InjectedState()] | None = None,
) -> str:
    """
    Create an HTML report with molecule cards (RDKit SVG) and selected data fields.
    """
    resolved_name, error = _resolve_dataset_name(dataset_name)
    if error:
        return error
    df = DATASETS[resolved_name]
    if smiles_column not in df.columns:
        return f"Column '{smiles_column}' not found in dataset '{resolved_name}'."

    data_columns = data_columns or []
    for col in data_columns:
        if col not in df.columns:
            return f"Column '{col}' not found in dataset '{resolved_name}'."

    report_title = title or f"Molecule cards: {resolved_name}"
    output_path = output_path or _default_report_path("molecule_cards")
    report_path = _ensure_parent(output_path)

    cards = []
    row_count = 0
    valid_count = 0
    for _, row in df.head(max_rows).iterrows():
        row_count += 1
        smiles = str(row[smiles_column])
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            svg = '<div class="note">Invalid SMILES</div>'
        else:
            drawer = rdMolDraw2D.MolDraw2DSVG(300, 200)
            drawer.DrawMolecule(mol)
            drawer.FinishDrawing()
            svg = drawer.GetDrawingText()
            valid_count += 1

        meta_lines = [
            f'<span class="badge">{escape(smiles[:40])}</span>',
        ]
        for col in data_columns:
            meta_lines.append(
                f'<div class="meta"><strong>{escape(col)}:</strong> {escape(str(row[col]))}</div>'
            )

        cards.append(f'<div class="card">{svg}{"".join(meta_lines)}</div>')

    report_payload = {
        "type": "molecule_card_report",
        "title": report_title,
        "task_summary": task_summary,
        "cards": cards
    }

    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report_payload, f)
        
    return f"Report written to {report_path} using dataset '{resolved_name}'."
