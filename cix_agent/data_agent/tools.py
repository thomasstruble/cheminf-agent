import io
import matplotlib.pyplot as plt
import pandas as pd
import polars as pl
from langchain_core.tools import tool

# Global state for simplicity in this MVP
DATASETS: dict[str, pd.DataFrame] = {}
DATASET_METADATA: dict[str, dict[str, str | None]] = {}
_PRIMARY_DATASET_ORDER: list[str] = []


def _set_primary_default(name: str) -> None:
    if name in _PRIMARY_DATASET_ORDER:
        _PRIMARY_DATASET_ORDER.remove(name)
    _PRIMARY_DATASET_ORDER.append(name)


def register_primary_dataset(
    name: str, df: pd.DataFrame, source_path: str | None = None
) -> str:
    DATASETS[name] = df
    DATASET_METADATA[name] = {
        "dataset_type": "primary",
        "parent_name": None,
        "analysis_type": None,
        "source_path": source_path,
    }
    _set_primary_default(name)
    return name


def register_derived_dataset(
    name: str,
    df: pd.DataFrame,
    parent_name: str | None = None,
    analysis_type: str | None = None,
) -> str:
    DATASETS[name] = df
    DATASET_METADATA[name] = {
        "dataset_type": "derived",
        "parent_name": parent_name,
        "analysis_type": analysis_type,
        "source_path": None,
    }
    return name


def get_default_primary_dataset_name() -> str | None:
    for name in reversed(_PRIMARY_DATASET_ORDER):
        if name in DATASETS:
            return name
    return None


def get_default_dataset_name() -> str | None:
    default_primary = get_default_primary_dataset_name()
    if default_primary:
        return default_primary
    if DATASETS:
        return next(iter(DATASETS))
    return None

@tool
def load_csv(filepath: str, name: str) -> str:
    """
    Loads a CSV file into a Pandas DataFrame.
    """
    try:
        df = pd.read_csv(filepath)
        register_primary_dataset(name, df, source_path=filepath)
        return (
            f"Successfully loaded {filepath} as '{name}' with shape {df.shape}. "
            f"Default dataset is now '{name}'."
        )
    except Exception as e:
        return f"Error loading CSV: {str(e)}"

@tool
def execute_pandas_code(code: str) -> str:
    """
    Executes Python code to manipulate dataframes.
    The code has access to the 'pd', 'pl', and 'DATASETS' variables.
    The code should print the result or assign it to a variable named 'result' to return it.
    """
    # Simple exec wrapper. In production, this needs sandboxing!
    local_vars = {"pd": pd, "pl": pl, "DATASETS": DATASETS, "result": None, "plt": plt}
    
    try:
        exec(code, {}, local_vars)
        result = local_vars.get("result")
        
        # If the code produced a plot (e.g. plt.show() was called or just setup),
        # we can't easily capture the window in this text-based tool return.
        # Ideally we'd save it to a file.
        
        if result is not None:
            return str(result)
        return "Code executed successfully (no 'result' variable returned)."
    except Exception as e:
        return f"Error executing code: {str(e)}"

@tool
def inspect_dataset(name: str) -> str:
    """
    Returns the head and info of a loaded dataset.
    """
    if name not in DATASETS:
        return f"Dataset '{name}' not found."
    df = DATASETS[name]
    buf = io.StringIO()
    df.info(buf=buf)
    return f"HEAD:\n{df.head().to_markdown()}\n\nINFO:\n{buf.getvalue()}"

@tool
def get_data_stats(name: str) -> str:
    """
    Returns the statistics of a loaded dataset.
    """
    if name not in DATASETS:
        return f"Dataset '{name}' not found."
    df = DATASETS[name]
    return df.describe().to_markdown()
