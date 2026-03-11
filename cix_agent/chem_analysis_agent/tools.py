from rdkit import Chem, DataStructs
from rdkit.Chem import Descriptors, AllChem
from rdkit.Chem.Scaffolds import MurckoScaffold
from langchain_core.tools import tool

DEFAULT_DESCRIPTOR_NAMES = [
    "MolWt",
    "MolLogP",
    "TPSA",
    "NumHDonors",
    "NumHAcceptors",
    "NumRotatableBonds",
    "RingCount",
    "HeavyAtomCount",
]


def _get_descriptor_functions(
    descriptor_names: list[str] | None,
) -> list[tuple[str, callable]]:
    desc_map = dict(Descriptors._descList)
    names = descriptor_names or DEFAULT_DESCRIPTOR_NAMES
    missing = [name for name in names if name not in desc_map]
    if missing:
        raise ValueError(f"Unknown descriptor names: {missing}")
    return [(name, desc_map[name]) for name in names]


def _get_dataset(name: str | None):
    from cix_agent.data_agent.tools import DATASETS, get_default_primary_dataset_name

    resolved_name = name or get_default_primary_dataset_name()
    if not resolved_name:
        return None, None, "No dataset is loaded yet. Please load a dataset first."
    if resolved_name not in DATASETS:
        return None, None, f"Dataset '{resolved_name}' not found."
    return DATASETS[resolved_name], resolved_name, None


def _auto_output_name(base_name: str) -> str:
    from cix_agent.data_agent.tools import DATASETS

    if base_name not in DATASETS:
        return base_name

    suffix = 1
    while f"{base_name}_{suffix}" in DATASETS:
        suffix += 1
    return f"{base_name}_{suffix}"


def _store_derived_dataset(
    df,
    source_dataset_name: str,
    default_suffix: str,
    output_name: str | None = None,
    analysis_type: str | None = None,
) -> str:
    from cix_agent.data_agent.tools import register_derived_dataset

    output_key = output_name or _auto_output_name(f"{source_dataset_name}_{default_suffix}")
    return register_derived_dataset(
        output_key,
        df,
        parent_name=source_dataset_name,
        analysis_type=analysis_type,
    )


@tool
def validate_smiles(smiles: str) -> str:
    """
    Validates a SMILES string and returns the canonical SMILES.
    Returns "Invalid SMILES" if the string is not a valid molecule.
    """
    mol = Chem.MolFromSmiles(smiles)
    if mol:
        return Chem.MolToSmiles(mol, canonical=True)
    return "Invalid SMILES"


@tool
def bulk_validate_smiles(name: str | None = None, smiles_col: str = "smiles") -> str:
    """
    Validates a list of SMILES strings in a dataframe column.
    The smiles column name shold be inferred from loading the dataset.
    """
    df, resolved_name, error = _get_dataset(name)
    if error:
        return error
    if smiles_col not in df.columns:
        return f"Column '{smiles_col}' not found in dataset '{resolved_name}'."
    df["valid_smiles"] = df[smiles_col].apply(
        lambda x: Chem.MolFromSmiles(x) is not None
    )
    counts = df["valid_smiles"].value_counts().to_markdown()
    return f"Validated SMILES in dataset '{resolved_name}'.\n\n{counts}"


@tool
def calculate_descriptors(smiles: str) -> dict:
    """
    Calculates molecular descriptors (MW, LogP, TPSA) for a given SMILES.
    """
    mol = Chem.MolFromSmiles(smiles)
    if not mol:
        return {"error": "Invalid SMILES"}

    return {
        "MolecularWeight": Descriptors.MolWt(mol),
        "LogP": Descriptors.MolLogP(mol),
        "TPSA": Descriptors.TPSA(mol),
        "NumHDonors": Descriptors.NumHDonors(mol),
        "NumHAcceptors": Descriptors.NumHAcceptors(mol),
    }


@tool
def substructure_search(target_smiles: str, query_smarts: str) -> bool:
    """
    Checks if a target molecule contains a substructure defined by a SMARTS pattern.
    """
    mol = Chem.MolFromSmiles(target_smiles)
    query = Chem.MolFromSmarts(query_smarts)

    if not mol:
        return False  # Or raise error
    if not query:
        return False  # Or raise error (invalid SMARTS)

    return mol.HasSubstructMatch(query)


@tool
def calculate_dataset_descriptors(
    dataset_name: str | None = None,
    smiles_col: str = "smiles",
    descriptor_names: list[str] | None = None,
    output_name: str | None = None,
    drop_invalid: bool = True,
    max_molecules: int | None = 5000,
) -> str:
    """
    Calculates RDKit descriptors for a dataset and stores a new dataset.
    Returns a summary and a preview table.
    """
    import pandas as pd

    df, resolved_name, error = _get_dataset(dataset_name)
    if error:
        return error

    if smiles_col not in df.columns:
        return f"Column '{smiles_col}' not found in dataset '{resolved_name}'."

    working_df = df.copy()
    if max_molecules is not None and len(working_df) > max_molecules:
        working_df = working_df.head(max_molecules)

    try:
        descriptor_funcs = _get_descriptor_functions(descriptor_names)
    except ValueError as exc:
        return str(exc)

    rows = []
    valid_mask = []
    for smiles in working_df[smiles_col].astype(str):
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            valid_mask.append(False)
            rows.append({name: None for name, _ in descriptor_funcs})
            continue
        valid_mask.append(True)
        rows.append({name: func(mol) for name, func in descriptor_funcs})

    desc_df = pd.DataFrame(rows, index=working_df.index)
    if drop_invalid:
        working_df = working_df[valid_mask]
        desc_df = desc_df[valid_mask]

    result_df = pd.concat(
        [working_df.reset_index(drop=True), desc_df.reset_index(drop=True)], axis=1
    )
    output_key = _store_derived_dataset(
        result_df,
        source_dataset_name=resolved_name,
        default_suffix="descriptors",
        output_name=output_name,
        analysis_type="descriptor_calculation",
    )

    preview = result_df.head(10).to_markdown()
    return (
        f"Created dataset '{output_key}' with shape {result_df.shape}. "
        f"Descriptors: {[name for name, _ in descriptor_funcs]}.\n\n"
        f"Preview:\n{preview}"
    )


@tool
def scaffold_sar_summary(
    dataset_name: str | None = None,
    smiles_col: str = "smiles",
    activity_col: str | None = None,
    top_n: int = 15,
    output_name: str | None = None,
    store_dataset: bool = True,
) -> str:
    """
    Summarizes SAR by Bemis-Murcko scaffold. Works for numeric or categorical activity.
    """
    import pandas as pd

    df, resolved_name, error = _get_dataset(dataset_name)
    if error:
        return error
    if smiles_col not in df.columns:
        return f"Column '{smiles_col}' not found in dataset '{resolved_name}'."

    working_df = df.copy()
    mols = [Chem.MolFromSmiles(s) for s in working_df[smiles_col].astype(str)]
    working_df["_valid"] = [m is not None for m in mols]
    working_df = working_df[working_df["_valid"]].copy()
    mols = [m for m in mols if m is not None]
    if not mols:
        return "No valid molecules found in dataset."

    scaffolds = [
        Chem.MolToSmiles(MurckoScaffold.GetScaffoldForMol(m), canonical=True)
        for m in mols
    ]
    working_df["scaffold"] = scaffolds

    if not activity_col:
        summary_df = (
            working_df["scaffold"]
            .value_counts()
            .head(top_n)
            .rename_axis("scaffold")
            .reset_index(name="count")
        )
        if not store_dataset:
            return summary_df.to_markdown(index=False)

        output_key = _store_derived_dataset(
            summary_df,
            source_dataset_name=resolved_name,
            default_suffix="sar_summary",
            output_name=output_name,
            analysis_type="sar_summary",
        )
        return (
            f"Created dataset '{output_key}' with shape {summary_df.shape}.\n\n"
            f"Preview:\n{summary_df.head(top_n).to_markdown(index=False)}"
        )

    if activity_col not in working_df.columns:
        return f"Column '{activity_col}' not found in dataset '{resolved_name}'."

    activity_series = working_df[activity_col]
    if pd.api.types.is_numeric_dtype(activity_series):
        summary_df = (
            working_df.groupby("scaffold")[activity_col]
            .agg(["count", "mean", "median", "std", "min", "max"])
            .sort_values("mean", ascending=False)
            .head(top_n)
            .reset_index()
        )
    else:
        summary_df = (
            working_df.groupby(["scaffold", activity_col]).size().unstack(fill_value=0)
        )
        summary_df["total"] = summary_df.sum(axis=1)
        summary_df = summary_df.sort_values("total", ascending=False).head(top_n).reset_index()

    if not store_dataset:
        return summary_df.to_markdown(index=False)

    output_key = _store_derived_dataset(
        summary_df,
        source_dataset_name=resolved_name,
        default_suffix="sar_summary",
        output_name=output_name,
        analysis_type="sar_summary",
    )
    return (
        f"Created dataset '{output_key}' with shape {summary_df.shape}.\n\n"
        f"Preview:\n{summary_df.head(top_n).to_markdown(index=False)}"
    )


@tool
def activity_cliff_analysis(
    dataset_name: str | None = None,
    smiles_col: str = "smiles",
    activity_col: str = "activity",
    similarity_threshold: float = 0.85,
    activity_delta: float = 1.0,
    max_molecules: int = 200,
    top_n: int = 20,
    output_name: str | None = None,
    store_dataset: bool = True,
) -> str:
    """
    Identifies activity cliffs using Morgan fingerprints and Tanimoto similarity.
    """
    import pandas as pd

    df, resolved_name, error = _get_dataset(dataset_name)
    if error:
        return error
    if smiles_col not in df.columns:
        return f"Column '{smiles_col}' not found in dataset '{resolved_name}'."
    if activity_col not in df.columns:
        return f"Column '{activity_col}' not found in dataset '{resolved_name}'."

    working_df = df[[smiles_col, activity_col]].copy()
    working_df = working_df.dropna(subset=[smiles_col, activity_col])
    working_df[activity_col] = pd.to_numeric(working_df[activity_col], errors="coerce")
    working_df = working_df.dropna(subset=[activity_col])

    if working_df.empty:
        return "No valid numeric activity data found."

    if len(working_df) > max_molecules:
        working_df = working_df.head(max_molecules)

    mols = [Chem.MolFromSmiles(s) for s in working_df[smiles_col].astype(str)]
    valid_rows = []
    valid_mols = []
    for idx, mol in enumerate(mols):
        if mol is not None:
            valid_rows.append(idx)
            valid_mols.append(mol)

    if len(valid_mols) < 2:
        return "Not enough valid molecules for activity cliff analysis."

    subset_df = working_df.iloc[valid_rows].reset_index(drop=True)
    fps = [AllChem.GetMorganFingerprintAsBitVect(m, 2, nBits=2048) for m in valid_mols]

    cliffs = []
    for i in range(len(fps)):
        sims = DataStructs.BulkTanimotoSimilarity(fps[i], fps[i + 1 :])
        for j, sim in enumerate(sims, start=i + 1):
            if sim < similarity_threshold:
                continue
            act_i = float(subset_df.loc[i, activity_col])
            act_j = float(subset_df.loc[j, activity_col])
            delta = abs(act_i - act_j)
            if delta >= activity_delta:
                cliffs.append(
                    {
                        "idx1": i,
                        "idx2": j,
                        "smiles1": subset_df.loc[i, smiles_col],
                        "smiles2": subset_df.loc[j, smiles_col],
                        "activity1": act_i,
                        "activity2": act_j,
                        "delta": delta,
                        "similarity": sim,
                    }
                )

    if not cliffs:
        return "No activity cliffs found with current thresholds."

    cliff_df = pd.DataFrame(cliffs)
    cliff_df = cliff_df.sort_values(["delta", "similarity"], ascending=False).head(
        top_n
    )
    if not store_dataset:
        return cliff_df.to_markdown(index=False)

    output_key = _store_derived_dataset(
        cliff_df,
        source_dataset_name=resolved_name,
        default_suffix="activity_cliffs",
        output_name=output_name,
        analysis_type="activity_cliff_analysis",
    )
    return (
        f"Created dataset '{output_key}' with shape {cliff_df.shape}.\n\n"
        f"Preview:\n{cliff_df.head(top_n).to_markdown(index=False)}"
    )


@tool
def substructure_search_dataset(
    query_smarts: str,
    dataset_name: str | None = None,
    smiles_col: str = "smiles",
    max_hits: int = 50,
) -> str:
    """
    Searches a dataset for molecules containing a SMARTS pattern.
    """
    df, resolved_name, error = _get_dataset(dataset_name)
    if error:
        return error
    if smiles_col not in df.columns:
        return f"Column '{smiles_col}' not found in dataset '{resolved_name}'."

    query = Chem.MolFromSmarts(query_smarts)
    if query is None:
        return "Invalid SMARTS pattern."

    hit_indices = []
    for idx, row in df.iterrows():
        mol = Chem.MolFromSmiles(str(row[smiles_col]))
        if mol is None:
            continue
        if mol.HasSubstructMatch(query):
            hit_indices.append(idx)
            if len(hit_indices) >= max_hits:
                break

    if not hit_indices:
        return "No substructure matches found."
    return df.loc[hit_indices].to_markdown()


@tool
def execute_rdkit_code(code: str) -> str:
    """
    Executes custom RDKit code using DATASETS and returns the result.
    Assign the final answer to a variable named `result` in your code.
    """
    from cix_agent.data_agent.tools import DATASETS

    local_vars = {
        "Chem": Chem,
        "AllChem": AllChem,
        "Descriptors": Descriptors,
        "DataStructs": DataStructs,
        "MurckoScaffold": MurckoScaffold,
        "DATASETS": DATASETS,
        "result": None,
    }
    try:
        exec(code, {}, local_vars)
        result = local_vars.get("result")
        if result is not None:
            return str(result)
        return "Code executed successfully (no 'result' variable returned)."
    except Exception as exc:
        return f"Error executing RDKit code: {exc}"
