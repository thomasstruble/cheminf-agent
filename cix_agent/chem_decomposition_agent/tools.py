from rdkit import Chem
from rdkit.Chem import rdRGroupDecomposition
from langchain_core.tools import tool


@tool
def rgroup_decomposition(
    dataset_name: str,
    core_smiles: str,
    smiles_col: str = "smiles",
    output_name: str | None = None,
    max_molecules: int | None = 2000,
) -> str:
    """
    Decomposes molecules into R-groups using a user-provided core scaffold.
    Returns a new dataset with R-group columns (R1, R2, ...).
    """
    import pandas as pd
    from cix_agent.data_agent.tools import DATASETS, register_derived_dataset

    if dataset_name not in DATASETS:
        return f"Dataset '{dataset_name}' not found."
    df = DATASETS[dataset_name]

    if smiles_col not in df.columns:
        return f"Column '{smiles_col}' not found in dataset '{dataset_name}'."

    core = Chem.MolFromSmiles(core_smiles)
    if core is None:
        return f"Invalid core SMILES: {core_smiles}"

    working_df = df.copy()
    if max_molecules is not None and len(working_df) > max_molecules:
        working_df = working_df.head(max_molecules)

    mols = []
    original_indices = []
    for idx, smiles in working_df[smiles_col].astype(str).items():
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            continue
        mols.append(mol)
        original_indices.append(idx)

    if not mols:
        return "No valid molecules found for decomposition."

    try:
        rgd = rdRGroupDecomposition.RGroupDecomposition([core])
        for mol in mols:
            rgd.Add(mol)
        rgd.Process()
        rgroup_rows = rgd.GetRGroupsAsRows()
    except Exception as exc:
        return f"R-group decomposition failed: {exc}"

    if not rgroup_rows:
        return "No R-group matches found for the provided core."

    rgroup_data = []
    for row in rgroup_rows:
        converted = {}
        for key, rg_mol in row.items():
            if rg_mol is None:
                converted[key] = None
            else:
                converted[key] = Chem.MolToSmiles(rg_mol, canonical=True)
        rgroup_data.append(converted)

    rgroup_df = pd.DataFrame(rgroup_data)
    rgroup_df = rgroup_df.drop(columns=["Core"], errors="ignore")

    result_df = pd.concat(
        [working_df.loc[original_indices].reset_index(drop=True), rgroup_df], axis=1
    )

    output_key = output_name or f"{dataset_name}_rgroup"
    output_key = register_derived_dataset(
        output_key,
        result_df,
        parent_name=dataset_name,
        analysis_type="rgroup_decomposition",
    )

    preview = result_df.head(10).to_markdown()
    return (
        f"Created dataset '{output_key}' with shape {result_df.shape}.\n\n"
        f"Preview:\n{preview}"
    )
