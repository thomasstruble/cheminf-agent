import pandas as pd
from rdkit import Chem
from rdkit.Chem import rdChemReactions
from langchain_core.tools import tool


@tool
def reaction_enumeration(
    core_smiles: str, reaction_template: str, reactant_smiles: list[str]
) -> str:
    """
    Enumerates new molecules based on a reaction template.
    Required User Input: Core SMILES a reaction template in the form of a SMIRKS string, and a set of reactant SMILES.
    Example Reaction template: Amide Coupling = [C:1](=[O:2])[OH].[NH2:3][C,c:4]>>[C:1](=[O:2])[NH:3]
    """
    _df = pd.DataFrame(reactant_smiles, columns=["reactant_smiles"])
    _df["core_smiles"] = core_smiles
    _df["reaction_template"] = reaction_template

    core_mol = Chem.MolFromSmiles(core_smiles)
    if core_mol is None:
        return f"Invalid core SMILES: {core_smiles}"
    reaction = rdChemReactions.ReactionFromSmarts(reaction_template)
    if reaction is None:
        return f"Invalid reaction template: {reaction_template}"
    reactant_mols = [Chem.MolFromSmiles(smiles) for smiles in reactant_smiles]
    products = []
    for r in reactant_mols:
        if r is None:
            products.append(None)
            continue
        all_mols = (core_mol, r)
        prod = reaction.RunReactants(all_mols)
        if len(prod) > 0:
            products.append(Chem.MolToSmiles(prod[0][0]))
        elif len(prod) == 0:
            products.append(None)
    _df["products"] = products
    return _df.to_markdown()


@tool
def free_wilson_mixing(dataset_name: str, core_smiles: str) -> str:
    """
    Generates new molecules by substituting [R1], [R2], ... placeholders in a core.
    Expects dataset columns like R1, R2, etc. with SMILES for each substituent.
    """
    from cix_agent.data_agent.tools import DATASETS

    if dataset_name not in DATASETS:
        return f"Dataset '{dataset_name}' not found."

    df = DATASETS[dataset_name]
    core_mol = Chem.MolFromSmiles(core_smiles)
    if core_mol is None:
        return f"Invalid core SMILES: {core_smiles}"
    if "[R" not in core_smiles:
        return "Core must include [R1], [R2], ... placeholders for substitution."

    substituent_cols = []
    for col in df.columns:
        col_lower = col.lower()
        if col_lower.startswith("r") and col_lower[1:].isdigit():
            substituent_cols.append(col)
    substituent_cols = sorted(substituent_cols, key=lambda c: int(c[1:]))
    if not substituent_cols:
        return "No R-group columns found (expected columns like R1, R2, ...)."

    substituents = []
    for col in substituent_cols:
        unique_vals = df[col].dropna().astype(str).unique().tolist()
        substituents.append((col, unique_vals))

    if any(len(vals) == 0 for _, vals in substituents):
        return "One or more R-group columns are empty."

    results = []
    import itertools

    for combo in itertools.product(*[vals for _, vals in substituents]):
        r_groups = list(combo)
        replaced = core_smiles
        for idx, r_smiles in enumerate(r_groups, start=1):
            placeholder = f"[R{idx}]"
            if placeholder in replaced:
                replaced = replaced.replace(placeholder, r_smiles)
        mol = Chem.MolFromSmiles(replaced)
        if mol is None:
            results.append(None)
        else:
            results.append(Chem.MolToSmiles(mol, canonical=True))

    if not results:
        return "No enumerated products generated."

    output_df = pd.DataFrame(results, columns=["product_smiles"])
    output_df = output_df.dropna(subset=["product_smiles"])
    if output_df.empty:
        return "No valid enumerated products generated."
    return output_df.to_markdown()
