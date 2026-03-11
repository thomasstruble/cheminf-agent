from langchain_core.messages import HumanMessage, SystemMessage
from cix_agent.core.llm_client import get_llm
from cix_agent.chem_analysis_agent.tools import (
    validate_smiles,
    bulk_validate_smiles,
    calculate_descriptors,
    substructure_search,
    calculate_dataset_descriptors,
    scaffold_sar_summary,
    activity_cliff_analysis,
    substructure_search_dataset,
    execute_rdkit_code,
)
from cix_agent.data_agent.tools import execute_pandas_code
from langchain.agents import create_agent


def get_chem_analysis_agent_node(
    provider: str | None = None, model_name: str | None = None
) -> object:
    """
    Returns a LangGraph node (compiled graph) for the chemistry agent.
    """
    llm = get_llm(provider=provider, model_name=model_name, temperature=0.1)
    tools = [
        validate_smiles,
        bulk_validate_smiles,
        calculate_descriptors,
        substructure_search,
        calculate_dataset_descriptors,
        scaffold_sar_summary,
        activity_cliff_analysis,
        substructure_search_dataset,
        execute_pandas_code,
        execute_rdkit_code,
    ]

    prompt = """You are an expert computational chemist. Use the available tools to answer questions about molecules.
    The variable 'DATASETS' is a dictionary containing loaded dataframes.
    User-provided datasets are primary/default datasets. Derived datasets created by tools are available by name and can be used in follow-up steps when explicitly needed.
    When validating smiles be sure to infer the correct column and pass that name to the function examples: smiles, standard_smiles, canonical_smiles, etc.
    Always validate SMILES before calculating properties.
    If asked to search for a substructure, use the substructure_search tool.
    Use scaffold_sar_summary for SAR-style scaffold summaries and activity_cliff_analysis for activity cliffs. These tools can persist derived datasets for downstream tools.
    For requests like "top N most common scaffolds", call scaffold_sar_summary with activity_col omitted/None and top_n set from the request.
    Use execute_pandas_code if you need lightweight dataframe post-processing on DATASETS (for example sorting/filtering an existing derived table).
    Use calculate_dataset_descriptors to add RDKit descriptors to a dataset.
    For generic requests without a dataset name, use the default primary dataset.
    Use execute_rdkit_code for custom RDKit workflows that are not covered by tools.
    If you don't have a tool for something (like 3D conformer generation), explain that you cannot do it yet.
    """

    # create_agent returns a compiled graph that can be used as a node
    agent = create_agent(
        model=llm,
        tools=tools,
        system_prompt=prompt,
    )
    return agent
