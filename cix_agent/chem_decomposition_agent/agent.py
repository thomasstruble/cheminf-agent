from cix_agent.core.llm_client import get_llm
from cix_agent.chem_decomposition_agent.tools import rgroup_decomposition
from langchain.agents import create_agent


def get_chem_decomposition_agent_node(
    provider: str | None = None, model_name: str | None = None
) -> object:
    """
    Returns a LangGraph node (compiled graph) for the decomposition agent.
    """
    llm = get_llm(provider=provider, model_name=model_name, temperature=0.1)
    tools = [rgroup_decomposition]

    prompt = """You are an expert in medicinal chemistry and R-group analysis.
    The variable 'DATASETS' is a dictionary containing loaded dataframes.
    Use rgroup_decomposition to decompose dataset molecules based on a user-provided core scaffold.
    Always infer the correct SMILES column name (examples: smiles, canonical_smiles, standard_smiles).
    If the core is invalid or molecules do not match the core, return a clear explanation.
    """

    agent = create_agent(
        model=llm,
        tools=tools,
        system_prompt=prompt,
    )
    return agent
