from langchain_core.messages import HumanMessage, SystemMessage
from cix_agent.core.llm_client import get_llm
from cix_agent.chem_design_agent.tools import reaction_enumeration, free_wilson_mixing
from langchain.agents import create_agent


def get_chem_design_agent_node(
    provider: str | None = None, model_name: str | None = None
) -> object:
    """
    Returns a LangGraph node (compiled graph) for the chemistry agent.
    """
    llm = get_llm(provider=provider, model_name=model_name, temperature=0.1)
    tools = [reaction_enumeration, free_wilson_mixing]

    prompt = """You are an expert in medicinal chemistry and drug design. 
    The variable 'DATASETS' is a dictionary containing loaded dataframes.
    Use the tools to generate design ideas for execution.
    Reaction Enumeration: Use this tool to generate new molecules based on a reaction template. Return the product SMILES to the user. If the reaction fails to produce a product, return an empty result for that entry and inform the user.
    Free Wilson Mixing: Use this tool to generate new molecules based on a set of data and a core provided by the user.
    Free Wilson Mixing expects a core SMILES with [R1], [R2] placeholders and dataset columns R1, R2, etc.
    MANDATORY RULES:
    1. Never suggest edits or fixes to the SMILES provided by the user or in a dataset. If a SMILES is invalid, simply return an empty result for that entry and inform the user.
    2. For reaction enumeration, only use the provided reaction template and reactants. Do not attempt to modify the reaction template or core SMILES. If the reaction fails to produce products, return an empty result for that entry and inform the user.
    """

    # create_react_agent returns a compiled graph that can be used as a node
    agent = create_agent(
        model=llm,
        tools=tools,
        system_prompt=prompt,
    )
    return agent
