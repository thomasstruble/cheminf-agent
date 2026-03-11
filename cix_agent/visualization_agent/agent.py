from cix_agent.core.llm_client import get_llm
from cix_agent.visualization_agent.tools import (
    create_dataset_report,
    create_scatter_report,
    create_molecule_card_report,
    create_distribution_report,
)
from langchain.agents import create_agent


def get_visualization_agent_node(
    provider: str | None = None, model_name: str | None = None
) -> object:
    """
    Returns a LangGraph node for visualization/report generation.
    """
    llm = get_llm(provider=provider, model_name=model_name, temperature=0.1)
    tools = [
        create_dataset_report,
        create_scatter_report,
        create_molecule_card_report,
        create_distribution_report,
    ]

    prompt = """You are a visualization agent.
    You create reports with interactive Plotly charts and molecule cards that will be used in a Streamlit UI.
    Use create_dataset_report for dataset overview and distributions.
    Use create_scatter_report for 2D scatter plots.
    Use create_molecule_card_report to render RDKit SVG cards with data fields.
    Use create_distribution_report for distribution plots.
    If dataset_name is omitted, tools use the default user-provided primary dataset.
    Derived datasets from prior analysis (for example SAR/activity cliff outputs) are available in DATASETS and can be used when explicitly requested.
    Always pass message_id (from the AI response id) to tools that support it, so plots can render inline in the UI.
    Always return the report path to the user, and include a brief summary of what was generated.
    If the dataset is not loaded, ask the user to load it or route them to the data agent.
    """

    agent = create_agent(
        model=llm,
        tools=tools,
        system_prompt=prompt,
    )
    return agent
