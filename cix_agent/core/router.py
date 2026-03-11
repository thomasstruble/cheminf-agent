from typing import Literal
from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel, Field
from cix_agent.core.llm_client import get_llm


class RouteQuery(BaseModel):
    """Route a user query to the most relevant agent."""

    destination: Literal[
        "chem_analysis_agent",
        "chem_design_agent",
        "chem_decomposition_agent",
        "data_agent",
        "visualization_agent",
        "general_agent",
    ] = Field(
        ...,
        description=(
            "Given a user question choose to route it to chem_analysis_agent, "
            "chem_design_agent, chem_decomposition_agent, data_agent, visualization_agent, general_agent"
        ),
    )


def route_query(message: str, provider: str = None, model_name: str = None):
    """
    Classifies the user's intent into one of the specialized agents.
    """
    llm = get_llm(provider=provider, model_name=model_name, temperature=0.0)
    structured_llm_router = llm.with_structured_output(RouteQuery)

    system_prompt = """You are an expert at routing a user question to a specialized agent.
    The chem_analysis_agent is for tasks analysis of molecular datasets, SMILES, cheminformatics, molecular properties (MW, LogP) or calculations.
    The chem_design_agent is for tasks involving reaction enumeration, free wilson mixing, or other molecular design tasks where we will be creating virtual molecules.
    The chem_decomposition_agent is for R-group decomposition of dataset molecules against a provided core scaffold.
    The data_agent is for tasks involving loading datasets (CSV, SDF), filtering dataframes, plotting graphs, or statistical analysis.
    The visualization_agent is for tasks involving Plotly visualizations, HTML reports, and molecule card views.
    The general_agent is for questions about the tool/platform itself, or specific platform capabilities clarification.
    """
    #    The chat_agent is for general conversation, coding help (not specific to the platform), or broad questions unrelated to cheminformatics or data analysis.

    route_prompt = ChatPromptTemplate.from_messages(
        [
            ("system", system_prompt),
            ("human", "{question}"),
        ]
    )

    runner = route_prompt | structured_llm_router
    return runner.invoke({"question": message})
