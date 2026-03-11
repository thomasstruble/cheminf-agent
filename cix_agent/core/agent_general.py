from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from cix_agent.core.llm_client import get_llm

help_text = """
Here are the available agents:
- chem_analysis_agent: For tasks involving validation of SMILES, calculating molecular descriptors/properties.
- chem_design_agent: For tasks involving reaction enumeration, free wilson mixing, or other molecular design tasks where we will be creating virtual molecules
- data_agent: For tasks involving loading datasets (CSV, SDF), filtering dataframes, plotting graphs, or statistical analysis.
- visualization_agent: For tasks involving Plotly visualizations, HTML reports, and molecule card views.
- general_agent: For questions about the tool/platform itself, or specific platform capabilities clarification.
"""


def get_general_agent_chain(provider: str = None, model_name: str = None):
    """
    Returns a simple chain for general conversation.
    """
    llm = get_llm(provider=provider, model_name=model_name, temperature=0.7)
    prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                help_text
                + "You are a helpful assistant for a cheminformatics platform. Answer questions politely and concisely. If the user asks about chemistry or data analysis that you can't handle, suggest they try asking a more specific question so the router can send it to the right agent.",
            ),
            ("human", "{messages}"),
        ]
    )

    return prompt | llm | StrOutputParser()
