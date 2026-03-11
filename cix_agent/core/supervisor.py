from typing import Literal
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.output_parsers import PydanticOutputParser
from pydantic import BaseModel, Field
from cix_agent.core.llm_client import get_llm
from cix_agent.core.config import settings
from langchain_core.output_parsers.openai_functions import (
    JsonOutputFunctionsParser,
)  # Fallback/alternative if needed? No, let's use with_structured_output


# Define the routing model
class Router(BaseModel):
    """Worker to route to next. If no workers needed, route to FINISH."""

    reasoning: str = Field(
        description="Brief explanation of why this worker was chosen"
    )
    next: Literal[
        "chem_analysis_agent",
        "chem_design_agent",
        "chem_decomposition_agent",
        "data_agent",
        "visualization_agent",
        "general_agent",
        "FINISH",
    ]


def get_supervisor_chain(
    completed_tasks: list[str] | None = None,
    provider: str | None = None,
    model_name: str | None = None,
    last_agent: str | None = None,
    last_completed_task: str | None = None,
    failed_commands: list[str] | None = None,
):
    llm = get_llm(
        provider=provider or None, model_name=model_name or None, temperature=0
    )
    provider_name = (provider or settings.DEFAULT_MODEL_PROVIDER).lower()

    members = [
        "chem_analysis_agent",
        "chem_design_agent",
        "chem_decomposition_agent",
        "data_agent",
        "visualization_agent",
        "general_agent",
    ]

    # Build completed tasks section (inserted as a variable to avoid brace conflicts)
    tasks_section = ""
    if completed_tasks:
        tasks_section = (
            "\n\nCOMPLETED TASKS SO FAR:\n"
            + "\n".join(f"- {task}" for task in completed_tasks)
            + "\n\nConsider what has ALREADY been done. Do NOT repeat completed work."
        )

    system_prompt = (
        "You are a supervisor managing workers: {members}. Given the conversation, choose who acts next.\n\n"
        "Current context:\n"
        "- Last worker: {last_agent}\n"
        "- Last worker result: {last_completed_task}\n"
        "- Failed commands (skip repeating them, unless explicitly asked by the user): {failed_commands}\n"
        "- Completed tasks: see list below.\n\n"
        "MANDATORY RULES:\n"
        "1. Never pick the same worker twice in a row unless the previous worker errored, lacked needed info, or the user explicitly asks for it.\n"
        "2. If the task involves data load + chemistry validation/analysis, run data_agent first, then chem_analysis_agent.\n"
        "3. If the task involves data load + R-group decomposition, run data_agent first, then chem_decomposition_agent.\n"
        "4. Use chem_analysis_agent for SMILES validation, descriptors, substructure checks, or chemistry logic. only validate smiles if the user explicitly asks or if the taks requires chemical validation. A normal data analysis does not usually require smiles validation\n"
        "5. Use data_agent ONLY for reading/loading files, shaping dataframes, filtering, and computing statistics. data_agent does NOT make plots.\n"
        "6. Use visualization_agent for plots/charts ONLY when the user explicitly requests a visualization, chart, graph, distribution, scatter, histogram, report, or molecule cards.\n"
        "7. Use chem_design_agent for reaction enumeration or design tasks.\n"
        "8. Use chem_decomposition_agent for R-group decomposition against a provided core scaffold.\n"
        "9. Use general_agent only for greetings and platform/tool capability questions.\n"
        "10. Respond with FINISH when the original request is fully satisfied or the last worker's answer already did it.\n"
        "11. Do not re-issue failed commands; propose a new approach or ask the user for a revised instruction.\n"
        "12. If messages are empty, do not reroute to the same worker; inform the user which agent returned empty content.\n\n"
        "13. Do not route to general_agent as a follow-up after another worker already produced a valid answer in this turn; choose FINISH instead.\n"
        "Worker Capabilities (reminder):\n"
        "- chem_analysis_agent: Validation of SMILES, calculating molecular descriptors/properties, substructure searches.\n"
        "- chem_design_agent: Reaction enumeration, molecular design, virtual molecule creation.\n"
        "- chem_decomposition_agent: R-group decomposition to generate substituent tables for design.\n"
        "- data_agent: Loading datasets (CSV/SDF), inspection, statistics, filtering. NO plotting.\n"
        "- visualization_agent: ALL Plotly charts including distributions, scatter plots, histograms, and molecule card views. Saves output to a session-scoped JSON file.\n"
        "- general_agent: Simple greetings, platform-specific help, general conversation.\n"
        "{completed_tasks_section}"
    )

    options = ["FINISH"] + members

    # Using structured output for robust routing
    # We allow the LLM to choose 'next'.

    parser = PydanticOutputParser(pydantic_object=Router)

    prompt = ChatPromptTemplate.from_messages(
        [
            ("system", system_prompt),
            MessagesPlaceholder(variable_name="messages"),
            (
                "system",
                "Given the conversation above, who should act next? "
                "Or should we FINISH? Select one of: {options}",
            ),
            ("system", "{format_instructions}"),
        ]
    ).partial(
        options=str(options),
        members=", ".join(members),
        completed_tasks_section=tasks_section,
        last_agent=last_agent or "None",
        last_completed_task=last_completed_task or "None",
        failed_commands=str(failed_commands or []),
        format_instructions=parser.get_format_instructions(),
    )

    if provider_name == "ollama":
        supervisor_chain = prompt | llm.bind(format="json") | parser
    else:
        supervisor_chain = prompt | llm.with_structured_output(Router)
    return supervisor_chain
