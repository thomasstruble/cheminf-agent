from cix_agent.core.llm_client import get_llm
from cix_agent.data_agent.tools import (
    load_csv,
    execute_pandas_code,
    inspect_dataset,
    get_data_stats,
)
from langchain.agents import create_agent
from langchain_community.agent_toolkits import FileManagementToolkit


def get_data_agent_node(
    provider: str | None = None, model_name: str | None = None
) -> object:
    """
    Returns a LangGraph node regarding data exploration.
    """
    llm = get_llm(provider=provider, model_name=model_name, temperature=0.1)
    tools = [
        load_csv,
        execute_pandas_code,
        inspect_dataset,
        get_data_stats,
        *FileManagementToolkit(selected_tools=["list_directory"]).get_tools(),
    ]

    prompt = """You are an expert Data Scientist. You have access to tools to load and manipulate datasets.
    You can write and execute Python code using 'execute_pandas_code'.
    The variable 'DATASETS' is a dictionary containing loaded dataframes.
    Datasets loaded from user files are primary/default datasets; derived datasets from other agents may also be present for follow-up work.
    When asked to analyze data:
    1. Check which files are available that match the description, some users will leave out .csv or .xlsx.
    2. Check if data is loaded.
    3. Load it if needed.
    4. Inspect it.
    5. Write code to answer the question.
    Always include a preview and a short summary in your final response when the user asks for overview/summary.
    Do not just say that data was loaded; surface the key tool outputs (head, shape, columns, missing) in the final reply.
    Assign the final answer to a variable named `result` in your code so it can be returned.
    """

    agent = create_agent(
        model=llm,
        tools=tools,
        system_prompt=prompt,
    )
    return agent
