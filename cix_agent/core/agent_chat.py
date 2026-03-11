from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from cix_agent.core.llm_client import get_llm

def get_chat_agent_chain(provider: str = None, model_name: str = None):
    """
    Returns a simple chain for general conversation (non-platform specific).
    """
    llm = get_llm(provider=provider, model_name=model_name, temperature=0.7)
    prompt = ChatPromptTemplate.from_messages([
        ("system", "You are a helpful AI assistant. Answer the user's questions to the best of your ability."),
        ("human", "{messages}"),
    ])
    
    return prompt | llm | StrOutputParser()
