from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_google_vertexai import ChatVertexAI
from langchain_openai import ChatOpenAI
from langchain_ollama import ChatOllama
from langchain_core.language_models.chat_models import BaseChatModel
from cix_agent.core.config import settings
import os


def get_llm(
    provider: str | None = None,
    model_name: str | None = None,
    temperature: float = 0.0,
) -> BaseChatModel:
    """
    Factory function to get an LLM instance based on provider and model name.
    """
    provider = provider or settings.DEFAULT_MODEL_PROVIDER
    model_name = model_name or settings.DEFAULT_MODEL_NAME

    if provider.lower() == "google":
        # Otherwise, fallback to Vertex AI which uses ADC (gcloud auth)
        print(f"Using Vertex AI with model {model_name} (using ADC)")
        kwargs = {
            "model": model_name,
            "temperature": temperature,
            "project": settings.GOOGLE_PROJECT,
        }

        return ChatVertexAI(**kwargs)
    elif provider.lower() == "openai":
        if not settings.OPENAI_API_KEY:
            raise ValueError("OPENAI_API_KEY is not set in environment or config.")
        return ChatOpenAI(
            model=model_name, temperature=temperature, api_key=settings.OPENAI_API_KEY
        )
    elif provider.lower() == "ollama":
        # Get API key from env if not provided (optional for Ollama but good for flexibility)
        api_key = os.getenv(
            "OPENAI_API_KEY"
        )  # Sometimes Ollama is behind a proxy reusing OpenAI protocols

        # Set base URL based on region if not explicitly provided
        # International endpoint example from user snippet, though usually localhost:11434
        base_url = os.getenv("OPENAI_API_BASE")

        # Create model configuration
        config = {"model": model_name, "temperature": temperature}
        if api_key:
            config["api_key"] = api_key
        if base_url:
            config["base_url"] = base_url

        print(f"Using Ollama with config: {config}")
        return ChatOllama(**config)
    else:
        raise ValueError(f"Unsupported model provider: {provider}")
