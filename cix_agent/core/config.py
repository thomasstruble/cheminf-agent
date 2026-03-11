from pydantic_settings import BaseSettings, SettingsConfigDict
from typing import Optional


class Settings(BaseSettings):
    # LLM API Keys
    OPENAI_API_KEY: Optional[str] = None
    OPENAI_API_BASE: Optional[str] = None
    GOOGLE_API_KEY: Optional[str] = None
    GOOGLE_PROJECT: Optional[str] = None

    # LangSmith Tracing
    LANGCHAIN_TRACING_V2: bool = False
    LANGCHAIN_ENDPOINT: str = "https://api.smith.langchain.com"
    LANGCHAIN_API_KEY: Optional[str] = None
    LANGCHAIN_PROJECT: str = "cix-agent"

    # Model Preferences (global defaults)
    DEFAULT_MODEL_PROVIDER: str = "google"
    DEFAULT_MODEL_NAME: str = "gemini-2.5-flash"

    # Per-agent model overrides (None = use global defaults)
    SUPERVISOR_MODEL_PROVIDER: Optional[str] = None
    SUPERVISOR_MODEL_NAME: Optional[str] = None
    CHEM_ANALYSIS_MODEL_PROVIDER: Optional[str] = None
    CHEM_ANALYSIS_MODEL_NAME: Optional[str] = None
    CHEM_DESIGN_MODEL_PROVIDER: Optional[str] = None
    CHEM_DESIGN_MODEL_NAME: Optional[str] = None
    CHEM_DECOMPOSITION_MODEL_PROVIDER: Optional[str] = None
    CHEM_DECOMPOSITION_MODEL_NAME: Optional[str] = None
    DATA_AGENT_MODEL_PROVIDER: Optional[str] = None
    DATA_AGENT_MODEL_NAME: Optional[str] = None
    VISUALIZATION_AGENT_MODEL_PROVIDER: Optional[str] = None
    VISUALIZATION_AGENT_MODEL_NAME: Optional[str] = None
    GENERAL_AGENT_MODEL_PROVIDER: Optional[str] = None
    GENERAL_AGENT_MODEL_NAME: Optional[str] = None
    ROUTER_MODEL_PROVIDER: Optional[str] = None
    ROUTER_MODEL_NAME: Optional[str] = None

    model_config = SettingsConfigDict(
        env_file=".env", env_file_encoding="utf-8", extra="ignore"
    )

    def get_agent_model(self, agent_name: str) -> tuple[str, str]:
        """Resolve (provider, model_name) for a given agent, falling back to global defaults."""
        prefix_map = {
            "supervisor": "SUPERVISOR",
            "chem_analysis_agent": "CHEM_ANALYSIS",
            "chem_design_agent": "CHEM_DESIGN",
            "chem_decomposition_agent": "CHEM_DECOMPOSITION",
            "data_agent": "DATA_AGENT",
            "visualization_agent": "VISUALIZATION_AGENT",
            "general_agent": "GENERAL_AGENT",
            "chat_agent": "GENERAL_AGENT",
            "router": "ROUTER",
        }
        prefix = prefix_map.get(agent_name)
        if prefix:
            provider = (
                getattr(self, f"{prefix}_MODEL_PROVIDER", None)
                or self.DEFAULT_MODEL_PROVIDER
            )
            model_name = (
                getattr(self, f"{prefix}_MODEL_NAME", None) or self.DEFAULT_MODEL_NAME
            )
        else:
            provider = self.DEFAULT_MODEL_PROVIDER
            model_name = self.DEFAULT_MODEL_NAME
        return provider, model_name


settings = Settings()
