"""AI Customer Router package exports."""

from src.agents import AgentFactory, CustomerSupportAgent
from src.core import get_llm_manager, get_vector_db_manager
from src.utils import LoggerSetup, load_knowledge_base, process_documents, validate_api_keys

__version__ = "1.0.0"
__all__ = [
    "AgentFactory",
    "CustomerSupportAgent",
    "LoggerSetup",
    "get_llm_manager",
    "get_vector_db_manager",
    "load_knowledge_base",
    "process_documents",
    "validate_api_keys",
]
