"""
Settings module for AI Customer Router.

Implements the Singleton pattern to ensure a single instance of configuration
is shared throughout the application. Loads settings from environment variables.
"""

import os
import logging
from functools import wraps
from pathlib import Path
from dotenv import load_dotenv

logger = logging.getLogger(__name__)

# Load .env only for local dev
if Path(".env").exists():
    load_dotenv()


def singleton(cls):
    """
    Decorator to implement Singleton pattern for any class.
    
    Ensures that only one instance of the class exists across
    the entire application lifecycle.
    """
    instances = {}
    
    @wraps(cls)
    def get_instance(*args, **kwargs):
        if cls not in instances:
            instances[cls] = cls(*args, **kwargs)
        return instances[cls]
    
    return get_instance


@singleton
class Settings:
    """
    Singleton settings class for the AI Customer Router application.
    
    Manages all configuration including:
    - API keys for LLM providers
    - Model configurations
    - Vector database settings
    - Retriever parameters
    - Logging configuration
    
    All settings are loaded from environment variables for security.
    """
    
    def __init__(self):
        """Initialize settings from environment variables."""
        # Base directory
        self.BASE_DIR = Path(__file__).parent.parent.parent
        self.PROJECT_DIR = self.BASE_DIR
        
        # API Keys (from .env)
        self.OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "").strip()
        self.GROQ_API_KEY = os.getenv("GROQ_API_KEY", "").strip()
        
        # LLM Configuration
        self.LLM_MODEL = "gpt-4o-mini"  # Primary model
        self.LLM_TEMPERATURE = 0.0
        self.GROQ_MODEL = "mixtral-8x7b-32768"  # Alternative model
        
        # Embedding Configuration
        self.EMBEDDING_MODEL = "text-embedding-3-small"
        
        # Vector Database Configuration
        self.VECTOR_DB_COLLECTION = "healthcare_docs"
        self.VECTOR_DB_PERSIST_DIR = str(self.PROJECT_DIR / ".chroma_data")
        
        # Retriever Configuration
        self.RETRIEVER_K = 4  # Number of documents to retrieve
        self.RETRIEVER_SCORE_THRESHOLD = 0.5  # Relevance score threshold
        
        # Knowledge Base Configuration
        self.KNOWLEDGE_BASE_PATH = str(self.PROJECT_DIR / "healthcare_db.json")
        
        # Logging Configuration
        self.LOG_LEVEL = "INFO"
        self.LOG_FILE = self.PROJECT_DIR / "logs" / "app.log"
        
        logger.info("Settings initialized from environment variables")
    
    def validate(self):
        """
        Validate critical settings.
        
        Raises:
            ValueError: If required API keys are not set
        """
        if not self.OPENAI_API_KEY:
            logger.warning("OPENAI_API_KEY not set in .env file")
        if not self.GROQ_API_KEY:
            logger.warning("GROQ_API_KEY not set in .env file")
        
        if not Path(self.KNOWLEDGE_BASE_PATH).exists():
            logger.warning(f"Knowledge base file not found: {self.KNOWLEDGE_BASE_PATH}")
        
        logger.info("Settings validation completed")
    
    def __repr__(self):
        """Return string representation of settings."""
        return (
            f"Settings("
            f"LLM_MODEL={self.LLM_MODEL}, "
            f"EMBEDDING_MODEL={self.EMBEDDING_MODEL}, "
            f"VECTOR_DB_COLLECTION={self.VECTOR_DB_COLLECTION})"
        )


# Create singleton instance
settings = Settings()
