"""
Core module for LLM and Vector Database management.

This module provides a unified interface for:
- LLM initialization and management
- Vector database setup and retrieval
- Knowledge base loading and processing

Design Pattern: Singleton Pattern
Ensures only one instance of LLM and Vector DB exists across the application.
"""

from typing import Optional
from functools import wraps
import logging
from pydantic import SecretStr

logger = logging.getLogger(__name__)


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
class LLMManager:
    """
    Singleton manager for Language Model initialization and operations.
    
    Responsibilities:
    - Initialize LLM instances (OpenAI, GROQ)
    - Manage LLM configuration
    - Provide structured output capabilities
    - Handle LLM invocations
    
    Benefits of Singleton:
    - Single LLM instance reduces memory overhead
    - Consistent API key and configuration throughout app
    - Easy to mock for testing
    """
    
    def __init__(self):
        """Initialize LLM manager with configuration"""
        if not hasattr(self, '_initialized'):
            from src.config.settings import settings
            self.settings = settings
            self.openai_llm = None
            self.groq_llm = None
            self._initialized = True
            logger.info("LLMManager initialized")
    
    def get_openai_llm(self):
        """
        Get or create OpenAI LLM instance (Lazy Initialization).
        
        Returns:
            ChatOpenAI: Configured OpenAI language model
        """
        if self.openai_llm is None:
            from langchain_openai import ChatOpenAI
            
            # Initialize OpenAI LLM with settings
            self.openai_llm = ChatOpenAI(
                model=self.settings.LLM_MODEL,
                temperature=self.settings.LLM_TEMPERATURE,
                api_key=SecretStr(self.settings.OPENAI_API_KEY)
            )
            logger.info(f"OpenAI LLM initialized: {self.settings.LLM_MODEL}")
        
        return self.openai_llm
    
    def get_groq_llm(self):
        """
        Get or create GROQ LLM instance (Lazy Initialization).
        
        Returns:
            ChatGroq: Configured GROQ language model
        """
        if self.groq_llm is None:
            try:
                from langchain_groq import ChatGroq
                
                # Initialize GROQ LLM with settings
                self.groq_llm = ChatGroq(
                    model=self.settings.GROQ_MODEL,
                    api_key=SecretStr(self.settings.GROQ_API_KEY)
                )
                logger.info(f"GROQ LLM initialized: {self.settings.GROQ_MODEL}")
            except Exception as e:
                logger.warning(f"GROQ LLM initialization failed: {e}. Falling back to OpenAI.")
                self.groq_llm = self.get_openai_llm()
        
        return self.groq_llm


@singleton
class VectorDBManager:
    """
    Singleton manager for Vector Database operations.
    
    Responsibilities:
    - Initialize Chroma vector database
    - Manage embeddings
    - Provide retrieval functionality
    - Handle metadata filtering
    
    Benefits of Singleton:
    - Avoid recreating embeddings and vector DB multiple times
    - Persistent connection to vector store
    - Centralized retrieval logic
    """
    
    def __init__(self):
        """Initialize Vector DB manager with configuration"""
        if not hasattr(self, '_initialized'):
            from src.config.settings import settings
            self.settings = settings
            self.embeddings = None
            self.vector_db = None
            self.retriever = None
            self._initialized = True
            logger.info("VectorDBManager initialized")
    
    def get_embeddings(self):
        """
        Get or create embeddings instance.
        
        Returns:
            OpenAIEmbeddings: Configured embeddings model
        """
        if self.embeddings is None:
            from langchain_openai import OpenAIEmbeddings
            
            # Initialize embeddings with settings
            self.embeddings = OpenAIEmbeddings(
                model=self.settings.EMBEDDING_MODEL,
                api_key=SecretStr(self.settings.OPENAI_API_KEY)
            )
            logger.info(f"Embeddings initialized: {self.settings.EMBEDDING_MODEL}")
        
        return self.embeddings
    
    def initialize_vector_db(self, documents):
        """
        Initialize vector database with documents.
        
        Args:
            documents: List of Document objects to add to the database
            
        Returns:
            Chroma: Initialized vector database instance
        """
        from langchain_chroma import Chroma

        if not documents:
            raise ValueError("Cannot initialize vector DB with empty document list")

        embeddings = self.get_embeddings()
        if self.vector_db is not None:
            try:
                self.vector_db.delete_collection()
                logger.info("Deleted existing collection before reinitialization")
            except Exception as exc:
                logger.warning("Unable to delete existing collection cleanly: %s", exc)

        # Create a fresh session-scoped vector database with cosine similarity.
        self.vector_db = Chroma.from_documents(
            documents=documents,
            collection_name=self.settings.VECTOR_DB_COLLECTION,
            embedding=embeddings,
            collection_metadata={"hnsw:space": "cosine"},  # Cosine similarity for better semantic matching
        )

        logger.info(f"Vector DB initialized with {len(documents)} documents")
        self.retriever = None
        return self.vector_db
    
    def _persist_directory_has_data(self) -> bool:
        """Retained for compatibility; the active vector DB is session-scoped."""
        return self.vector_db is not None

    def ensure_vector_db_initialized(self, force_init: bool = False, documents: Optional[list] = None):
        """Ensure the vector DB exists, initializing it from the default knowledge base if needed."""
        if force_init or self.vector_db is None:
            if documents is None:
                from src.utils import load_knowledge_base, process_documents
                knowledge_base = load_knowledge_base()
                documents = process_documents(knowledge_base)
            self.initialize_vector_db(documents)
            logger.info("Vector DB initialized or refreshed for current session")

    def get_vector_db(self):
        """
        Get vector database instance.
        
        Returns:
            Chroma: Vector database instance
        """
        from langchain_chroma import Chroma

        if self.vector_db is None:
            self.ensure_vector_db_initialized()
            logger.info("Vector DB created for current session")

        return self.vector_db
    
    def get_retriever(self, force_refresh: bool = False):
        """
        Get or create retriever with similarity threshold.
        
        Args:
            force_refresh: Whether to recreate the retriever
            
        Returns:
            Retriever: Configured retriever instance
        """
        if self.retriever is None or force_refresh:
            vector_db = self.get_vector_db()
            if vector_db is None:
                raise ValueError("vector_db is not initialized")
            # Create retriever with similarity score threshold
        
            self.retriever = vector_db.as_retriever(
                search_type="similarity_score_threshold",
                search_kwargs={
                    "k": self.settings.RETRIEVER_K,
                    "score_threshold": self.settings.RETRIEVER_SCORE_THRESHOLD
                }
            )
            logger.info(f"Retriever created: k={self.settings.RETRIEVER_K}, score_threshold={self.settings.RETRIEVER_SCORE_THRESHOLD}")
        
        return self.retriever


# Convenience functions for easy access
def get_llm_manager() -> LLMManager:
    """Get LLM Manager singleton instance"""
    return LLMManager()


def get_vector_db_manager() -> VectorDBManager:
    """Get Vector DB Manager singleton instance"""
    return VectorDBManager()
