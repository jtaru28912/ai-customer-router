"""Utility functions for the healthcare support router."""

import io
import json
import logging
import logging.handlers
import tempfile
import zipfile
from pathlib import Path
from typing import Optional
from xml.etree import ElementTree

from src.config.settings import settings


class LoggerSetup:
    """
    Logger configuration and management utility.
    
    Design Pattern: Singleton Pattern
    Ensures consistent logging configuration throughout the app
    """
    
    _logger = None
    
    @classmethod
    def get_logger(cls, name: str = "AI_Router") -> logging.Logger:
        """
        Get or create configured logger.
        
        Args:
            name: Logger name
            
        Returns:
            Configured logger instance
        """
        if cls._logger is None:
            cls._logger = cls._setup_logger(name)
        return cls._logger
    
    @staticmethod
    def _setup_logger(name: str) -> logging.Logger:
        """
        Configure logger with file and console handlers.
        
        Args:
            name: Logger name
            
        Returns:
            Configured logger instance
        """
        logger = logging.getLogger(name)
        logger.setLevel(getattr(logging, settings.LOG_LEVEL))
        
        # Create logs directory if it doesn't exist
        settings.LOG_FILE.parent.mkdir(parents=True, exist_ok=True)
        
        # File handler - logs all messages
        file_handler = logging.handlers.RotatingFileHandler(
            settings.LOG_FILE,
            maxBytes=10485760,  # 10MB
            backupCount=5
        )
        file_handler.setLevel(logging.DEBUG)
        
        # Console handler - logs info and above
        console_handler = logging.StreamHandler()
        console_handler.setLevel(logging.INFO)
        
        # Formatter
        formatter = logging.Formatter(
            '%(asctime)s - %(name)s - %(levelname)s - %(message)s',
            datefmt='%Y-%m-%d %H:%M:%S'
        )
        file_handler.setFormatter(formatter)
        console_handler.setFormatter(formatter)
        
        # Add handlers
        logger.addHandler(file_handler)
        logger.addHandler(console_handler)
        
        return logger


def load_knowledge_base(filepath: Optional[str] = None) -> list:
    """
    Load knowledge base from JSON file.
    
    Args:
        filepath: Path to knowledge base file
        
    Returns:
        List of knowledge base documents
    """
    file_path = filepath or settings.KNOWLEDGE_BASE_PATH
    
    logger = LoggerSetup.get_logger()
    
    try:
        with open(file_path, 'r') as f:
            knowledge_base = json.load(f)
        logger.info(f"Knowledge base loaded: {len(knowledge_base)} documents")
        return knowledge_base
    except FileNotFoundError:
        logger.error(f"Knowledge base file not found: {file_path}")
        raise
    except json.JSONDecodeError:
        logger.error(f"Invalid JSON in knowledge base: {file_path}")
        raise


def _load_pdf_documents(file_bytes: bytes, filename: str) -> list:
    """Extract text documents from a PDF upload."""
    logger = LoggerSetup.get_logger()
    try:
        from pypdf import PdfReader
    except ImportError as exc:
        raise ImportError("PDF support requires the 'pypdf' package.") from exc

    reader = PdfReader(io.BytesIO(file_bytes))
    documents = []
    for page_number, page in enumerate(reader.pages, start=1):
        page_text = (page.extract_text() or "").strip()
        if page_text:
            documents.append(
                {
                    "text": page_text,
                    "metadata": {
                        "source": filename,
                        "page": page_number,
                    },
                }
            )
    logger.info("Loaded %s pages from PDF upload", len(documents))
    return documents


def _load_docx_documents(file_bytes: bytes, filename: str) -> list:
    """Extract text from a .docx upload using the document XML payload."""
    logger = LoggerSetup.get_logger()
    with zipfile.ZipFile(io.BytesIO(file_bytes)) as archive:
        document_xml = archive.read("word/document.xml")

    root = ElementTree.fromstring(document_xml)
    namespace = {"w": "http://schemas.openxmlformats.org/wordprocessingml/2006/main"}
    paragraphs = []
    for paragraph in root.findall(".//w:p", namespace):
        text_parts = [node.text for node in paragraph.findall(".//w:t", namespace) if node.text]
        text = "".join(text_parts).strip()
        if text:
            paragraphs.append(text)

    if not paragraphs:
        return []

    logger.info("Loaded %s paragraphs from DOCX upload", len(paragraphs))
    return [
        {
            "text": "\n".join(paragraphs),
            "metadata": {
                "source": filename,
            },
        }
    ]


def load_custom_knowledge_base(file_bytes: bytes, filename: str) -> list:
    """
    Load a custom uploaded knowledge base file.

    Supports .json, .txt, .pdf, and .docx formats.
    """
    logger = LoggerSetup.get_logger()
    
    if filename.lower().endswith('.json'):
        content = file_bytes.decode('utf-8')
        data = json.loads(content)
        if isinstance(data, dict):
            data = [data]
        if not isinstance(data, list):
            raise ValueError("Uploaded JSON file must contain a list of documents or a single document object.")
        logger.info(f"Loaded custom knowledge base from JSON upload: {len(data)} documents")
        return data
    elif filename.lower().endswith('.txt'):
        content = file_bytes.decode('utf-8')
        logger.info("Loaded custom knowledge base from text upload")
        return [{"text": content, "metadata": {"source": filename}}]
    elif filename.lower().endswith('.pdf'):
        logger.info("Loading custom knowledge base from PDF upload: %s", filename)
        return _load_pdf_documents(file_bytes, filename)
    elif filename.lower().endswith('.docx'):
        logger.info("Loading custom knowledge base from DOCX upload: %s", filename)
        return _load_docx_documents(file_bytes, filename)
    else:
        raise ValueError("Unsupported file type. Please upload a .json, .txt, .pdf, or .docx file.")


def process_documents(raw_documents: list) -> list:
    """
    Process raw documents into LangChain Document objects.
    
    Args:
        raw_documents: List of raw document dictionaries
        
    Returns:
        List of LangChain Document objects
    """
    from langchain_core.documents import Document
    from tqdm import tqdm
    
    logger = LoggerSetup.get_logger()
    processed_docs = []
    
    for doc in tqdm(raw_documents, desc="Processing documents"):
        try:
            # Handle both dict-based documents and already processed Document objects
            if isinstance(doc, Document):
                processed_docs.append(doc)
                continue
                
            metadata = doc.get('metadata', {}).copy()
            # Ensure metadata matches the mapping expected in constants if present
            content = doc.get('text', doc.get('page_content', ''))
            
            if not content:
                continue

            metadata.setdefault('source', 'knowledge_base')
            
            processed_doc = Document(
                page_content=content,
                metadata=metadata
            )
            processed_docs.append(processed_doc)
        except Exception as e:
            logger.warning(f"Error processing document: {e}")
            continue
    
    logger.info(f"Processed {len(processed_docs)} documents")
    return processed_docs


def validate_api_keys() -> bool:
    """
    Validate that all required API keys are configured.
    
    Returns:
        True if validation passes
        
    Raises:
        ValueError: If required keys are missing
    """
    logger = LoggerSetup.get_logger()
    
    try:
        settings.validate()
        logger.info("API key validation passed")
        return True
    except ValueError as e:
        logger.error(f"API key validation failed: {e}")
        raise


def print_config_summary() -> None:
    """Print a summary of the application configuration"""
    logger = LoggerSetup.get_logger()
    
    config_info = f"""
    ===== AI Customer Router Configuration =====
    LLM Model: {settings.LLM_MODEL}
    Embedding Model: {settings.EMBEDDING_MODEL}
    Vector DB: {settings.VECTOR_DB_COLLECTION}
    Retriever K: {settings.RETRIEVER_K}
    Score Threshold: {settings.RETRIEVER_SCORE_THRESHOLD}
    Base Directory: {settings.BASE_DIR}
    """
    
    logger.info(config_info)
