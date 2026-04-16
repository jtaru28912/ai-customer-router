"""
Constants module for AI Customer Router (root-level re-export).

This module re-exports constants from src.config.constants
for convenience and to ensure imports work from any entry point.
"""

from src.config.constants import *

__all__ = [
    'ROUTE_CATEGORY_PROMPT',
    'SENTIMENT_CATEGORY_PROMPT',
    'DEPARTMENT_RESPONSE_PROMPT',
    'ESCALATION_RESPONSE_TEMPLATE',
    'ESCALATION_FORM_HEADER',
    'WAITING_INDICATOR',
    'FORM_SUCCESS_INDICATOR',
    'DEFAULT_NO_INFO_RESPONSE',
    'CATEGORY_METADATA_MAP',
    'ESCALATION_RULES',
    'DEPARTMENTS',
    'SENTIMENTS',
    'MAX_RETRIES',
    'TIMEOUT_SECONDS',
    'MAX_DOCUMENT_LENGTH',
    'LOG_FORMAT',
    'DATE_FORMAT'
]
