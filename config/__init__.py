"""
Configuration module for AI Customer Router (root-level re-export).

This module re-exports configuration from src.config for convenience
and to ensure imports work from any entry point in the application.
"""

# Re-export from src.config
from src.config.settings import settings
from src.config import constants

__all__ = ['settings', 'constants']
