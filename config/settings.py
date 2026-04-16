"""
Settings module for AI Customer Router (root-level re-export).

This module re-exports the settings singleton from src.config.settings
for convenience and to ensure imports work from any entry point.
"""

from src.config.settings import settings

__all__ = ['settings']
