# =============================================================================
# config/__init__.py
# =============================================================================
"""
Configuration module with settings, LLM provider management, and validation.
"""

from config.settings import Settings, LLMProvider, MemoryTier
from config.llm_config import (
    LLMProviderConfig,
    llm_config,
    ProviderStatus,
    CostTier,
    SpeedTier,
    with_fallback,
    with_fallback_sync
)

# Initialize settings
Settings.initialize()

__all__ = [
    # Settings
    'Settings',
    'LLMProvider',
    'MemoryTier',
    
    # LLM Config
    'LLMProviderConfig',
    'llm_config',
    'ProviderStatus',
    'CostTier',
    'SpeedTier',
    'with_fallback',
    'with_fallback_sync',
]