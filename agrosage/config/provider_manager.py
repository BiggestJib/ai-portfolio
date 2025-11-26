# config/provider_manager.py
"""
Centralized LLM Provider Management.

Ensures consistent provider usage across the entire application.
Respects .env configuration while allowing runtime overrides.
"""

import logging
from typing import Optional
from enum import Enum

from config.settings import settings
from config.llm_providers import LLMProvider, LLMProviderRegistry

logger = logging.getLogger(__name__)


class ProviderManager:
    """
    Singleton class for managing LLM provider across the application.
    
    Features:
        - Respects .env default provider
        - Allows runtime overrides (e.g., from UI)
        - Validates provider availability
        - Provides fallback logic
        - Centralized provider switching
    
    Example:
        # Get current provider
        provider = ProviderManager.get_current_provider()
        
        # Change provider (e.g., from UI)
        ProviderManager.set_provider("anthropic")
        
        # Reset to .env default
        ProviderManager.reset_to_default()
    """
    
    _current_provider: Optional[str] = None
    _initialized: bool = False
    
    @classmethod
    def initialize(cls) -> None:
        """Initialize provider manager with .env defaults"""
        if cls._initialized:
            return
        
        # Load default from settings
        default_provider = settings.llm.default_provider.value
        
        logger.info(f"Initializing ProviderManager with default: {default_provider}")
        
        # Validate default provider is configured
        if settings.llm.validate_provider_setup(LLMProvider(default_provider)):
            cls._current_provider = default_provider
            logger.info(f"✅ Default provider '{default_provider}' is properly configured")
        else:
            logger.warning(f"⚠️ Default provider '{default_provider}' not configured, searching for alternatives...")
            cls._current_provider = cls._find_available_provider()
        
        cls._initialized = True
    
    @classmethod
    def _find_available_provider(cls) -> str:
        """
        Find first available provider with valid API key.
        
        Returns:
            Provider name (string)
        """
        # Check all providers in order of preference
        preferred_order = [
            LLMProvider.GROQ,      # Free, fast
            LLMProvider.OPENAI,    # Most reliable
            LLMProvider.ANTHROPIC, # High quality
            LLMProvider.HUGGINGFACE # Fallback
        ]
        
        for provider in preferred_order:
            if settings.llm.validate_provider_setup(provider):
                logger.info(f"✅ Found available provider: {provider.value}")
                return provider.value
        
        # No provider available - critical error
        logger.critical("❌ No LLM provider is properly configured!")
        raise RuntimeError(
            "No LLM provider available. Please configure at least one API key:\n"
            "- GROQ_API_KEY (recommended - free)\n"
            "- OPENAI_API_KEY\n"
            "- ANTHROPIC_API_KEY\n"
            "- HUGGINGFACE_TOKEN"
        )
    
    @classmethod
    def get_current_provider(cls) -> str:
        """
        Get currently active provider.
        
        Returns:
            Provider name (string)
        """
        if not cls._initialized:
            cls.initialize()
        
        return cls._current_provider
    
    @classmethod
    def set_provider(cls, provider: str) -> bool:
        """
        Change current provider (with validation).
        
        Args:
            provider: Provider name
            
        Returns:
            True if successfully changed, False if provider unavailable
        """
        try:
            provider_enum = LLMProvider(provider.lower())
        except ValueError:
            logger.error(f"Invalid provider: {provider}")
            return False
        
        # Validate provider is configured
        if not settings.llm.validate_provider_setup(provider_enum):
            logger.warning(
                f"Cannot switch to {provider} - not configured. "
                f"Please set {provider.upper()}_API_KEY in .env"
            )
            return False
        
        old_provider = cls._current_provider
        cls._current_provider = provider
        
        logger.info(f"Provider changed: {old_provider} → {provider}")
        return True
    
    @classmethod
    def reset_to_default(cls) -> None:
        """Reset to .env default provider"""
        default = settings.llm.default_provider.value
        
        if settings.llm.validate_provider_setup(LLMProvider(default)):
            cls._current_provider = default
            logger.info(f"Reset to default provider: {default}")
        else:
            logger.warning(f"Cannot reset to {default} - not configured")
            cls._current_provider = cls._find_available_provider()
    
    @classmethod
    def get_available_providers(cls) -> list[str]:
        """
        Get list of all properly configured providers.
        
        Returns:
            List of provider names
        """
        available = []
        
        for provider in LLMProvider:
            if settings.llm.validate_provider_setup(provider):
                available.append(provider.value)
        
        return available
    
    @classmethod
    def get_provider_status(cls) -> dict:
        """
        Get detailed status of all providers.
        
        Returns:
            Dict mapping provider names to configuration status
        """
        status = {}
        
        for provider in LLMProvider:
            is_configured = settings.llm.validate_provider_setup(provider)
            is_current = (cls._current_provider == provider.value)
            
            status[provider.value] = {
                'configured': is_configured,
                'active': is_current,
                'api_key_set': bool(settings.llm.get_api_key(provider))
            }
        
        return status
    
    @classmethod
    def get_display_name(cls, provider: Optional[str] = None) -> str:
        """
        Get human-readable provider name.
        
        Args:
            provider: Provider name (uses current if None)
            
        Returns:
            Display name
        """
        if provider is None:
            provider = cls.get_current_provider()
        
        try:
            provider_enum = LLMProvider(provider)
            config = LLMProviderRegistry.get_provider(provider_enum)
            return config.display_name
        except:
            return provider.upper()


# ==================== CONVENIENCE FUNCTIONS ====================

def get_current_provider() -> str:
    """Convenience function: get current provider"""
    return ProviderManager.get_current_provider()


def set_provider(provider: str) -> bool:
    """Convenience function: set provider"""
    return ProviderManager.set_provider(provider)


def get_available_providers() -> list[str]:
    """Convenience function: get available providers"""
    return ProviderManager.get_available_providers()


# ==================== AUTO-INITIALIZE ====================

# Initialize on module import
ProviderManager.initialize()