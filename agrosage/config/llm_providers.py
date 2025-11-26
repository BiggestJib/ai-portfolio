# config/llm_providers.py
"""
LLM Provider Configuration and Management.

This module defines provider-specific configurations and capabilities,
working in conjunction with config/settings.py for a complete LLM setup.

Architecture:
    settings.py → API keys, user preferences
    llm_providers.py → Provider capabilities, defaults, constraints
"""

import logging
from typing import Dict, List, Optional, Any
from enum import Enum
from dataclasses import dataclass
from pydantic import BaseModel, Field, field_validator, ConfigDict

logger = logging.getLogger(__name__)


# ==================== ENUMS ====================

class LLMProvider(str, Enum):
    """Supported LLM providers"""
    GROQ = "groq"
    ANTHROPIC = "anthropic"
    OPENAI = "openai"
    HUGGINGFACE = "huggingface"


class ModelCapability(str, Enum):
    """Model capabilities"""
    TEXT = "text"
    VISION = "vision"
    FUNCTION_CALLING = "function_calling"
    STREAMING = "streaming"
    JSON_MODE = "json_mode"


# ==================== DATA MODELS ====================

@dataclass
class RateLimits:
    """Rate limiting configuration"""
    requests_per_minute: int = 60
    tokens_per_minute: int = 100_000
    requests_per_day: Optional[int] = None
    
    def __post_init__(self):
        """Validate rate limits"""
        if self.requests_per_minute <= 0:
            raise ValueError("requests_per_minute must be positive")
        if self.tokens_per_minute <= 0:
            raise ValueError("tokens_per_minute must be positive")


class ProviderConfig(BaseModel):
    """
    Configuration for a single LLM provider.
    
    This model defines all provider-specific settings including
    model names, capabilities, limits, and API details.
    """
    
    model_config = ConfigDict(
        use_enum_values=True,
        validate_assignment=True
    )
    
    # Provider identification
    name: str = Field(..., description="Provider name")
    display_name: str = Field(..., description="Human-readable name")
    
    # Model names
    text_model: str = Field(..., description="Default text model")
    vision_model: Optional[str] = Field(None, description="Vision-capable model")
    
    # Capabilities
    capabilities: List[ModelCapability] = Field(
        default_factory=list,
        description="Supported capabilities"
    )
    
    # API configuration
    api_base: str = Field(..., description="Base API URL")
    api_version: Optional[str] = Field(None, description="API version")
    
    # Model parameters
    max_tokens: int = Field(default=4096, gt=0, description="Max output tokens")
    context_window: int = Field(default=8192, gt=0, description="Context window size")
    temperature: float = Field(default=0.2, ge=0.0, le=2.0, description="Default temperature")
    top_p: float = Field(default=1.0, ge=0.0, le=1.0, description="Top-p sampling")
    
    # Rate limits
    rate_limits: Optional[Dict[str, int]] = Field(
        None,
        description="Rate limits (rpm, tpm, etc.)"
    )
    
    # Features
    supports_streaming: bool = Field(default=True, description="Streaming support")
    supports_json_mode: bool = Field(default=False, description="JSON mode support")
    supports_function_calling: bool = Field(default=False, description="Function calling")
    
    # Cost (optional, for tracking)
    cost_per_1k_input_tokens: Optional[float] = Field(None, description="Input token cost")
    cost_per_1k_output_tokens: Optional[float] = Field(None, description="Output token cost")
    
    # Metadata
    tier: str = Field(default="free", description="Service tier (free/paid)")
    is_recommended: bool = Field(default=False, description="Recommended provider")
    
    @field_validator("capabilities", mode="after")
    @classmethod
    def convert_capabilities(cls, v):
        """Ensure capabilities are always ModelCapability enums."""
        converted = []
        for cap in v:
            if isinstance(cap, ModelCapability):
                converted.append(cap)
            elif isinstance(cap, str):
                try:
                    converted.append(ModelCapability(cap))
                except ValueError:
                    raise ValueError(f"Invalid capability: {cap}")
        return converted
        
    def has_capability(self, capability: ModelCapability) -> bool:
        """Check if provider supports a capability"""
        return capability in self.capabilities
    
    def get_model_for_task(self, needs_vision: bool = False) -> str:
        """
        Get appropriate model based on task requirements.
        
        Args:
            needs_vision: Whether vision capabilities are needed
            
        Returns:
            Model name string
            
        Raises:
            ValueError: If required capability not available
        """
        if needs_vision:
            if not self.vision_model:
                raise ValueError(f"{self.name} does not support vision tasks")
            return self.vision_model
        return self.text_model


# ==================== PROVIDER REGISTRY ====================

class LLMProviderRegistry:
    """
    Central registry for all LLM provider configurations.
    
    This class maintains the source of truth for provider capabilities,
    allowing easy addition of new providers and querying of features.
    
    Example:
        registry = LLMProviderRegistry()
        groq_config = registry.get_provider(LLMProvider.GROQ)
        print(f"Max tokens: {groq_config.max_tokens}")
    """
    
    # Define all provider configurations
    PROVIDERS: Dict[LLMProvider, ProviderConfig] = {
        LLMProvider.GROQ: ProviderConfig(
            name="groq",
            display_name="Groq (Recommended)",
            text_model="llama-3.3-70b-versatile",
            vision_model="meta-llama/llama-4-scout-17b-16e-instruct",
            capabilities=[
                ModelCapability.TEXT,
                ModelCapability.VISION,
                ModelCapability.STREAMING,
                ModelCapability.JSON_MODE
            ],
            api_base="https://api.groq.com/openai/v1",
            max_tokens=8000,
            context_window=32768,
            temperature=0.2,
            top_p=1.0,
            rate_limits={
                "requests_per_minute": 30,
                "tokens_per_minute": 14400,
                "requests_per_day": 14400
            },
            supports_streaming=True,
            supports_json_mode=True,
            supports_function_calling=True,
            cost_per_1k_input_tokens=0.0,  # Free tier
            cost_per_1k_output_tokens=0.0,
            tier="free",
            is_recommended=True
        ),
        
        LLMProvider.ANTHROPIC: ProviderConfig(
            name="anthropic",
            display_name="Anthropic Claude",
            text_model="claude-sonnet-4-20250514",
            vision_model="claude-sonnet-4-20250514",
            capabilities=[
                ModelCapability.TEXT,
                ModelCapability.VISION,
                ModelCapability.STREAMING,
                ModelCapability.FUNCTION_CALLING
            ],
            api_base="https://api.anthropic.com",
            api_version="2023-06-01",
            max_tokens=4096,
            context_window=200000,
            temperature=0.2,
            top_p=1.0,
            rate_limits={
                "requests_per_minute": 50,
                "tokens_per_minute": 40000
            },
            supports_streaming=True,
            supports_json_mode=False,  # Uses structured outputs differently
            supports_function_calling=True,
            cost_per_1k_input_tokens=0.003,
            cost_per_1k_output_tokens=0.015,
            tier="paid",
            is_recommended=False
        ),
        
        LLMProvider.OPENAI: ProviderConfig(
            name="openai",
            display_name="OpenAI GPT",
            text_model="gpt-4o",
            vision_model="gpt-4o",
            capabilities=[
                ModelCapability.TEXT,
                ModelCapability.VISION,
                ModelCapability.STREAMING,
                ModelCapability.FUNCTION_CALLING,
                ModelCapability.JSON_MODE
            ],
            api_base="https://api.openai.com/v1",
            max_tokens=4096,
            context_window=128000,
            temperature=0.2,
            top_p=1.0,
            rate_limits={
                "requests_per_minute": 500,
                "tokens_per_minute": 200000
            },
            supports_streaming=True,
            supports_json_mode=True,
            supports_function_calling=True,
            cost_per_1k_input_tokens=0.0025,
            cost_per_1k_output_tokens=0.01,
            tier="paid",
            is_recommended=False
        ),
        
        LLMProvider.HUGGINGFACE: ProviderConfig(
            name="huggingface",
            display_name="HuggingFace",
            text_model="meta-llama/Llama-3.3-70B-Instruct",
            vision_model="llava-hf/llava-v1.6-mistral-7b-hf",
            capabilities=[
                ModelCapability.TEXT,
                ModelCapability.VISION,
                ModelCapability.STREAMING
            ],
            api_base="https://api-inference.huggingface.co/models",
            max_tokens=2000,
            context_window=8192,
            temperature=0.3,
            top_p=0.95,
            rate_limits={
                "requests_per_minute": 10,  # Free tier is limited
                "tokens_per_minute": 10000
            },
            supports_streaming=True,
            supports_json_mode=False,
            supports_function_calling=False,
            cost_per_1k_input_tokens=0.0,  # Free tier
            cost_per_1k_output_tokens=0.0,
            tier="free",
            is_recommended=False
        )
    }
    
    @classmethod
    def get_provider(cls, provider: LLMProvider) -> ProviderConfig:
        """
        Get configuration for a specific provider.
        
        Args:
            provider: LLM provider enum
            
        Returns:
            ProviderConfig instance
            
        Raises:
            ValueError: If provider not found
        """
        if provider not in cls.PROVIDERS:
            available = [p.value for p in cls.PROVIDERS.keys()]
            raise ValueError(
                f"Unknown provider: {provider}. "
                f"Available providers: {available}"
            )
        
        return cls.PROVIDERS[provider]
    
    @classmethod
    def get_by_name(cls, name: str) -> ProviderConfig:
        """Get provider by string name"""
        try:
            provider_enum = LLMProvider(name.lower())
            return cls.get_provider(provider_enum)
        except ValueError:
            raise ValueError(f"Invalid provider name: {name}")
    
    @classmethod
    def get_all_providers(cls) -> List[ProviderConfig]:
        """Get all provider configurations"""
        return list(cls.PROVIDERS.values())
    
    @classmethod
    def get_available_providers(cls) -> List[str]:
        """Get list of available provider names"""
        return [p.value for p in cls.PROVIDERS.keys()]
    
    @classmethod
    def get_free_providers(cls) -> List[ProviderConfig]:
        """Get all free-tier providers"""
        return [p for p in cls.PROVIDERS.values() if p.tier == "free"]
    
    @classmethod
    def get_providers_with_capability(
        cls,
        capability: ModelCapability
    ) -> List[ProviderConfig]:
        """
        Find all providers supporting a specific capability.
        
        Args:
            capability: Desired capability
            
        Returns:
            List of providers with that capability
        """
        return [
            config for config in cls.PROVIDERS.values()
            if config.has_capability(capability)
        ]
    
    @classmethod
    def get_recommended_provider(cls) -> ProviderConfig:
        """Get the recommended provider configuration"""
        for config in cls.PROVIDERS.values():
            if config.is_recommended:
                return config
        
        # Fallback to first provider
        return list(cls.PROVIDERS.values())[0]
    
    @classmethod
    def compare_providers(cls, providers: List[LLMProvider]) -> Dict[str, Any]:
        """
        Compare multiple providers side-by-side.
        
        Args:
            providers: List of providers to compare
            
        Returns:
            Comparison dict with key metrics
        """
        comparison = {
            "providers": [p.value for p in providers],
            "metrics": {}
        }
        
        for provider in providers:
            config = cls.get_provider(provider)
            comparison["metrics"][provider.value] = {
                "max_tokens": config.max_tokens,
                "context_window": config.context_window,
                "supports_vision": config.vision_model is not None,
                "supports_streaming": config.supports_streaming,
                "cost_per_1k_tokens": (
                    config.cost_per_1k_output_tokens
                    if config.cost_per_1k_output_tokens
                    else 0
                ),
                "tier": config.tier,
                "rate_limit_rpm": (
                    config.rate_limits.get("requests_per_minute", 0)
                    if config.rate_limits else 0
                )
            }
        
        return comparison
    
    @classmethod
    def get_provider_summary(cls) -> str:
        """
        Generate a human-readable summary of all providers.
        
        Returns:
            Formatted string with provider information
        """
        lines = ["=" * 70, "📋 Available LLM Providers", "=" * 70, ""]
        
        for provider, config in cls.PROVIDERS.items():
            lines.append(f"🔹 {config.display_name}")
            lines.append(f"   Provider: {config.name}")
            lines.append(f"   Text Model: {config.text_model}")
            lines.append(f"   Vision Model: {config.vision_model or 'N/A'}")
            lines.append(f"   Max Tokens: {config.max_tokens:,}")
            lines.append(f"   Context Window: {config.context_window:,}")
            lines.append(f"   Tier: {config.tier.upper()}")
            
            if config.cost_per_1k_output_tokens:
                lines.append(f"   Cost: ${config.cost_per_1k_output_tokens}/1K tokens")
            
            capabilities = ", ".join([c.value for c in config.capabilities])
            lines.append(f"   Capabilities: {capabilities}")
            
            if config.is_recommended:
                lines.append("   ⭐ RECOMMENDED")
            
            lines.append("")
        
        lines.append("=" * 70)
        return "\n".join(lines)


# ==================== CONVENIENCE FUNCTIONS ====================

def get_provider_config(provider: str) -> ProviderConfig:
    """
    Convenience function to get provider config by name.
    
    Args:
        provider: Provider name (case-insensitive)
        
    Returns:
        ProviderConfig instance
    """
    return LLMProviderRegistry.get_by_name(provider)


def list_providers() -> List[str]:
    """List all available provider names"""
    return LLMProviderRegistry.get_available_providers()


def get_best_free_provider() -> ProviderConfig:
    """Get the best free provider (currently Groq)"""
    free_providers = LLMProviderRegistry.get_free_providers()
    
    # Sort by context window and max tokens
    return max(
        free_providers,
        key=lambda p: (p.context_window, p.max_tokens)
    )


# ==================== INTEGRATION WITH SETTINGS ====================

def validate_provider_setup(provider: LLMProvider, api_key: Optional[str]) -> bool:
    """
    Validate that a provider is properly configured.
    
    Args:
        provider: Provider to validate
        api_key: API key for the provider
        
    Returns:
        True if setup is valid
    """
    if not api_key or len(api_key) < 10:
        logger.warning(f"Invalid or missing API key for {provider.value}")
        return False
    
    config = LLMProviderRegistry.get_provider(provider)
    logger.info(f"Provider {config.display_name} validated successfully")
    return True


# ==================== SINGLETON INSTANCE ====================

# Global registry instance
provider_registry = LLMProviderRegistry()


# ==================== CLI FOR DEBUGGING ====================

if __name__ == "__main__":
    """Run this file to see provider information"""
    import sys
    
    if len(sys.argv) > 1:
        command = sys.argv[1]
        
        if command == "--list":
            print("Available providers:")
            for name in list_providers():
                print(f"  - {name}")
        
        elif command == "--compare":
            providers = [LLMProvider.GROQ, LLMProvider.ANTHROPIC, LLMProvider.OPENAI]
            comparison = LLMProviderRegistry.compare_providers(providers)
            
            import json
            print("\n📊 Provider Comparison:")
            print(json.dumps(comparison, indent=2))
        
        elif command == "--best-free":
            config = get_best_free_provider()
            print(f"\n🏆 Best Free Provider: {config.display_name}")
            print(f"   Model: {config.text_model}")
            print(f"   Context: {config.context_window:,} tokens")
            print(f"   Max Output: {config.max_tokens:,} tokens")
        
        else:
            print(f"Unknown command: {command}")
            print("Usage: python llm_providers.py [--list|--compare|--best-free]")
    
    else:
        # Default: print summary
        print(LLMProviderRegistry.get_provider_summary())