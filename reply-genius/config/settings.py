"""
ReplyGenius Configuration Settings
Production-grade configuration management with validation, caching, and security best practices.
Author: ReplyGenius Team
Version: 1.0.0
"""

import os
import sys
from pathlib import Path
from typing import Dict, Any, Optional, List
from dataclasses import dataclass, field
from functools import lru_cache
import logging
from enum import Enum

# Third-party imports with error handling
try:
    from dotenv import load_dotenv
except ImportError:
    print("ERROR: python-dotenv not installed. Run: pip install python-dotenv")
    sys.exit(1)

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class Environment(str, Enum):
    """Application environment types"""
    DEVELOPMENT = "development"
    STAGING = "staging"
    PRODUCTION = "production"
    TESTING = "testing"


class ModelProvider(str, Enum):
    """Supported AI model providers"""
    OPENAI = "openai"
    ANTHROPIC = "anthropic"
    GROQ = "groq"
    GEMINI = "gemini"




@dataclass
class APIConfig:
    """API configuration for a specific provider"""
    provider: ModelProvider
    api_key: str
    model_name: str
    max_tokens: int
    temperature: float
    timeout: int = 60  # Default timeout in seconds
    retry_attempts: int = 3
    
    def validate(self) -> tuple[bool, Optional[str]]:
        """Validate API configuration"""
        if not self.api_key or self.api_key == "your-key-here":
            return False, f"{self.provider.value} API key not configured"
        if self.max_tokens < 1 or self.max_tokens > 4000:
            return False, f"Invalid max_tokens: {self.max_tokens}"
        if not 0.0 <= self.temperature <= 2.0:
            return False, f"Invalid temperature: {self.temperature}"
        return True, None


@dataclass
class HumanizerConfig:
    """Configuration for humanization engine"""
    typo_probability: float = 0.03
    casual_contractions: bool = True
    remove_ai_markers: bool = True
    add_filler_words: bool = True
    lowercase_probability: float = 0.7
    emoji_adjustment: bool = True
    punctuation_variation: bool = True
    
    # Advanced humanization features
    typing_speed_variance: bool = True  # Simulate typing patterns
    message_split_probability: float = 0.15  # Split into multiple messages
    thinking_indicators: bool = True  # "hmm", "lemme think", etc.
    autocorrect_fails: bool = True  # Realistic autocorrect errors
    
    def validate(self) -> tuple[bool, Optional[str]]:
        """Validate humanizer settings"""
        if not 0.0 <= self.typo_probability <= 0.2:
            return False, "typo_probability must be between 0.0 and 0.2"
        if not 0.0 <= self.lowercase_probability <= 1.0:
            return False, "lowercase_probability must be between 0.0 and 1.0"
        return True, None


@dataclass
class ScoringWeights:
    """Weights for reply scoring algorithm"""
    naturalness: float = 0.20
    engagement_potential: float = 0.20
    relationship_fit: float = 0.15
    effort_balance: float = 0.15
    conversation_flow: float = 0.10
    tone_match: float = 0.10
    social_risk: float = 0.10
    
    def __post_init__(self):
        """Validate weights sum to 1.0"""
        total = sum([
            self.naturalness,
            self.engagement_potential,
            self.relationship_fit,
            self.effort_balance,
            self.conversation_flow,
            self.tone_match,
            self.social_risk
        ])
        if abs(total - 1.0) > 0.001:
            raise ValueError(f"Scoring weights must sum to 1.0, got {total}")


class Settings:
    """
    Centralized configuration management with validation and caching.
    Implements singleton pattern for consistent configuration access.
    """
    
    _instance: Optional['Settings'] = None
    _initialized: bool = False
    
    def __new__(cls):
        """Singleton pattern implementation"""
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance
    
    def __init__(self):
        """Initialize settings (only once due to singleton)"""
        if self._initialized:
            return
        
        # Load environment variables
        env_path = Path(__file__).parent.parent / '.env'
        load_dotenv(env_path)
        
        # Core settings
        self.environment = Environment(os.getenv("ENVIRONMENT", "development"))
        self.debug_mode = os.getenv("DEBUG_MODE", "false").lower() == "true"
        self.enable_logging = os.getenv("ENABLE_LOGGING", "true").lower() == "true"
        
        # API Configurations
        self._init_api_configs()
        
        # Active Provider (Central switching point)
        # Options: "ollama", "groq", "openai", "anthropic"
        self.active_provider = os.getenv("ACTIVE_PROVIDER", "groq").lower()
        
        # Generation settings
        self.variants_per_model = int(os.getenv("VARIANTS_PER_MODEL", "3"))
        self.final_variants = int(os.getenv("FINAL_VARIANTS", "3"))
        self.enable_multi_model = os.getenv("ENABLE_MULTI_MODEL", "true").lower() == "true"
        
        # Humanizer configuration
        self.humanizer = HumanizerConfig(
            typo_probability=float(os.getenv("TYPO_PROBABILITY", "0.03")),
            casual_contractions=os.getenv("CASUAL_CONTRACTIONS", "true").lower() == "true",
            remove_ai_markers=os.getenv("REMOVE_AI_MARKERS", "true").lower() == "true",
            add_filler_words=os.getenv("ADD_FILLER_WORDS", "true").lower() == "true",
            lowercase_probability=float(os.getenv("LOWERCASE_PROBABILITY", "0.7")),
        )
        
        # Scoring configuration
        self.scoring_weights = ScoringWeights()
        
        # Conversation analysis
        self.max_history_messages = int(os.getenv("MAX_HISTORY_MESSAGES", "50"))
        self.min_pattern_messages = int(os.getenv("MIN_PATTERN_MESSAGES", "3"))
        
        # Effort matching bounds
        self.max_effort_ratio = float(os.getenv("MAX_EFFORT_RATIO", "1.5"))
        self.min_effort_ratio = float(os.getenv("MIN_EFFORT_RATIO", "0.7"))
        
        # Timing configuration
        self.timing_config = {
            "safe": {"min_minutes": 2, "max_minutes": 4},
            "balanced": {"min_minutes": 3, "max_minutes": 5},
            "bold": {"min_minutes": 4, "max_minutes": 6},
        }
        
        # AI markers to remove (sounds robotic)
        self.ai_markers = [
            "certainly", "I understand", "I appreciate", "I'd be happy to",
            "thank you for", "I hope this helps", "feel free to",
            "please let me know", "I'm here to help", "as an AI",
            "it's worth noting", "it's important to", "keep in mind",
            "in my opinion", "from my perspective", "I believe",
        ]
        
        # Cache settings
        self.cache_enabled = os.getenv("CACHE_ENABLED", "true").lower() == "true"
        self.cache_ttl = int(os.getenv("CACHE_TTL", "3600"))  # 1 hour default
        
        self._initialized = True
        
    def _init_api_configs(self):
        """Initialize API configurations for all providers"""
        self.api_configs: Dict[ModelProvider, APIConfig] = {}
        
        # Anthropic Claude (primary)
        anthropic_key = os.getenv("ANTHROPIC_API_KEY", "")
        if anthropic_key:
            self.api_configs[ModelProvider.ANTHROPIC] = APIConfig(
                provider=ModelProvider.ANTHROPIC,
                api_key=anthropic_key,
                model_name=os.getenv("ANTHROPIC_MODEL", "claude-sonnet-4-20250514"),
                max_tokens=int(os.getenv("MAX_TOKENS", "500")),
                temperature=float(os.getenv("TEMPERATURE", "0.8")),
            )
        
        # OpenAI GPT-4
        openai_key = os.getenv("OPENAI_API_KEY", "")
        if openai_key:
            self.api_configs[ModelProvider.OPENAI] = APIConfig(
                provider=ModelProvider.OPENAI,
                api_key=openai_key,
                model_name=os.getenv("OPENAI_MODEL", "gpt-4-turbo-preview"),
                max_tokens=int(os.getenv("MAX_TOKENS", "500")),
                temperature=float(os.getenv("TEMPERATURE", "0.8")),
            )
        
        # Groq Llama
        groq_key = os.getenv("GROQ_API_KEY", "")
        if groq_key:
            self.api_configs[ModelProvider.GROQ] = APIConfig(
                provider=ModelProvider.GROQ,
                api_key=groq_key,
                model_name=os.getenv("GROQ_MODEL", "moonshotai/kimi-k2-instruct-0905"),
                max_tokens=int(os.getenv("MAX_TOKENS", "500")),
                temperature=float(os.getenv("TEMPERATURE", "0.8")),
                timeout=int(os.getenv("GROQ_TIMEOUT", "30")),
            )
        
        # Google Gemini
        gemini_key = os.getenv("GEMINI_API_KEY", "")
        if gemini_key:
            self.api_configs[ModelProvider.GEMINI] = APIConfig(
                provider=ModelProvider.GEMINI,
                api_key=gemini_key,
                model_name=os.getenv("GEMINI_MODEL", "gemini-2.5-pro"),
                max_tokens=int(os.getenv("MAX_TOKENS", "500")),
                temperature=float(os.getenv("TEMPERATURE", "0.8")),
                timeout=int(os.getenv("GEMINI_TIMEOUT", "30")),
            )
    
    def validate(self) -> tuple[bool, List[str]]:
        """
        Comprehensive validation of all settings.
        Returns: (is_valid, list_of_errors)
        """
        errors = []
        
        # Validate at least one API is configured
        if not self.api_configs:
            errors.append("❌ No API keys configured. Add at least one in .env file")
        
        # Validate each API config
        for provider, config in self.api_configs.items():
            is_valid, error = config.validate()
            if not is_valid:
                errors.append(f"❌ {provider.value}: {error}")
        
        # Validate humanizer config
        is_valid, error = self.humanizer.validate()
        if not is_valid:
            errors.append(f"❌ Humanizer config: {error}")
        
        # Validate generation settings
        if self.variants_per_model < 1 or self.variants_per_model > 5:
            errors.append("❌ variants_per_model must be between 1 and 5")
        
        if self.final_variants < 1 or self.final_variants > 10:
            errors.append("❌ final_variants must be between 1 and 10")
        
        # Validate effort ratios
        if self.max_effort_ratio < self.min_effort_ratio:
            errors.append("❌ max_effort_ratio must be >= min_effort_ratio")
        
        return len(errors) == 0, errors
    
    @lru_cache(maxsize=128)
    def get_api_config(self, provider: ModelProvider) -> Optional[APIConfig]:
        """
        Get API configuration for specific provider (cached).
        Returns None if provider not configured.
        """
        return self.api_configs.get(provider)

    def get_active_provider(self) -> str:
        """Get the currently active provider from settings"""
        return self.active_provider
    
    def get_primary_provider(self) -> Optional[ModelProvider]:
        """Get the primary AI provider (first available)"""
        priority_order = [
            ModelProvider.ANTHROPIC,
            ModelProvider.OPENAI,
            ModelProvider.GEMINI,
            ModelProvider.GROQ,
        ]
        for provider in priority_order:
            if provider in self.api_configs:
                return provider
        return None
    
    def is_provider_available(self, provider: ModelProvider) -> bool:
        """Check if a provider is configured and available"""
        return provider in self.api_configs
    
    def get_available_providers(self) -> List[ModelProvider]:
        """Get list of all configured providers"""
        return list(self.api_configs.keys())
    
    def display_info(self, show_keys: bool = False):
        """Display current configuration (for debugging)"""
        print("=" * 70)
        print("🚀 ReplyGenius Configuration")
        print("=" * 70)
        print(f"Environment: {self.environment.value}")
        print(f"Debug Mode: {self.debug_mode}")
        print(f"Multi-Model: {self.enable_multi_model}")
        print("\n📡 API Providers:")
        for provider in self.api_configs:
            status = "✅ Configured"
            config = self.api_configs[provider]
            print(f"  {provider.value}: {status} ({config.model_name})")
            if show_keys:
                masked_key = f"{config.api_key[:8]}...{config.api_key[-4:]}"
                print(f"    Key: {masked_key}")
        print(f"\n⚙️  Generation Settings:")
        print(f"  Variants per model: {self.variants_per_model}")
        print(f"  Final variants: {self.final_variants}")
        print(f"\n🎭 Humanizer Settings:")
        print(f"  Typo probability: {self.humanizer.typo_probability:.1%}")
        print(f"  Casual contractions: {self.humanizer.casual_contractions}")
        print(f"  Remove AI markers: {self.humanizer.remove_ai_markers}")
        print("=" * 70)
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert settings to dictionary (for serialization)"""
        return {
            "environment": self.environment.value,
            "debug_mode": self.debug_mode,
            "providers": [p.value for p in self.api_configs.keys()],
            "variants_per_model": self.variants_per_model,
            "final_variants": self.final_variants,
        }


# Global settings instance (singleton)
@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Get global settings instance (cached)"""
    return Settings()


# Convenience access
settings = get_settings()


# Startup validation
def validate_on_import():
    """Run validation when module is imported"""
    is_valid, errors = settings.validate()
    if not is_valid:
        logger.error("Configuration validation failed:")
        for error in errors:
            logger.error(f"  {error}")
        logger.info("\n💡 Copy .env.example to .env and add your API keys")
        return False
    logger.info("✅ Configuration validated successfully")
    return True


# Run validation on import (can be disabled for testing)
if __name__ != "__main__":
    validate_on_import()


# CLI interface for testing
if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="ReplyGenius Settings Manager")
    parser.add_argument("--validate", action="store_true", help="Validate configuration")
    parser.add_argument("--show", action="store_true", help="Show configuration")
    parser.add_argument("--show-keys", action="store_true", help="Show API keys (masked)")
    
    args = parser.parse_args()
    
    if args.validate or args.show:
        is_valid, errors = settings.validate()
        if args.validate:
            if is_valid:
                print("✅ Configuration is valid!")
            else:
                print("❌ Configuration validation failed:")
                for error in errors:
                    print(f"  {error}")
                sys.exit(1)
        
        if args.show:
            settings.display_info(show_keys=args.show_keys)
    else:
        parser.print_help()