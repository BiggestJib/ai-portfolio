"""
Advanced configuration management system for AgroSage.

Features:
    - Pydantic v2 validation for type safety
    - Environment-based configuration
    - Secure secret management
    - Hierarchical settings (dev/staging/prod)
    - Configuration validation on startup
    - Type hints throughout
"""

import os
import sys
import logging
from pathlib import Path
from typing import Literal, Optional, List, Dict, Any
from enum import Enum

from dotenv import load_dotenv
from pydantic import Field, SecretStr, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict
from pydantic import ValidationError


# Setup logging
logger = logging.getLogger(__name__)

# Load environment variables
load_dotenv()


# ==================== ENUMS ====================

class Environment(str, Enum):
    """Application environments"""
    DEVELOPMENT = "development"
    STAGING = "staging"
    PRODUCTION = "production"
    TESTING = "testing"


class LLMProvider(str, Enum):
    """Supported LLM providers"""
    GROQ = "groq"
    ANTHROPIC = "anthropic"
    OPENAI = "openai"
    HUGGINGFACE = "huggingface"


class LogLevel(str, Enum):
    """Logging levels"""
    DEBUG = "DEBUG"
    INFO = "INFO"
    WARNING = "WARNING"
    ERROR = "ERROR"
    CRITICAL = "CRITICAL"


# ==================== CONFIGURATION CLASSES ====================

class AppConfig(BaseSettings):
    """Core application settings"""
    
    model_config = SettingsConfigDict(
        env_prefix="APP_",
        case_sensitive=False,
        extra="ignore"
    )
    
    name: str = Field(default="AgroSage", description="Application name")
    version: str = Field(default="1.0.0", description="Application version")
    environment: Environment = Field(
        default=Environment.DEVELOPMENT,
        description="Runtime environment"
    )
    debug: bool = Field(default=False, description="Debug mode")
    log_level: LogLevel = Field(default=LogLevel.INFO, description="Logging level")
    
    # Project paths
    base_dir: Path = Field(default_factory=lambda: Path(__file__).parent.parent)
    data_dir: Path = Field(default_factory=lambda: Path("data"))
    
    @model_validator(mode="after")
    def set_debug_and_create_dirs(self):
        """Set debug mode based on environment and create directories"""
        # Auto-enable debug in development
        if self.environment == Environment.DEVELOPMENT and not self.debug:
            self.debug = True
        
        # Create data directory if it doesn't exist
        self.data_dir.mkdir(parents=True, exist_ok=True)
        
        return self


class LLMConfig(BaseSettings):
    """LLM provider configuration"""
    
    model_config = SettingsConfigDict(
        env_prefix="LLM_",
        case_sensitive=False,
        extra="ignore"
    )
    
    # Provider selection
    default_provider: LLMProvider = Field(
        default=LLMProvider.GROQ,
        description="Default LLM provider"
    )
    
    # API Keys (SecretStr prevents accidental logging)
    groq_api_key: Optional[SecretStr] = Field(default=None, description="Groq API key")
    anthropic_api_key: Optional[SecretStr] = Field(default=None, description="Anthropic API key")
    openai_api_key: Optional[SecretStr] = Field(default=None, description="OpenAI API key")
    huggingface_token: Optional[SecretStr] = Field(default=None, description="HuggingFace token")
    
    # Model names
    groq_model: str = Field(
        default="llama-3.3-70b-versatile",
        description="Groq model name"
    )
    anthropic_model: str = Field(
        default="claude-sonnet-4-20250514",
        description="Anthropic model name"
    )
    openai_model: str = Field(
        default="gpt-4o",
        description="OpenAI model name"
    )
    huggingface_model: str = Field(
        default="meta-llama/Llama-3.2-11B-Vision-Instruct",
        description="HuggingFace model name"
    )
    
    # LLM parameters
    temperature: float = Field(default=0.0, ge=0.0, le=2.0, description="LLM temperature")
    max_tokens: int = Field(default=2048, gt=0, description="Max tokens per response")
    max_retries: int = Field(default=3, ge=0, description="Max API retry attempts")
    timeout: int = Field(default=60, gt=0, description="API timeout in seconds")
    
    @model_validator(mode="after")
    def warn_missing_keys(self):
        """Warn if API keys are missing"""
        key_fields = {
            "groq_api_key": "Groq",
            "anthropic_api_key": "Anthropic",
            "openai_api_key": "OpenAI",
            "huggingface_token": "HuggingFace"
        }
        
        for field_name, provider_name in key_fields.items():
            value = getattr(self, field_name)
            if value is None or (hasattr(value, 'get_secret_value') and not value.get_secret_value()):
                logger.warning(f"Missing API key: {provider_name}")
        
        return self
    
    def get_api_key(self, provider: LLMProvider) -> Optional[str]:
        """
        Safely retrieve API key for a provider.
        
        Args:
            provider: LLM provider enum
            
        Returns:
            API key string or None if not set
        """
        key_mapping = {
            LLMProvider.GROQ: self.groq_api_key,
            LLMProvider.ANTHROPIC: self.anthropic_api_key,
            LLMProvider.OPENAI: self.openai_api_key,
            LLMProvider.HUGGINGFACE: self.huggingface_token
        }
        
        secret = key_mapping.get(provider)
        if secret and hasattr(secret, 'get_secret_value'):
            return secret.get_secret_value()
        return None
    
    def get_model_name(self, provider: LLMProvider) -> str:
        """Get model name for provider"""
        model_mapping = {
            LLMProvider.GROQ: self.groq_model,
            LLMProvider.ANTHROPIC: self.anthropic_model,
            LLMProvider.OPENAI: self.openai_model,
            LLMProvider.HUGGINGFACE: self.huggingface_model
        }
        return model_mapping[provider]
    
    def validate_provider_setup(self, provider: LLMProvider) -> bool:
        """Check if provider is properly configured"""
        api_key = self.get_api_key(provider)
        return api_key is not None and len(api_key) > 0


class VisionConfig(BaseSettings):
    """Computer vision model configuration"""
    
    model_config = SettingsConfigDict(
        env_prefix="VISION_",
        case_sensitive=False,
        extra="ignore"
    )
    
    # Crop disease detection
    crop_disease_model: str = Field(
        default="linkanjarad/mobilenet_v2_1.0_224-plant-disease-identification",
        description="HuggingFace crop disease model"
    )
    
    # Vision-language model (for animals)
    vision_llm_model: str = Field(
        default="meta-llama/llama-4-scout-17b-16e-instruct",
        description="Vision-language model for animal diagnosis"
    )
    
    # Image processing
    max_image_size: tuple[int, int] = Field(
        default=(800, 800),
        description="Max image dimensions (width, height)"
    )
    supported_formats: List[str] = Field(
        default=["jpg", "jpeg", "png", "webp"],
        description="Supported image formats"
    )
    
    # Model settings
    device: Literal["cpu", "cuda", "mps"] = Field(
        default="cpu",
        description="Compute device"
    )
    confidence_threshold: float = Field(
        default=0.5,
        ge=0.0,
        le=1.0,
        description="Minimum confidence for predictions"
    )
    
    @model_validator(mode="after")
    def auto_detect_device(self):
        """Auto-detect best available device if not explicitly set"""
        # Only auto-detect if device is still "cpu"
        if self.device == "cpu":
            try:
                import torch
                if torch.cuda.is_available():
                    self.device = "cuda"
                elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
                    self.device = "mps"
            except ImportError:
                pass  # Keep as cpu
        
        return self


class RAGConfig(BaseSettings):
    """RAG (Retrieval-Augmented Generation) configuration"""
    
    model_config = SettingsConfigDict(
        env_prefix="RAG_",
        case_sensitive=False,
        extra="ignore"
    )
    
    # Embeddings
    embedding_model: str = Field(
        default="sentence-transformers/all-MiniLM-L6-v2",
        description="Sentence transformer model"
    )
    
    # Vector store
    vector_db_path: Path = Field(
        default=Path("data/embeddings"),
        description="ChromaDB storage path"
    )
    
    # Retrieval settings
    top_k: int = Field(default=3, gt=0, le=10, description="Number of documents to retrieve")
    similarity_threshold: float = Field(
        default=0.7,
        ge=0.0,
        le=1.0,
        description="Minimum similarity score"
    )
    
    # Text chunking
    chunk_size: int = Field(default=1000, gt=0, description="Text chunk size")
    chunk_overlap: int = Field(default=200, ge=0, description="Overlap between chunks")
    
    # Knowledge base paths
    crop_knowledge_file: Path = Field(
        default=Path("data/knowledge/crop_diseases.txt"),
        description="Crop disease knowledge file"
    )
    animal_knowledge_file: Path = Field(
        default=Path("data/knowledge/animal_health.txt"),
        description="Animal health knowledge file"
    )
    
    @model_validator(mode="after")
    def ensure_directories(self):
        """Create necessary directories"""
        self.vector_db_path.mkdir(parents=True, exist_ok=True)
        return self


class ExternalAPIConfig(BaseSettings):
    """External API integrations"""
    
    model_config = SettingsConfigDict(
        env_prefix="API_",
        case_sensitive=False,
        extra="ignore"
    )
    
    weather_api_key: Optional[SecretStr] = Field(
        default=None,
        description="OpenWeatherMap API key"
    )
    weather_api_url: str = Field(
        default="https://api.openweathermap.org/data/2.5/weather",
        description="Weather API endpoint"
    )
    
    # Rate limiting
    max_requests_per_minute: int = Field(default=60, gt=0)
    request_timeout: int = Field(default=30, gt=0)


class UIConfig(BaseSettings):
    """UI/UX configuration"""
    
    model_config = SettingsConfigDict(
        env_prefix="UI_",
        case_sensitive=False,
        extra="ignore"
    )
    
    # Streamlit settings
    page_title: str = Field(default="AgroSage - AI Agricultural Assistant")
    page_icon: str = Field(default="🌾")
    layout: Literal["centered", "wide"] = Field(default="wide")
    
    # Theme
    primary_color: str = Field(default="#2E7D32")
    background_color: str = Field(default="#FFFFFF")
    secondary_background_color: str = Field(default="#F0F2F6")
    
    # Features
    enable_weather: bool = Field(default=True)
    enable_analytics: bool = Field(default=False)


# ==================== MAIN SETTINGS CLASS ====================

class Settings(BaseSettings):
    """
    Master settings class aggregating all configuration.
    
    This uses composition to organize settings hierarchically,
    making it easy to manage and extend.
    
    Example:
        from config.settings import settings
        
        # Access nested config
        api_key = settings.llm.get_api_key(LLMProvider.GROQ)
        
        # Validate setup
        if settings.llm.validate_provider_setup(settings.llm.default_provider):
            print("LLM configured correctly!")
    """
    
    model_config = SettingsConfigDict(
        case_sensitive=False,
        extra="ignore"
    )
    
    # Composed configurations
    app: AppConfig = Field(default_factory=AppConfig)
    llm: LLMConfig = Field(default_factory=LLMConfig)
    vision: VisionConfig = Field(default_factory=VisionConfig)
    rag: RAGConfig = Field(default_factory=RAGConfig)
    api: ExternalAPIConfig = Field(default_factory=ExternalAPIConfig)
    ui: UIConfig = Field(default_factory=UIConfig)
    
    def __init__(self, **kwargs):
        """Initialize and validate all settings"""
        try:
            super().__init__(**kwargs)
            self._post_init_validation()
        except ValidationError as e:
            logger.error(f"Configuration validation failed: {e}")
            raise
    
    def _post_init_validation(self) -> None:
        """Additional validation after initialization"""
        # Check if selected LLM provider is configured
        provider = self.llm.default_provider
        if not self.llm.validate_provider_setup(provider):
            logger.warning(
                f"Selected LLM provider '{provider.value}' is not fully configured. "
                f"Please set the corresponding API key."
            )
        
        # Check knowledge files exist
        if not self.rag.crop_knowledge_file.exists():
            logger.warning(f"Crop knowledge file not found: {self.rag.crop_knowledge_file}")
        
        if not self.rag.animal_knowledge_file.exists():
            logger.warning(f"Animal knowledge file not found: {self.rag.animal_knowledge_file}")
    
    def to_dict(self) -> Dict[str, Any]:
        """
        Convert settings to dictionary (masks secrets).
        
        Returns:
            Dict with all settings, API keys masked
        """
        return {
            "app": self.app.model_dump(),
            "llm": {
                **self.llm.model_dump(exclude={"groq_api_key", "anthropic_api_key", "openai_api_key", "huggingface_token"}),
                "providers_configured": {
                    provider.value: self.llm.validate_provider_setup(provider)
                    for provider in LLMProvider
                }
            },
            "vision": self.vision.model_dump(),
            "rag": self.rag.model_dump(),
            "api": self.api.model_dump(exclude={"weather_api_key"}),
            "ui": self.ui.model_dump()
        }
    
    def validate_all(self) -> Dict[str, bool]:
        """
        Validate all configuration sections.
        
        Returns:
            Dict mapping section names to validation status
        """
        results = {}
        
        # LLM validation
        results["llm_provider"] = self.llm.validate_provider_setup(self.llm.default_provider)
        
        # RAG validation
        results["crop_knowledge"] = self.rag.crop_knowledge_file.exists()
        results["animal_knowledge"] = self.rag.animal_knowledge_file.exists()
        results["vector_db"] = self.rag.vector_db_path.exists()
        
        # API validation
        results["weather_api"] = (
            self.api.weather_api_key is not None and
            len(self.api.weather_api_key.get_secret_value()) > 0
        ) if self.api.weather_api_key else False
        
        return results
    
    def print_configuration(self) -> None:
        """Print current configuration (for debugging)"""
        import json
        print("=" * 60)
        print("🔧 AgroSage Configuration")
        print("=" * 60)
        print(json.dumps(self.to_dict(), indent=2, default=str))
        print("=" * 60)
        
        validation = self.validate_all()
        print("\n✅ Validation Status:")
        for key, status in validation.items():
            status_icon = "✅" if status else "❌"
            print(f"  {status_icon} {key}: {status}")
        print("=" * 60)


# ==================== SINGLETON INSTANCE ====================

def get_settings() -> Settings:
    """
    Get singleton settings instance.
    
    This ensures settings are loaded once and reused throughout the app.
    """
    global _settings_instance
    if '_settings_instance' not in globals():
        _settings_instance = Settings()
    return _settings_instance


# Global settings instance
try:
    settings = Settings()
    logger.info("Settings loaded successfully")
except ValidationError as e:
    logger.critical(f"Failed to load settings: {e}")
    sys.exit(1)


# ==================== HELPER FUNCTIONS ====================

def reload_settings() -> Settings:
    """Reload settings (useful for testing)"""
    global _settings_instance
    load_dotenv(override=True)
    _settings_instance = Settings()
    return _settings_instance


# ==================== CLI FOR DEBUGGING ====================

if __name__ == "__main__":
    """Run this file directly to debug configuration"""
    import argparse
    
    parser = argparse.ArgumentParser(description="AgroSage Configuration Manager")
    parser.add_argument(
        "--print",
        action="store_true",
        help="Print current configuration"
    )
    parser.add_argument(
        "--validate",
        action="store_true",
        help="Validate all configuration"
    )
    
    args = parser.parse_args()
    
    if args.print:
        settings.print_configuration()
    elif args.validate:
        validation = settings.validate_all()
        all_valid = all(validation.values())
        
        print("\n📋 Validation Results:")
        for key, status in validation.items():
            print(f"  {'✅' if status else '❌'} {key}")
        
        print(f"\n{'✅ All checks passed!' if all_valid else '❌ Some checks failed'}")
        sys.exit(0 if all_valid else 1)
    else:
        settings.print_configuration()