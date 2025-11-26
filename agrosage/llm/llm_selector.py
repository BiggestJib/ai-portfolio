import os
import logging
from typing import Optional
from dotenv import load_dotenv

# LangChain Imports
from langchain_groq import ChatGroq
from langchain_openai import ChatOpenAI
from langchain_anthropic import ChatAnthropic
from langchain_huggingface import HuggingFaceEndpoint

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Load environment variables
load_dotenv()


class LLMConfig:
    """Configuration class for LLM settings"""
    def __init__(self):
        self.provider = os.getenv("LLM_PROVIDER", "groq").lower()
        self.temperature = float(os.getenv("LLM_TEMPERATURE", "0"))
        self.max_retries = int(os.getenv("LLM_MAX_RETRIES", "3"))
        
        # Model names from .env
        self.groq_model = os.getenv("GROQ_MODEL", "llama3-70b-8192")
        self.openai_model = os.getenv("OPENAI_MODEL", "gpt-4")
        self.anthropic_model = os.getenv("ANTHROPIC_MODEL", "claude-3-5-sonnet-20241022")
        self.hf_model = os.getenv("HF_MODEL", "HuggingFaceH4/zephyr-7b-beta")


def get_llm(config: Optional[LLMConfig] = None):
    """
    Returns configured LLM instance based on environment settings.
    
    Args:
        config: Optional LLMConfig object. If None, creates default config.
        
    Returns:
        Configured LangChain chat model instance
        
    Raises:
        ValueError: If provider is unknown or API keys are missing
    """
    if config is None:
        config = LLMConfig()
    
    provider = config.provider
    logger.info(f"Initializing LLM provider: {provider}")
    
    try:
        if provider == "groq":
            api_key = os.getenv("GROQ_API_KEY")
            if not api_key:
                raise ValueError("GROQ_API_KEY not found in environment")
            
            return ChatGroq(
                api_key=api_key,
                temperature=config.temperature,
                model_name=config.groq_model,
                max_retries=config.max_retries
            )
        
        elif provider == "openai":
            api_key = os.getenv("OPENAI_API_KEY")
            if not api_key:
                raise ValueError("OPENAI_API_KEY not found in environment")
            
            return ChatOpenAI(
                api_key=api_key,
                temperature=config.temperature,
                model_name=config.openai_model,
                max_retries=config.max_retries
            )
        
        elif provider == "anthropic":
            api_key = os.getenv("ANTHROPIC_API_KEY")
            if not api_key:
                raise ValueError("ANTHROPIC_API_KEY not found in environment")
            
            return ChatAnthropic(
                api_key=api_key,
                temperature=config.temperature,
                model=config.anthropic_model,
                max_retries=config.max_retries
            )
        
        elif provider == "huggingface":
            api_key = os.getenv("HUGGINGFACE_API_KEY")
            if not api_key:
                raise ValueError("HUGGINGFACE_API_KEY not found in environment")
            
            return HuggingFaceEndpoint(
                repo_id=config.hf_model,
                temperature=config.temperature,
                huggingfacehub_api_token=api_key,
                max_retries=config.max_retries
            )
        
        else:
            raise ValueError(
                f"Unknown LLM provider: {provider}. "
                f"Supported providers: groq, openai, anthropic, huggingface"
            )
    
    except Exception as e:
        logger.error(f"Failed to initialize {provider} LLM: {str(e)}")
        raise


# Convenience function for default LLM
def get_default_llm():
    """Returns LLM instance with default configuration"""
    return get_llm()


# Optional: Add model validation
def validate_provider_setup(provider: str) -> bool:
    """
    Validates that required API keys exist for a provider.
    
    Args:
        provider: Name of the LLM provider
        
    Returns:
        True if setup is valid, False otherwise
    """
    key_mapping = {
        "groq": "GROQ_API_KEY",
        "openai": "OPENAI_API_KEY",
        "anthropic": "ANTHROPIC_API_KEY",
        "huggingface": "HUGGINGFACE_API_KEY"
    }
    
    required_key = key_mapping.get(provider)
    if not required_key:
        return False
    
    return os.getenv(required_key) is not None