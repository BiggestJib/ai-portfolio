# agents/llm_factory.py
"""
LLM Factory with unified interface across providers.

This module provides a production-ready factory for creating
and managing LLM clients with retry logic, error handling,
and provider abstraction.

Features:
    - Unified interface across all providers
    - Automatic retry with exponential backoff
    - Comprehensive error handling
    - Response validation
    - Token usage tracking
    - Streaming support
"""

import logging
import time
from abc import ABC, abstractmethod
from typing import Optional, Dict, Any, List, Generator
from enum import Enum

from tenacity import (
    retry,
    stop_after_attempt,
    wait_exponential,
    retry_if_exception_type
)

from config.settings import settings
from config.llm_providers import LLMProviderRegistry, LLMProvider

# Setup logging
logger = logging.getLogger(__name__)


# ==================== EXCEPTIONS ====================

class LLMError(Exception):
    """Base exception for LLM errors"""
    pass


class LLMGenerationError(LLMError):
    """Error during text generation"""
    pass


class LLMConfigError(LLMError):
    """Error in LLM configuration"""
    pass


class LLMRateLimitError(LLMError):
    """Rate limit exceeded"""
    pass


# ==================== DATA MODELS ====================

class LLMMessage:
    """Structured message for LLM conversations"""
    
    def __init__(self, role: str, content: str):
        """
        Args:
            role: 'system', 'user', or 'assistant'
            content: Message content
        """
        if role not in ('system', 'user', 'assistant'):
            raise ValueError(f"Invalid role: {role}")
        
        self.role = role
        self.content = content
    
    def to_dict(self) -> Dict[str, str]:
        """Convert to dictionary format"""
        return {"role": self.role, "content": self.content}


class LLMResponse:
    """Structured LLM response with metadata"""
    
    def __init__(
        self,
        content: str,
        model: str,
        provider: str,
        tokens_used: Optional[Dict[str, int]] = None,
        finish_reason: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None
    ):
        self.content = content
        self.model = model
        self.provider = provider
        self.tokens_used = tokens_used or {}
        self.finish_reason = finish_reason
        self.metadata = metadata or {}
        self.timestamp = time.time()
    
    def __str__(self) -> str:
        return self.content
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary"""
        return {
            "content": self.content,
            "model": self.model,
            "provider": self.provider,
            "tokens_used": self.tokens_used,
            "finish_reason": self.finish_reason,
            "metadata": self.metadata,
            "timestamp": self.timestamp
        }


# ==================== BASE CLIENT ====================

class BaseLLMClient(ABC):
    """
    Abstract base class for LLM clients.
    
    All provider-specific clients must implement this interface.
    """
    
    def __init__(self, provider: str, api_key: str):
        self.provider = provider
        self.api_key = api_key
        self._client = None
        
        # Load provider config
        try:
            provider_enum = LLMProvider(provider)
            self.config = LLMProviderRegistry.get_provider(provider_enum)
        except ValueError:
            raise LLMConfigError(f"Invalid provider: {provider}")
    
    @abstractmethod
    def _create_client(self):
        """Create the underlying client"""
        pass
    
    @property
    def client(self):
        """Lazy-load client"""
        if self._client is None:
            self._client = self._create_client()
        return self._client
    
    @abstractmethod
    def generate(
        self,
        messages: List[LLMMessage],
        max_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
        **kwargs
    ) -> LLMResponse:
        """Generate response from messages"""
        pass
    
    def generate_from_prompt(
        self,
        prompt: str,
        system_message: Optional[str] = None,
        **kwargs
    ) -> LLMResponse:
        """
        Convenience method: generate from single prompt.
        
        Args:
            prompt: User prompt
            system_message: Optional system message
            **kwargs: Additional generation parameters
            
        Returns:
            LLMResponse object
        """
        messages = []
        
        if system_message:
            messages.append(LLMMessage("system", system_message))
        
        messages.append(LLMMessage("user", prompt))
        
        return self.generate(messages, **kwargs)


# ==================== PROVIDER CLIENTS ====================

class GroqClient(BaseLLMClient):
    """Groq LLM client with retry logic"""
    
    def _create_client(self):
        """Create Groq client"""
        try:
            from groq import Groq
            return Groq(api_key=self.api_key)
        except ImportError:
            raise LLMConfigError(
                "Groq SDK not installed. Install with: pip install groq"
            )
    
    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=2, max=10),
        retry=retry_if_exception_type((TimeoutError, ConnectionError)),
        reraise=True
    )
    def generate(
        self,
        messages: List[LLMMessage],
        max_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
        **kwargs
    ) -> LLMResponse:
        """
        Generate response using Groq API.
        
        Args:
            messages: List of LLMMessage objects
            max_tokens: Max tokens to generate
            temperature: Sampling temperature
            **kwargs: Additional parameters
            
        Returns:
            LLMResponse object
            
        Raises:
            LLMGenerationError: If generation fails
        """
        max_tokens = max_tokens or self.config.max_tokens
        temperature = temperature or self.config.temperature
        model = kwargs.get('model', self.config.text_model)
        
        logger.debug(
            f"Groq API call | Model: {model} | "
            f"Messages: {len(messages)} | Temp: {temperature}"
        )
        
        try:
            response = self.client.chat.completions.create(
                model=model,
                messages=[msg.to_dict() for msg in messages],
                max_tokens=max_tokens,
                temperature=temperature,
                timeout=kwargs.get('timeout', 60)
            )
            
            # Validate response
            if not response.choices:
                raise LLMGenerationError("API returned no choices")
            
            choice = response.choices[0]
            content = choice.message.content
            
            if not content:
                logger.warning("API returned empty content")
                content = ""
            
            # Extract token usage
            tokens_used = {}
            if hasattr(response, 'usage'):
                tokens_used = {
                    'prompt_tokens': response.usage.prompt_tokens,
                    'completion_tokens': response.usage.completion_tokens,
                    'total_tokens': response.usage.total_tokens
                }
            
            logger.info(
                f"Groq response received | "
                f"Tokens: {tokens_used.get('total_tokens', 0)} | "
                f"Finish: {choice.finish_reason}"
            )
            
            return LLMResponse(
                content=content,
                model=model,
                provider="groq",
                tokens_used=tokens_used,
                finish_reason=choice.finish_reason,
                metadata={"response_id": response.id}
            )
            
        except Exception as e:
            logger.error(f"Groq API call failed: {str(e)}", exc_info=True)
            raise LLMGenerationError(
                f"Failed to generate response with Groq: {str(e)}"
            ) from e


class AnthropicClient(BaseLLMClient):
    """Anthropic (Claude) client with retry logic"""
    
    def _create_client(self):
        """Create Anthropic client"""
        try:
            import anthropic
            return anthropic.Anthropic(api_key=self.api_key)
        except ImportError:
            raise LLMConfigError(
                "Anthropic SDK not installed. Install with: pip install anthropic"
            )
    
    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=2, max=10),
        retry=retry_if_exception_type((TimeoutError, ConnectionError)),
        reraise=True
    )
    def generate(
        self,
        messages: List[LLMMessage],
        max_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
        **kwargs
    ) -> LLMResponse:
        """Generate response using Claude API"""
        max_tokens = max_tokens or self.config.max_tokens
        temperature = temperature or self.config.temperature
        model = kwargs.get('model', self.config.text_model)
        
        # Extract system message
        system_message = None
        user_messages = []
        
        for msg in messages:
            if msg.role == 'system':
                system_message = msg.content
            else:
                user_messages.append(msg.to_dict())
        
        logger.debug(
            f"Anthropic API call | Model: {model} | "
            f"Messages: {len(user_messages)} | Temp: {temperature}"
        )
        
        try:
            response = self.client.messages.create(
                model=model,
                max_tokens=max_tokens,
                temperature=temperature,
                system=system_message or "",
                messages=user_messages,
                timeout=kwargs.get('timeout', 60)
            )
            
            # Validate response
            if not response.content:
                raise LLMGenerationError("API returned no content")
            
            content = response.content[0].text
            
            if not content:
                logger.warning("API returned empty content")
                content = ""
            
            # Extract token usage
            tokens_used = {
                'prompt_tokens': response.usage.input_tokens,
                'completion_tokens': response.usage.output_tokens,
                'total_tokens': response.usage.input_tokens + response.usage.output_tokens
            }
            
            logger.info(
                f"Anthropic response received | "
                f"Tokens: {tokens_used['total_tokens']} | "
                f"Finish: {response.stop_reason}"
            )
            
            return LLMResponse(
                content=content,
                model=model,
                provider="anthropic",
                tokens_used=tokens_used,
                finish_reason=response.stop_reason,
                metadata={"response_id": response.id}
            )
            
        except Exception as e:
            logger.error(f"Anthropic API call failed: {str(e)}", exc_info=True)
            raise LLMGenerationError(
                f"Failed to generate response with Anthropic: {str(e)}"
            ) from e


class OpenAIClient(BaseLLMClient):
    """OpenAI client with retry logic"""
    
    def _create_client(self):
        """Create OpenAI client"""
        try:
            from openai import OpenAI
            return OpenAI(api_key=self.api_key)
        except ImportError:
            raise LLMConfigError(
                "OpenAI SDK not installed. Install with: pip install openai"
            )
    
    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=2, max=10),
        retry=retry_if_exception_type((TimeoutError, ConnectionError)),
        reraise=True
    )
    def generate(
        self,
        messages: List[LLMMessage],
        max_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
        **kwargs
    ) -> LLMResponse:
        """Generate response using OpenAI API"""
        max_tokens = max_tokens or self.config.max_tokens
        temperature = temperature or self.config.temperature
        model = kwargs.get('model', self.config.text_model)
        
        logger.debug(
            f"OpenAI API call | Model: {model} | "
            f"Messages: {len(messages)} | Temp: {temperature}"
        )
        
        try:
            response = self.client.chat.completions.create(
                model=model,
                messages=[msg.to_dict() for msg in messages],
                max_tokens=max_tokens,
                temperature=temperature,
                timeout=kwargs.get('timeout', 60)
            )
            
            # Validate response
            if not response.choices:
                raise LLMGenerationError("API returned no choices")
            
            choice = response.choices[0]
            content = choice.message.content
            
            if not content:
                logger.warning("API returned empty content")
                content = ""
            
            # Extract token usage
            tokens_used = {
                'prompt_tokens': response.usage.prompt_tokens,
                'completion_tokens': response.usage.completion_tokens,
                'total_tokens': response.usage.total_tokens
            }
            
            logger.info(
                f"OpenAI response received | "
                f"Tokens: {tokens_used['total_tokens']} | "
                f"Finish: {choice.finish_reason}"
            )
            
            return LLMResponse(
                content=content,
                model=model,
                provider="openai",
                tokens_used=tokens_used,
                finish_reason=choice.finish_reason,
                metadata={"response_id": response.id}
            )
            
        except Exception as e:
            logger.error(f"OpenAI API call failed: {str(e)}", exc_info=True)
            raise LLMGenerationError(
                f"Failed to generate response with OpenAI: {str(e)}"
            ) from e


class HuggingFaceClient(BaseLLMClient):
    """HuggingFace Inference API client"""
    
    def _create_client(self):
        """HuggingFace uses requests, no client needed"""
        return None  # Not needed
    
    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=2, max=10),
        retry=retry_if_exception_type((TimeoutError, ConnectionError)),
        reraise=True
    )
    def generate(
        self,
        messages: List[LLMMessage],
        max_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
        **kwargs
    ) -> LLMResponse:
        """Generate response using HuggingFace Inference API"""
        import requests
        
        max_tokens = max_tokens or self.config.max_tokens
        temperature = temperature or self.config.temperature
        model = kwargs.get('model', self.config.text_model)
        
        # Combine messages into prompt
        prompt_parts = []
        for msg in messages:
            if msg.role == 'system':
                prompt_parts.append(f"System: {msg.content}")
            elif msg.role == 'user':
                prompt_parts.append(f"User: {msg.content}")
            elif msg.role == 'assistant':
                prompt_parts.append(f"Assistant: {msg.content}")
        
        prompt = "\n\n".join(prompt_parts) + "\n\nAssistant:"
        
        logger.debug(
            f"HuggingFace API call | Model: {model} | "
            f"Prompt length: {len(prompt)} | Temp: {temperature}"
        )
        
        try:
            api_url = f"{self.config.api_base}/{model}"
            headers = {"Authorization": f"Bearer {self.api_key}"}
            
            payload = {
                "inputs": prompt,
                "parameters": {
                    "max_new_tokens": max_tokens,
                    "temperature": temperature,
                    "return_full_text": False
                }
            }
            
            response = requests.post(
                api_url,
                headers=headers,
                json=payload,
                timeout=kwargs.get('timeout', 60)
            )
            
            response.raise_for_status()
            result = response.json()
            
            # Parse response
            if isinstance(result, list) and len(result) > 0:
                content = result[0].get('generated_text', '')
            elif isinstance(result, dict):
                content = result.get('generated_text', str(result))
            else:
                content = str(result)
            
            if not content:
                logger.warning("HuggingFace returned empty content")
            
            logger.info(f"HuggingFace response received | Length: {len(content)}")
            
            return LLMResponse(
                content=content,
                model=model,
                provider="huggingface",
                tokens_used={},  # HF doesn't provide token counts
                finish_reason="stop",
                metadata={}
            )
            
        except requests.exceptions.RequestException as e:
            logger.error(f"HuggingFace API call failed: {str(e)}", exc_info=True)
            raise LLMGenerationError(
                f"Failed to generate response with HuggingFace: {str(e)}"
            ) from e


# ==================== MAIN FACTORY ====================

class LLMFactory:
    """
    Production-ready LLM factory with unified interface.
    
    Features:
        - Automatic provider selection from settings
        - Client caching (singleton per provider)
        - Retry logic built-in
        - Comprehensive error handling
        - Response validation
    
    Example:
        # Create client
        client = LLMFactory.create_client("groq")
        
        # Generate response
        response = client.generate_from_prompt(
            prompt="Explain photosynthesis",
            system_message="You are a biology teacher"
        )
        
        print(response.content)
        print(f"Used {response.tokens_used['total_tokens']} tokens")
    """
    
    # Client cache (singleton per provider)
    _client_cache: Dict[str, BaseLLMClient] = {}
    
    @classmethod
    def create_client(
        cls,
        provider: Optional[str] = None,
        force_new: bool = False
    ) -> BaseLLMClient:
        """
        Create or retrieve LLM client for provider.
        
        Args:
            provider: Provider name ('groq', 'anthropic', 'openai', 'huggingface')
            force_new: If True, create new client even if cached
            
        Returns:
            Provider-specific client instance
            
        Raises:
            LLMConfigError: If provider is invalid or not configured
        """
        # Use default provider if not specified
        if provider is None:
            provider = settings.llm.default_provider.value
        
        # Check cache
        if not force_new and provider in cls._client_cache:
            logger.debug(f"Using cached {provider} client")
            return cls._client_cache[provider]
        
        # Validate provider
        try:
            provider_enum = LLMProvider(provider.lower())
        except ValueError:
            valid = [p.value for p in LLMProvider]
            raise LLMConfigError(
                f"Invalid provider: {provider}. Valid options: {valid}"
            )
        
        # Get API key
        api_key = settings.llm.get_api_key(provider_enum)
        if not api_key:
            raise LLMConfigError(
                f"No API key configured for {provider}. "
                f"Set {provider.upper()}_API_KEY in environment."
            )
        
        logger.info(f"Creating {provider} client...")
        
        # Create appropriate client
        try:
            if provider == LLMProvider.GROQ.value:
                client = GroqClient(provider, api_key)
            elif provider == LLMProvider.ANTHROPIC.value:
                client = AnthropicClient(provider, api_key)
            elif provider == LLMProvider.OPENAI.value:
                client = OpenAIClient(provider, api_key)
            elif provider == LLMProvider.HUGGINGFACE.value:
                client = HuggingFaceClient(provider, api_key)
            else:
                raise LLMConfigError(f"Unsupported provider: {provider}")
            
            # Cache it
            cls._client_cache[provider] = client
            
            logger.info(f"{provider} client created successfully")
            return client
            
        except Exception as e:
            logger.error(f"Failed to create {provider} client: {e}", exc_info=True)
            raise
    
    @classmethod
    def get_default_client(cls) -> BaseLLMClient:
        """Get client for default provider from settings"""
        return cls.create_client()
    
    @classmethod
    def clear_cache(cls) -> None:
        """Clear all cached clients"""
        logger.info("Clearing LLM client cache")
        cls._client_cache.clear()
    
    @classmethod
    def get_cache_stats(cls) -> Dict[str, Any]:
        """Get cache statistics"""
        return {
            'cached_providers': list(cls._client_cache.keys()),
            'cache_size': len(cls._client_cache)
        }


# ==================== CONVENIENCE FUNCTIONS ====================

def generate_text(
    prompt: str,
    system_message: Optional[str] = None,
    provider: Optional[str] = None,
    **kwargs
) -> str:
    """
    Convenience function for quick text generation.
    
    Args:
        prompt: User prompt
        system_message: Optional system message
        provider: LLM provider (uses default if None)
        **kwargs: Additional generation parameters
        
    Returns:
        Generated text string
    
    Example:
        text = generate_text(
            prompt="What causes tomato blight?",
            system_message="You are an agricultural expert"
        )
    """
    client = LLMFactory.create_client(provider)
    response = client.generate_from_prompt(
        prompt=prompt,
        system_message=system_message,
        **kwargs
    )
    return response.content


# ==================== TESTING ====================

def test_llm_factory():
    """Test LLM factory functionality"""
    print("🧪 Testing LLMFactory...\n")
    
    # Test client creation
    print("1. Testing client creation...")
    try:
        client = LLMFactory.get_default_client()
        print(f"   ✅ Created {client.provider} client")
        print(f"   Model: {client.config.text_model}")
    except Exception as e:
        print(f"   ❌ Failed: {e}")
        return
    
    # Test generation
    print("\n2. Testing text generation...")
    try:
        response = client.generate_from_prompt(
            prompt="Explain photosynthesis in one sentence.",
            system_message="You are a biology teacher.",
            max_tokens=100
        )
        print(f"   ✅ Generated response")
        print(f"   Content: {response.content[:100]}...")
        print(f"   Tokens: {response.tokens_used.get('total_tokens', 'N/A')}")
    except Exception as e:
        print(f"   ❌ Failed: {e}")
    
    # Test cache
    print("\n3. Testing cache...")
    stats = LLMFactory.get_cache_stats()
    print(f"   Cached providers: {stats['cached_providers']}")


if __name__ == "__main__":
    test_llm_factory()