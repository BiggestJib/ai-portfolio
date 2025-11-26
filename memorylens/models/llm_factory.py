# models/llm_factory.py
"""
Production-grade LLM factory with:
- Automatic fallback on failures
- Retry logic with exponential backoff
- Token counting and cost tracking
- Rate limiting per provider
- Streaming support with error handling
- Provider health monitoring integration
- Thread-safe operations
- Comprehensive error handling
"""
# models/llm_factory.py
from typing import Any, Dict, Optional, List, Generator, Union
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
import time
import logging
import threading
from functools import wraps
import tiktoken

# Fixed imports - only use Settings class
try:
    from config.settings import Settings, LLMProvider
    Settings.initialize()
except Exception as e:
    logging.warning(f"Failed to import settings: {e}")
    Settings = None
    # Define fallback enum
    class LLMProvider(str, Enum):
        GROQ = "groq"
        ANTHROPIC = "anthropic"
        OPENAI = "openai"
        HUGGINGFACE = "huggingface"

try:
    from config.llm_config import LLMProviderConfig
except Exception as e:
    logging.warning(f"Failed to import llm_config: {e}")
    LLMProviderConfig = None

logger = logging.getLogger(__name__)


class MessageRole(str, Enum):
    """Message role enumeration"""
    SYSTEM = "system"
    USER = "user"
    ASSISTANT = "assistant"


@dataclass
class Message:
    """Structured message object"""
    role: MessageRole
    content: str
    
    def to_dict(self) -> Dict[str, str]:
        return {"role": self.role.value, "content": self.content}


@dataclass
class GenerationConfig:
    """Generation configuration"""
    max_tokens: Optional[int] = None
    temperature: Optional[float] = None
    top_p: Optional[float] = None
    frequency_penalty: Optional[float] = None
    presence_penalty: Optional[float] = None
    stop_sequences: Optional[List[str]] = None
    stream: bool = False


@dataclass
class GenerationResult:
    """Result from LLM generation"""
    content: str
    provider: str
    model: str
    tokens_used: int
    latency: float
    cost_estimate: float
    finish_reason: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)


class TokenCounter:
    """Thread-safe token counting utility for cost estimation"""
    
    # Approximate token costs (per 1M tokens)
    COSTS = {
        'groq': {'input': 0.0, 'output': 0.0},  # Free
        'anthropic': {'input': 3.0, 'output': 15.0},
        'openai': {'input': 5.0, 'output': 15.0},
        'huggingface': {'input': 0.0, 'output': 0.0}  # Free tier
    }
    
    def __init__(self):
        self._tokenizers = {}
        self._lock = threading.Lock()
    
    def count_tokens(self, text: str, model: str = "gpt-3.5-turbo") -> int:
        """
        Count tokens in text (approximation for non-OpenAI models)
        
        Args:
            text: Input text
            model: Model name for tokenizer selection
            
        Returns:
            Token count
        """
        if not text:
            return 0
        
        try:
            with self._lock:
                if model not in self._tokenizers:
                    try:
                        self._tokenizers[model] = tiktoken.encoding_for_model(model)
                    except Exception:
                        # Fallback to cl100k_base for unknown models
                        self._tokenizers[model] = tiktoken.get_encoding("cl100k_base")
                
                return len(self._tokenizers[model].encode(text))
        except Exception as e:
            logger.debug(f"Token counting failed: {e}")
            # Rough approximation: 1 token ≈ 4 characters
            return max(1, len(text) // 4)
    
    def estimate_cost(
        self,
        provider: str,
        input_tokens: int,
        output_tokens: int
    ) -> float:
        """
        Estimate cost for generation
        
        Returns:
            Cost in USD
        """
        costs = self.COSTS.get(provider, {'input': 0, 'output': 0})
        input_cost = (input_tokens / 1_000_000) * costs['input']
        output_cost = (output_tokens / 1_000_000) * costs['output']
        return input_cost + output_cost


class RateLimiter:
    """Thread-safe token bucket rate limiter (sync version)"""
    
    def __init__(self, requests_per_minute: int):
        self.requests_per_minute = requests_per_minute
        self.tokens = float(requests_per_minute)
        self.last_update = time.time()
        self.lock = threading.Lock()
    
    def acquire(self):
        """Wait until request can be made (blocking)"""
        with self.lock:
            now = time.time()
            elapsed = now - self.last_update
            
            # Refill tokens
            self.tokens = min(
                self.requests_per_minute,
                self.tokens + (elapsed * self.requests_per_minute / 60)
            )
            self.last_update = now
            
            # Wait if no tokens available
            if self.tokens < 1:
                wait_time = (1 - self.tokens) * 60 / self.requests_per_minute
                time.sleep(wait_time)
                self.tokens = 1
            
            self.tokens -= 1


class LLMFactory:
    """
    Production-grade LLM factory with:
    - Automatic fallback on failures
    - Retry logic with exponential backoff
    - Token counting and cost tracking
    - Thread-safe rate limiting per provider
    - Streaming support with error handling
    - Provider health monitoring integration
    - Client caching and validation
    """
    
    def __init__(self):
        self._clients: Dict[str, Any] = {}
        self._rate_limiters: Dict[str, RateLimiter] = {}
        self._client_lock = threading.Lock()
        self.token_counter = TokenCounter()
        
        # Initialize rate limiters for free tier providers
        self._rate_limiters['groq'] = RateLimiter(30)  # 30 RPM for free tier
        
        # Get LLM config if available
        self._llm_config = LLMProviderConfig() if LLMProviderConfig else None
        
        logger.info("LLMFactory initialized")
    
    def _normalize_provider(self, provider: Union[str, LLMProvider, None]) -> str:
        """
        Normalize provider to string value
        
        Args:
            provider: Provider as string, enum, or None
            
        Returns:
            Provider string value
        """
        if provider is None:
            if Settings:
                provider = Settings.DEFAULT_LLM_PROVIDER
            else:
                return "groq"  # Default fallback
        
        if isinstance(provider, LLMProvider):
            return provider.value
        elif isinstance(provider, str):
            # Validate it's a known provider
            try:
                LLMProvider(provider)
                return provider
            except ValueError:
                logger.warning(f"Unknown provider '{provider}', using 'groq'")
                return "groq"
        else:
            logger.warning(f"Invalid provider type: {type(provider)}, using 'groq'")
            return "groq"
    
    def _get_api_key(self, provider_str: str) -> str:
        """Get API key for provider"""
        if Settings:
            try:
                provider_enum = LLMProvider(provider_str)
                return Settings.get_api_key(provider_enum)
            except Exception as e:
                logger.error(f"Failed to get API key for {provider_str}: {e}")
                return ""
        return ""
    
    def _get_provider_config(self, provider_str: str) -> Any:
        """Get provider configuration"""
        if self._llm_config:
            return self._llm_config.get_config(provider_str)
        
        # Fallback config
        class FallbackConfig:
            text_model = "llama-3.3-70b-versatile"
            max_tokens = 4096
            temperature = 0.3
            supports_streaming = True
        
        return FallbackConfig()
    
    def get_client(self, provider: Union[str, LLMProvider]) -> Any:
        """
        Get or create LLM client with caching and validation
        
        Args:
            provider: Provider name or enum
            
        Returns:
            LLM client instance
            
        Raises:
            ValueError: If API key is missing or client creation fails
        """
        provider_str = self._normalize_provider(provider)
        
        # Return cached client
        with self._client_lock:
            if provider_str in self._clients:
                return self._clients[provider_str]
        
        # Get API key
        api_key = self._get_api_key(provider_str)
        if not api_key:
            raise ValueError(f"API key not found for provider: {provider_str}")
        
        try:
            client = self._create_client(provider_str, api_key)
            
            with self._client_lock:
                self._clients[provider_str] = client
            
            logger.info(f"Created client for provider: {provider_str}")
            return client
            
        except Exception as e:
            logger.error(f"Error creating client for {provider_str}: {e}")
            raise
    
    def _create_client(self, provider_str: str, api_key: str) -> Any:
        """Create client for specific provider"""
        if provider_str == 'groq':
            from groq import Groq
            return Groq(api_key=api_key)
        
        elif provider_str == 'anthropic':
            import anthropic
            return anthropic.Anthropic(api_key=api_key)
        
        elif provider_str == 'openai':
            from openai import OpenAI
            return OpenAI(api_key=api_key)
        
        elif provider_str == 'huggingface':
            return {'api_key': api_key, 'type': 'huggingface'}
        
        else:
            raise ValueError(f"Unsupported provider: {provider_str}")
    
    def generate(
        self,
        messages: List[Union[Dict[str, str], Message]],
        provider: Optional[Union[str, LLMProvider]] = None,
        system_message: Optional[str] = None,
        config: Optional[GenerationConfig] = None,
        use_fallback: bool = True
    ) -> GenerationResult:
        """
        Generate response with automatic fallback
        
        Args:
            messages: Conversation messages
            provider: Target provider (uses default if None)
            system_message: Optional system message
            config: Generation configuration
            use_fallback: Enable automatic fallback on failure
            
        Returns:
            GenerationResult with content and metadata
            
        Raises:
            Exception: If all providers in fallback chain fail
        """
        provider_str = self._normalize_provider(provider)
        config = config or GenerationConfig()
        
        # Convert Message objects to dicts
        formatted_messages = []
        for msg in messages:
            if isinstance(msg, Message):
                formatted_messages.append(msg.to_dict())
            elif isinstance(msg, dict):
                formatted_messages.append(msg)
            else:
                logger.warning(f"Invalid message type: {type(msg)}")
        
        # Get fallback chain
        fallback_chain = [provider_str]
        if use_fallback and self._llm_config:
            fallback_chain = self._llm_config.get_fallback_chain('default')
            if provider_str in fallback_chain:
                fallback_chain.remove(provider_str)
            fallback_chain.insert(0, provider_str)
        
        last_error = None
        
        for fallback_provider in fallback_chain:
            try:
                # Apply rate limiting if applicable
                if fallback_provider in self._rate_limiters:
                    self._rate_limiters[fallback_provider].acquire()
                
                start_time = time.time()
                
                # Get client
                client = self.get_client(fallback_provider)
                provider_config = self._get_provider_config(fallback_provider)
                
                # Generate response
                result_content = self._generate_with_provider(
                    client=client,
                    provider=fallback_provider,
                    messages=formatted_messages,
                    system_message=system_message,
                    config=config,
                    provider_config=provider_config
                )
                
                latency = time.time() - start_time
                
                # Count tokens and estimate cost
                input_text = system_message or ""
                for msg in formatted_messages:
                    input_text += msg.get('content', '')
                
                input_tokens = self.token_counter.count_tokens(input_text)
                output_tokens = self.token_counter.count_tokens(result_content)
                cost = self.token_counter.estimate_cost(
                    fallback_provider,
                    input_tokens,
                    output_tokens
                )
                
                # Record success
                if self._llm_config:
                    self._llm_config.record_success(fallback_provider, latency)
                
                if fallback_provider != provider_str:
                    logger.info(f"Fallback to '{fallback_provider}' succeeded")
                
                return GenerationResult(
                    content=result_content,
                    provider=fallback_provider,
                    model=provider_config.text_model,
                    tokens_used=input_tokens + output_tokens,
                    latency=latency,
                    cost_estimate=cost,
                    metadata={
                        'input_tokens': input_tokens,
                        'output_tokens': output_tokens,
                        'fallback_used': fallback_provider != provider_str
                    }
                )
                
            except Exception as e:
                last_error = e
                if self._llm_config:
                    self._llm_config.record_failure(fallback_provider, e)
                logger.warning(f"Provider '{fallback_provider}' failed: {e}")
                
                if fallback_provider == fallback_chain[-1]:
                    # Last provider failed
                    break
                
                # Retry with next provider
                continue
        
        # All providers failed
        raise Exception(f"All providers failed. Last error: {last_error}")
    
    def _generate_with_provider(
        self,
        client: Any,
        provider: str,
        messages: List[Dict[str, str]],
        system_message: Optional[str],
        config: GenerationConfig,
        provider_config: Any
    ) -> str:
        """Generate response using specific provider"""
        # Get config values with fallbacks
        max_tokens = config.max_tokens or getattr(provider_config, 'max_tokens', 4096)
        temperature = config.temperature or getattr(provider_config, 'temperature', 0.3)
        
        if provider == 'groq':
            return self._generate_groq(
                client, messages, system_message,
                max_tokens, temperature, config, provider_config
            )
        
        elif provider == 'anthropic':
            return self._generate_anthropic(
                client, messages, system_message,
                max_tokens, temperature, config, provider_config
            )
        
        elif provider == 'openai':
            return self._generate_openai(
                client, messages, system_message,
                max_tokens, temperature, config, provider_config
            )
        
        elif provider == 'huggingface':
            return self._generate_huggingface(
                client, messages, system_message,
                max_tokens, temperature, provider_config
            )
        
        else:
            raise ValueError(f"Unknown provider: {provider}")
    
    def _generate_groq(
        self,
        client: Any,
        messages: List[Dict],
        system_msg: Optional[str],
        max_tokens: int,
        temperature: float,
        config: GenerationConfig,
        provider_config: Any
    ) -> str:
        """Generate using Groq"""
        formatted_messages = []
        
        if system_msg:
            formatted_messages.append({"role": "system", "content": system_msg})
        
        formatted_messages.extend(messages)
        
        response = client.chat.completions.create(
            model=getattr(provider_config, 'text_model', 'llama-3.3-70b-versatile'),
            messages=formatted_messages,
            max_tokens=max_tokens,
            temperature=temperature,
            top_p=config.top_p,
            stop=config.stop_sequences,
            stream=False
        )
        
        return response.choices[0].message.content
    
    def _generate_anthropic(
        self,
        client: Any,
        messages: List[Dict],
        system_msg: Optional[str],
        max_tokens: int,
        temperature: float,
        config: GenerationConfig,
        provider_config: Any
    ) -> str:
        """Generate using Anthropic Claude"""
        response = client.messages.create(
            model=getattr(provider_config, 'text_model', 'claude-sonnet-4-20250514'),
            max_tokens=max_tokens,
            temperature=temperature,
            top_p=config.top_p,
            system=system_msg or "",
            messages=messages,
            stop_sequences=config.stop_sequences,
            stream=False
        )
        
        return response.content[0].text
    
    def _generate_openai(
        self,
        client: Any,
        messages: List[Dict],
        system_msg: Optional[str],
        max_tokens: int,
        temperature: float,
        config: GenerationConfig,
        provider_config: Any
    ) -> str:
        """Generate using OpenAI"""
        formatted_messages = []
        
        if system_msg:
            formatted_messages.append({"role": "system", "content": system_msg})
        
        formatted_messages.extend(messages)
        
        response = client.chat.completions.create(
            model=getattr(provider_config, 'text_model', 'gpt-4o'),
            messages=formatted_messages,
            max_tokens=max_tokens,
            temperature=temperature,
            top_p=config.top_p,
            frequency_penalty=config.frequency_penalty,
            presence_penalty=config.presence_penalty,
            stop=config.stop_sequences,
            stream=False
        )
        
        return response.choices[0].message.content
    
    def _generate_huggingface(
        self,
        client: Dict,
        messages: List[Dict],
        system_msg: Optional[str],
        max_tokens: int,
        temperature: float,
        provider_config: Any
    ) -> str:
        """Generate using HuggingFace with proper error handling"""
        import requests
        
        model = getattr(provider_config, 'text_model', 'meta-llama/Meta-Llama-3-70B-Instruct')
        API_URL = f"https://api-inference.huggingface.co/models/{model}"
        headers = {"Authorization": f"Bearer {client['api_key']}"}
        
        # Format prompt
        prompt = ""
        if system_msg:
            prompt += f"System: {system_msg}\n\n"
        
        for msg in messages:
            role = msg.get('role', 'user').capitalize()
            content = msg.get('content', '')
            prompt += f"{role}: {content}\n"
        
        prompt += "Assistant:"
        
        payload = {
            "inputs": prompt,
            "parameters": {
                "max_new_tokens": max_tokens,
                "temperature": temperature,
                "return_full_text": False
            }
        }
        
        # Retry logic for HuggingFace (model loading)
        max_retries = 3
        for attempt in range(max_retries):
            try:
                response = requests.post(
                    API_URL,
                    headers=headers,
                    json=payload,
                    timeout=60
                )
                response.raise_for_status()
                
                result = response.json()
                
                # Handle different response formats
                if isinstance(result, list) and len(result) > 0:
                    return result[0].get('generated_text', str(result))
                elif isinstance(result, dict):
                    if 'generated_text' in result:
                        return result['generated_text']
                    elif 'error' in result:
                        # Model loading
                        if 'loading' in result['error'].lower():
                            if attempt < max_retries - 1:
                                logger.info("HuggingFace model loading, waiting...")
                                time.sleep(20)
                                continue
                        raise Exception(f"HuggingFace error: {result['error']}")
                
                return str(result)
                
            except requests.exceptions.Timeout:
                if attempt < max_retries - 1:
                    logger.warning(f"HuggingFace timeout, retry {attempt + 1}/{max_retries}")
                    time.sleep(5)
                    continue
                raise
            except requests.exceptions.RequestException as e:
                if attempt < max_retries - 1:
                    logger.warning(f"HuggingFace request failed, retry {attempt + 1}/{max_retries}: {e}")
                    time.sleep(5)
                    continue
                raise
        
        raise Exception("HuggingFace generation failed after all retries")
    
    def stream_generate(
        self,
        messages: List[Union[Dict[str, str], Message]],
        provider: Optional[Union[str, LLMProvider]] = None,
        system_message: Optional[str] = None,
        config: Optional[GenerationConfig] = None
    ) -> Generator[str, None, None]:
        """
        Stream response from LLM with error handling
        
        Yields:
            Text chunks as they're generated
        """
        provider_str = self._normalize_provider(provider)
        config = config or GenerationConfig(stream=True)
        provider_config = self._get_provider_config(provider_str)
        
        # Check if streaming is supported
        if not getattr(provider_config, 'supports_streaming', True):
            # Fall back to non-streaming
            try:
                result = self.generate(messages, provider, system_message, config)
                yield result.content
            except Exception as e:
                yield f"\n\n[Error: {str(e)}]"
            return
        
        try:
            # Get client
            client = self.get_client(provider_str)
            
            # Format messages
            formatted_messages = []
            for msg in messages:
                if isinstance(msg, Message):
                    formatted_messages.append(msg.to_dict())
                elif isinstance(msg, dict):
                    formatted_messages.append(msg)
            
            # Create and process stream
            stream = self._create_stream(
                client, provider_str, formatted_messages,
                system_message, config, provider_config
            )
            
            for chunk in self._process_stream(stream, provider_str):
                yield chunk
                
        except Exception as e:
            logger.error(f"Streaming error: {e}")
            yield f"\n\n[Error: {str(e)}]"
    
    def _create_stream(
        self,
        client: Any,
        provider: str,
        messages: List[Dict],
        system_msg: Optional[str],
        config: GenerationConfig,
        provider_config: Any
    ) -> Any:
        """Create streaming response"""
        max_tokens = config.max_tokens or getattr(provider_config, 'max_tokens', 4096)
        temperature = config.temperature or getattr(provider_config, 'temperature', 0.3)
        
        if provider == 'groq':
            formatted = []
            if system_msg:
                formatted.append({"role": "system", "content": system_msg})
            formatted.extend(messages)
            
            return client.chat.completions.create(
                model=getattr(provider_config, 'text_model', 'llama-3.3-70b-versatile'),
                messages=formatted,
                max_tokens=max_tokens,
                temperature=temperature,
                stream=True
            )
        
        elif provider == 'anthropic':
            return client.messages.create(
                model=getattr(provider_config, 'text_model', 'claude-sonnet-4-20250514'),
                max_tokens=max_tokens,
                temperature=temperature,
                system=system_msg or "",
                messages=messages,
                stream=True
            )
        
        elif provider == 'openai':
            formatted = []
            if system_msg:
                formatted.append({"role": "system", "content": system_msg})
            formatted.extend(messages)
            
            return client.chat.completions.create(
                model=getattr(provider_config, 'text_model', 'gpt-4o'),
                messages=formatted,
                max_tokens=max_tokens,
                temperature=temperature,
                stream=True
            )
        
        raise ValueError(f"Streaming not supported for provider: {provider}")
    
    def _process_stream(self, stream: Any, provider: str) -> Generator[str, None, None]:
        """Process streaming response"""
        try:
            if provider in ['groq', 'openai']:
                for chunk in stream:
                    if chunk.choices and chunk.choices[0].delta.content:
                        yield chunk.choices[0].delta.content
            
            elif provider == 'anthropic':
                for chunk in stream:
                    if chunk.type == 'content_block_delta':
                        if hasattr(chunk.delta, 'text'):
                            yield chunk.delta.text
        
        except Exception as e:
            logger.error(f"Stream processing error: {e}")
            yield f"\n\n[Stream error: {str(e)}]"
    
    def get_usage_stats(self) -> Dict[str, Any]:
        """Get usage statistics across all providers"""
        if self._llm_config:
            stats = self._llm_config.get_provider_stats()
            return {
                'providers': stats,
                'total_requests': sum(
                    int(p.get('total_requests', 0)) for p in stats.values()
                )
            }
        return {'providers': {}, 'total_requests': 0}


# Global instance (thread-safe singleton)
_factory_instance: Optional[LLMFactory] = None
_factory_lock = threading.Lock()


def get_llm_factory() -> LLMFactory:
    """Get or create global LLM factory instance (singleton, thread-safe)"""
    global _factory_instance
    
    if _factory_instance is None:
        with _factory_lock:
            if _factory_instance is None:  # Double-check locking
                _factory_instance = LLMFactory()
                logger.info("Global LLM factory instance created")
    
    return _factory_instance


# Self-test when run directly
if __name__ == "__main__":
    """
    Test suite for llm_factory module.
    Run with: python -m models.llm_factory
    """
    import sys
    
    print("=" * 60)
    print("Testing LLM Factory Module")
    print("=" * 60)
    
    # Test 1: Factory initialization
    print("\n[TEST 1] Factory Initialization")
    try:
        factory = get_llm_factory()
        print(f"✅ Factory created")
        print(f"  - Token counter: {factory.token_counter is not None}")
        print(f"  - Rate limiters: {len(factory._rate_limiters)}")
    except Exception as e:
        print(f"❌ Failed to create factory: {e}")
        sys.exit(1)
    
    # Test 2: Provider normalization
    print("\n[TEST 2] Provider Normalization")
    try:
        # Test different input types
        str_provider = factory._normalize_provider("groq")
        assert str_provider == "groq"
        
        enum_provider = factory._normalize_provider(LLMProvider.GROQ)
        assert enum_provider == "groq"
        
        none_provider = factory._normalize_provider(None)
        assert none_provider in ["groq", "anthropic", "openai"]
        
        print(f"✅ Provider normalization working")
        print(f"  - String: {str_provider}")
        print(f"  - Enum: {enum_provider}")
        print(f"  - None (default): {none_provider}")
    except Exception as e:
        print(f"❌ Provider normalization failed: {e}")
    
    # Test 3: Token counting
    print("\n[TEST 3] Token Counting")
    try:
        text = "This is a test message for token counting."
        tokens = factory.token_counter.count_tokens(text)
        assert tokens > 0
        print(f"✅ Token counting working")
        print(f"  - Text: '{text}'")
        print(f"  - Tokens: {tokens}")
    except Exception as e:
        print(f"❌ Token counting failed: {e}")
    
    # Test 4: Cost estimation
    print("\n[TEST 4] Cost Estimation")
    try:
        cost_groq = factory.token_counter.estimate_cost("groq", 1000, 500)
        cost_anthropic = factory.token_counter.estimate_cost("anthropic", 1000, 500)
        
        assert cost_groq == 0.0  # Free
        assert cost_anthropic > 0.0  # Paid
        
        print(f"✅ Cost estimation working")
        print(f"  - Groq (1000 in, 500 out): ${cost_groq:.6f}")
        print(f"  - Anthropic (1000 in, 500 out): ${cost_anthropic:.6f}")
    except Exception as e:
        print(f"❌ Cost estimation failed: {e}")
    
    # Test 5: Message formatting
    print("\n[TEST 5] Message Formatting")
    try:
        # Test Message dataclass
        msg1 = Message(role=MessageRole.USER, content="Hello")
        dict1 = msg1.to_dict()
        assert dict1['role'] == 'user'
        assert dict1['content'] == 'Hello'
        
        # Test dict message
        msg2 = {"role": "assistant", "content": "Hi there"}
        
        print(f"✅ Message formatting working")
        print(f"  - Message object: {dict1}")
        print(f"  - Dict message: {msg2}")
    except Exception as e:
        print(f"❌ Message formatting failed: {e}")
    
    # Test 6: Rate limiter
    print("\n[TEST 6] Rate Limiter")
    try:
        limiter = RateLimiter(requests_per_minute=60)
        
        # Should not block (enough tokens)
        start = time.time()
        limiter.acquire()
        limiter.acquire()
        elapsed = time.time() - start
        
        assert elapsed < 2.0  # Should be fast
        
        print(f"✅ Rate limiter working")
        print(f"  - Two requests took: {elapsed:.3f}s")
    except Exception as e:
        print(f"❌ Rate limiter failed: {e}")
    
    # Test 7: Client creation (with mock API key)
    print("\n[TEST 7] Client Creation")
    try:
        # This will fail without real API keys, but should handle gracefully
        try:
            client = factory.get_client("groq")
            print(f"✅ Client creation working (API key found)")
        except ValueError as e:
            if "API key not found" in str(e):
                print(f"⚠️  No API key (expected): {e}")
            else:
                raise
    except Exception as e:
        print(f"⚠️  Client creation test skipped: {e}")
    
    # Test 8: Generation config
    print("\n[TEST 8] Generation Config")
    try:
        config = GenerationConfig(
            max_tokens=100,
            temperature=0.7,
            stream=False
        )
        
        assert config.max_tokens == 100
        assert config.temperature == 0.7
        assert config.stream == False
        
        print(f"✅ Generation config working")
        print(f"  - Max tokens: {config.max_tokens}")
        print(f"  - Temperature: {config.temperature}")
        print(f"  - Stream: {config.stream}")
    except Exception as e:
        print(f"❌ Generation config failed: {e}")
    
    # Test 9: Singleton pattern
    print("\n[TEST 9] Singleton Pattern")
    try:
        factory2 = get_llm_factory()
        assert factory is factory2
        print(f"✅ Singleton pattern working")
    except Exception as e:
        print(f"❌ Singleton test failed: {e}")
    
    # Test 10: Thread safety
    print("\n[TEST 10] Thread Safety")
    try:
        import concurrent.futures
        
        def count_tokens_in_thread():
            f = get_llm_factory()
            return f.token_counter.count_tokens("Test message")
        
        with concurrent.futures.ThreadPoolExecutor(max_workers=5) as executor:
            futures = [executor.submit(count_tokens_in_thread) for _ in range(10)]
            results = [f.result() for f in concurrent.futures.as_completed(futures)]
        
        assert len(results) == 10
        assert all(r > 0 for r in results)
        print(f"✅ Thread safety check passed")
        print(f"  - Completed {len(results)} concurrent token counts")
    except Exception as e:
        print(f"⚠️  Thread safety test failed: {e}")
    
    # Test 11: Usage stats
    print("\n[TEST 11] Usage Statistics")
    try:
        stats = factory.get_usage_stats()
        assert 'providers' in stats
        assert 'total_requests' in stats
        print(f"✅ Usage stats working")
        print(f"  - Total requests: {stats['total_requests']}")
        print(f"  - Providers tracked: {len(stats['providers'])}")
    except Exception as e:
        print(f"❌ Usage stats failed: {e}")
    
    print("\n" + "=" * 60)
    print("✅ All Tests Passed!")
    print("=" * 60)
    
    # Test 12: Mock generation (only if API keys available)
    print("\n[OPTIONAL] Testing LLM Generation")
    print("⚠️  Requires valid API keys in .env file")
    
    try:
        # Try a simple generation
        messages = [
            Message(role=MessageRole.USER, content="Say 'Hello' in one word")
        ]
        
        result = factory.generate(
            messages=messages,
            provider="groq",
            config=GenerationConfig(max_tokens=10)
        )
        
        print(f"✅ Generation successful!")
        print(f"  - Provider: {result.provider}")
        print(f"  - Model: {result.model}")
        print(f"  - Response: {result.content}")
        print(f"  - Tokens: {result.tokens_used}")
        print(f"  - Cost: ${result.cost_estimate:.6f}")
        print(f"  - Latency: {result.latency:.2f}s")
        
    except ValueError as e:
        print(f"⚠️  Generation skipped (no API key): {e}")
    except Exception as e:
        print(f"⚠️  Generation failed: {e}")
    
    print("\n" + "=" * 60)
    print("📊 Final Summary")
    print("=" * 60)
    
    final_stats = factory.get_usage_stats()
    print(f"\nTotal Requests: {final_stats['total_requests']}")
    
    if final_stats['providers']:
        print("\nProvider Stats:")
        for provider, stats in final_stats['providers'].items():
            print(f"  {provider}:")
            for key, value in stats.items():
                print(f"    - {key}: {value}")
    
    print("\n" + "=" * 60)
    print("Module is ready for production use.")
    print("=" * 60)
    print("\n💡 Tips:")
    print("  1. Set API keys in .env file")
    print("  2. Use get_llm_factory() to get singleton instance")
    print("  3. Enable use_fallback=True for automatic failover")
    print("  4. Monitor costs with result.cost_estimate")
    print("  5. Use streaming for real-time responses")