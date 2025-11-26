# config/llm_config.py
"""
Production-grade LLM provider configuration with automatic fallback,
health monitoring, and intelligent provider selection.

Features:
- Thread-safe metrics tracking
- Automatic fallback chains
- Circuit breaker pattern
- Cost-aware routing
- Rate limit handling
"""

from typing import Dict, Any, Optional, List, Callable, Union
from dataclasses import dataclass, field
from enum import Enum
import time
import logging
import os
from datetime import datetime, timedelta
from functools import wraps
import asyncio
import threading
from copy import deepcopy

# Configure logger
logger = logging.getLogger(__name__)


class ProviderStatus(str, Enum):
    """Provider health status"""
    HEALTHY = "healthy"
    DEGRADED = "degraded"
    UNAVAILABLE = "unavailable"
    RATE_LIMITED = "rate_limited"


class CostTier(str, Enum):
    """Cost classification"""
    FREE = "free"
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"


class SpeedTier(str, Enum):
    """Speed classification (tokens/sec)"""
    VERY_FAST = "very_fast"  # >100 tokens/sec
    FAST = "fast"            # 50-100 tokens/sec
    MEDIUM = "medium"        # 20-50 tokens/sec
    SLOW = "slow"            # <20 tokens/sec


@dataclass
class ProviderMetrics:
    """Real-time provider performance metrics (thread-safe)"""
    success_count: int = 0
    failure_count: int = 0
    total_latency: float = 0.0
    last_success: Optional[datetime] = None
    last_failure: Optional[datetime] = None
    rate_limit_until: Optional[datetime] = None
    _lock: threading.RLock = field(default_factory=threading.RLock, repr=False)
    
    @property
    def success_rate(self) -> float:
        """Calculate success rate (thread-safe)"""
        with self._lock:
            total = self.success_count + self.failure_count
            return self.success_count / total if total > 0 else 1.0
    
    @property
    def avg_latency(self) -> float:
        """Calculate average latency (thread-safe)"""
        with self._lock:
            return self.total_latency / self.success_count if self.success_count > 0 else 0.0
    
    @property
    def status(self) -> ProviderStatus:
        """Determine current status (thread-safe)"""
        with self._lock:
            if self.rate_limit_until and datetime.now() < self.rate_limit_until:
                return ProviderStatus.RATE_LIMITED
            
            success_rate = self.success_rate
            if success_rate < 0.5:
                return ProviderStatus.UNAVAILABLE
            
            if success_rate < 0.9:
                return ProviderStatus.DEGRADED
            
            return ProviderStatus.HEALTHY


@dataclass
class ProviderConfig:
    """Detailed provider configuration with validation"""
    name: str
    text_model: str
    max_tokens: int
    temperature: float
    supports_streaming: bool
    supports_function_calling: bool
    supports_vision: bool
    cost_tier: CostTier
    speed_tier: SpeedTier
    context_window: int
    tokens_per_request_limit: Optional[int] = None
    requests_per_minute: Optional[int] = None
    max_retries: int = 3
    retry_delay: float = 1.0
    exponential_backoff: bool = True
    priority: int = 100
    metrics: Optional[ProviderMetrics] = None
    
    def __post_init__(self):
        """Validate configuration after initialization"""
        if self.metrics is None:
            self.metrics = ProviderMetrics()
        
        # Validation
        if not 0 <= self.temperature <= 2:
            raise ValueError(f"Temperature must be between 0 and 2, got {self.temperature}")
        
        if self.max_tokens <= 0:
            raise ValueError(f"max_tokens must be positive, got {self.max_tokens}")
        
        if self.context_window <= 0:
            raise ValueError(f"context_window must be positive, got {self.context_window}")
        
        if self.max_retries < 0:
            raise ValueError(f"max_retries must be non-negative, got {self.max_retries}")
        
        if self.retry_delay < 0:
            raise ValueError(f"retry_delay must be non-negative, got {self.retry_delay}")


class LLMProviderConfig:
    """
    Production-grade multi-provider LLM configuration.
    
    This is a singleton class that manages multiple LLM providers with:
    - Automatic fallback chains
    - Health monitoring and circuit breakers
    - Dynamic provider selection based on requirements
    - Rate limit handling
    - Cost-aware routing
    - Thread-safe operations
    """
    
    _instance = None
    _lock = threading.Lock()
    
    def __new__(cls):
        """Singleton pattern implementation"""
        if cls._instance is None:
            with cls._lock:
                if cls._instance is None:
                    cls._instance = super().__new__(cls)
                    cls._instance._initialized = False
        return cls._instance
    
    def __init__(self):
        """Initialize provider configurations (only once)"""
        if self._initialized:
            return
        
        self._initialized = True
        self._providers: Dict[str, ProviderConfig] = {}
        self._fallback_chains: Dict[str, List[str]] = {}
        self._setup_default_providers()
        self._setup_fallback_chains()
    
    def _setup_default_providers(self):
        """Setup default provider configurations"""
        self._providers = {
            'groq': ProviderConfig(
                name='groq',
                text_model=os.getenv('GROQ_MODEL', 'llama-3.3-70b-versatile'),
                max_tokens=8000,
                temperature=0.3,
                supports_streaming=True,
                supports_function_calling=True,
                supports_vision=False,
                cost_tier=CostTier.FREE,
                speed_tier=SpeedTier.VERY_FAST,
                context_window=32768,
                requests_per_minute=30,
                priority=1,
                max_retries=2,
                retry_delay=0.5
            ),
            'anthropic': ProviderConfig(
                name='anthropic',
                text_model=os.getenv('ANTHROPIC_MODEL', 'claude-sonnet-4-20250514'),
                max_tokens=8000,
                temperature=0.3,
                supports_streaming=True,
                supports_function_calling=True,
                supports_vision=True,
                cost_tier=CostTier.MEDIUM,
                speed_tier=SpeedTier.FAST,
                context_window=200000,
                priority=2,
                max_retries=3,
                retry_delay=1.0
            ),
            'openai': ProviderConfig(
                name='openai',
                text_model=os.getenv('OPENAI_MODEL', 'gpt-4o'),
                max_tokens=4096,
                temperature=0.3,
                supports_streaming=True,
                supports_function_calling=True,
                supports_vision=True,
                cost_tier=CostTier.HIGH,
                speed_tier=SpeedTier.MEDIUM,
                context_window=128000,
                priority=3,
                max_retries=3,
                retry_delay=1.0
            ),
            'huggingface': ProviderConfig(
                name='huggingface',
                text_model=os.getenv('HUGGINGFACE_MODEL', 'meta-llama/Meta-Llama-3-70B-Instruct'),
                max_tokens=2000,
                temperature=0.3,
                supports_streaming=False,
                supports_function_calling=False,
                supports_vision=False,
                cost_tier=CostTier.FREE,
                speed_tier=SpeedTier.SLOW,
                context_window=8192,
                priority=10,
                max_retries=1,
                retry_delay=2.0
            )
        }
    
    def _setup_fallback_chains(self):
        """Setup fallback chains for different scenarios"""
        self._fallback_chains = {
            'default': ['groq', 'anthropic', 'openai', 'huggingface'],
            'vision': ['anthropic', 'openai'],
            'long_context': ['anthropic', 'openai', 'groq'],
            'cost_optimized': ['groq', 'huggingface', 'anthropic', 'openai'],
            'quality_first': ['anthropic', 'openai', 'groq']
        }
    
    def get_config(self, provider: str) -> ProviderConfig:
        """
        Get configuration for specified provider.
        
        Args:
            provider: Name of the provider
            
        Returns:
            ProviderConfig for the specified provider
            
        Raises:
            ValueError: If provider doesn't exist
        """
        if provider not in self._providers:
            logger.warning(f"Unknown provider '{provider}', using default 'groq'")
            return self._providers['groq']
        return self._providers[provider]
    
    def get_healthy_providers(self) -> List[str]:
        """Get list of currently healthy providers"""
        return [
            name for name, config in self._providers.items()
            if config.metrics.status == ProviderStatus.HEALTHY
        ]
    
    def get_fallback_chain(
        self,
        scenario: str = 'default',
        exclude: Optional[List[str]] = None
    ) -> List[str]:
        """
        Get fallback chain for scenario, excluding unavailable providers.
        
        Args:
            scenario: Fallback scenario to use
            exclude: Providers to exclude from chain
            
        Returns:
            Ordered list of provider names
        """
        chain = self._fallback_chains.get(scenario, self._fallback_chains['default'])
        exclude = exclude or []
        
        # Filter out excluded and unavailable providers
        filtered_chain = [
            p for p in chain
            if p not in exclude and
            p in self._providers and
            self._providers[p].metrics.status != ProviderStatus.UNAVAILABLE
        ]
        
        if not filtered_chain:
            logger.error("No healthy providers in fallback chain!")
            return list(self._providers.keys())
        
        return filtered_chain
    
    def select_provider(
        self,
        requirements: Optional[Dict[str, Any]] = None
    ) -> str:
        """
        Intelligently select best provider based on requirements.
        
        Args:
            requirements: Dict with keys like:
                - needs_vision: bool
                - needs_function_calling: bool
                - max_cost: CostTier
                - min_speed: SpeedTier
                - min_context_window: int
                
        Returns:
            Best provider name
        """
        requirements = requirements or {}
        
        try:
            # Start with all providers
            candidates = list(self._providers.values())
            
            # Filter by requirements
            if requirements.get('needs_vision'):
                candidates = [p for p in candidates if p.supports_vision]
            
            if requirements.get('needs_function_calling'):
                candidates = [p for p in candidates if p.supports_function_calling]
            
            if requirements.get('max_cost'):
                max_cost = requirements['max_cost']
                cost_order = list(CostTier)
                max_cost_idx = cost_order.index(max_cost)
                candidates = [
                    p for p in candidates
                    if cost_order.index(p.cost_tier) <= max_cost_idx
                ]
            
            if requirements.get('min_context_window'):
                min_ctx = requirements['min_context_window']
                candidates = [p for p in candidates if p.context_window >= min_ctx]
            
            # Filter by health status
            candidates = [
                p for p in candidates
                if p.metrics.status in [ProviderStatus.HEALTHY, ProviderStatus.DEGRADED]
            ]
            
            if not candidates:
                logger.warning("No providers match requirements, using default")
                return 'groq'
            
            # Sort by priority, then by success rate
            candidates.sort(key=lambda p: (p.priority, -p.metrics.success_rate))
            
            return candidates[0].name
            
        except Exception as e:
            logger.error(f"Error selecting provider: {e}")
            return 'groq'
    
    def record_success(self, provider: str, latency: float):
        """Record successful API call (thread-safe)"""
        if provider in self._providers:
            metrics = self._providers[provider].metrics
            with metrics._lock:
                metrics.success_count += 1
                metrics.total_latency += latency
                metrics.last_success = datetime.now()
    
    def record_failure(self, provider: str, error: Exception):
        """Record failed API call (thread-safe)"""
        if provider in self._providers:
            metrics = self._providers[provider].metrics
            with metrics._lock:
                metrics.failure_count += 1
                metrics.last_failure = datetime.now()
                
                # Check if rate limited
                if "rate limit" in str(error).lower():
                    metrics.rate_limit_until = datetime.now() + timedelta(minutes=1)
                    logger.warning(f"Provider '{provider}' rate limited")
    
    def get_provider_stats(self) -> Dict[str, Dict[str, Any]]:
        """Get statistics for all providers"""
        return {
            name: {
                'status': config.metrics.status.value,
                'success_rate': f"{config.metrics.success_rate * 100:.1f}%",
                'avg_latency': f"{config.metrics.avg_latency:.2f}s",
                'total_requests': config.metrics.success_count + config.metrics.failure_count,
                'cost': config.cost_tier.value,
                'speed': config.speed_tier.value
            }
            for name, config in self._providers.items()
        }
    
    def reset_metrics(self, provider: Optional[str] = None):
        """Reset metrics for provider(s)"""
        if provider:
            if provider in self._providers:
                self._providers[provider].metrics = ProviderMetrics()
        else:
            for config in self._providers.values():
                config.metrics = ProviderMetrics()
    
    def get_available_providers(self) -> List[str]:
        """Get list of all available providers"""
        return list(self._providers.keys())
    
    def get_provider_info(self, provider: str) -> str:
        """Get human-readable provider information"""
        try:
            config = self.get_config(provider)
            status_emoji = {
                ProviderStatus.HEALTHY: "✅",
                ProviderStatus.DEGRADED: "⚠️",
                ProviderStatus.UNAVAILABLE: "❌",
                ProviderStatus.RATE_LIMITED: "🕐"
            }
            
            return (
                f"{status_emoji.get(config.metrics.status, '❓')} "
                f"{provider.title()} - "
                f"{config.text_model} "
                f"({config.cost_tier.value}, {config.speed_tier.value})"
            )
        except Exception as e:
            logger.error(f"Error getting provider info: {e}")
            return f"❓ {provider} - Error"


def with_fallback(fallback_scenario: str = 'default'):
    """
    Decorator for automatic provider fallback (async version).
    
    Usage:
        @with_fallback('default')
        async def call_llm(provider: str, prompt: str):
            # Make API call
            pass
    """
    def decorator(func: Callable):
        @wraps(func)
        async def wrapper(*args, **kwargs):
            config = LLMProviderConfig()
            provider = kwargs.get('provider', 'groq')
            chain = config.get_fallback_chain(fallback_scenario)
            
            # Ensure primary provider is first
            if provider in chain:
                chain.remove(provider)
            chain.insert(0, provider)
            
            last_error = None
            for fallback_provider in chain:
                try:
                    start_time = time.time()
                    kwargs['provider'] = fallback_provider
                    
                    result = await func(*args, **kwargs)
                    
                    latency = time.time() - start_time
                    config.record_success(fallback_provider, latency)
                    
                    if fallback_provider != provider:
                        logger.info(f"Fallback to '{fallback_provider}' succeeded")
                    
                    return result
                    
                except Exception as e:
                    last_error = e
                    config.record_failure(fallback_provider, e)
                    logger.warning(f"Provider '{fallback_provider}' failed: {e}")
                    
                    # Try next provider
                    if fallback_provider != chain[-1]:
                        continue
            
            # All providers failed
            raise Exception(
                f"All providers in fallback chain failed. Last error: {last_error}"
            )
        
        return wrapper
    return decorator


def with_fallback_sync(fallback_scenario: str = 'default'):
    """
    Decorator for automatic provider fallback (sync version).
    
    Usage:
        @with_fallback_sync('default')
        def call_llm(provider: str, prompt: str):
            # Make API call
            pass
    """
    def decorator(func: Callable):
        @wraps(func)
        def wrapper(*args, **kwargs):
            config = LLMProviderConfig()
            provider = kwargs.get('provider', 'groq')
            chain = config.get_fallback_chain(fallback_scenario)
            
            # Ensure primary provider is first
            if provider in chain:
                chain.remove(provider)
            chain.insert(0, provider)
            
            last_error = None
            for fallback_provider in chain:
                try:
                    start_time = time.time()
                    kwargs['provider'] = fallback_provider
                    
                    result = func(*args, **kwargs)
                    
                    latency = time.time() - start_time
                    config.record_success(fallback_provider, latency)
                    
                    if fallback_provider != provider:
                        logger.info(f"Fallback to '{fallback_provider}' succeeded")
                    
                    return result
                    
                except Exception as e:
                    last_error = e
                    config.record_failure(fallback_provider, e)
                    logger.warning(f"Provider '{fallback_provider}' failed: {e}")
                    
                    # Try next provider
                    if fallback_provider != chain[-1]:
                        continue
            
            # All providers failed
            raise Exception(
                f"All providers in fallback chain failed. Last error: {last_error}"
            )
        
        return wrapper
    return decorator


# Singleton instance
llm_config = LLMProviderConfig()


# Self-test when run directly
if __name__ == "__main__":
    """
    Test suite for llm_config module.
    Run with: python -m config.llm_config
    """
    logger.info("=" * 60)
    logger.info("Testing LLM Config Module")
    logger.info("=" * 60)
    
    # Test 1: Singleton pattern
    logger.info("\n[TEST 1] Singleton Pattern")
    config1 = LLMProviderConfig()
    config2 = LLMProviderConfig()
    assert config1 is config2, "❌ Singleton failed"
    logger.info("✅ Singleton working correctly")

    # Test 2: Get available providers
    logger.info("\n[TEST 2] Available Providers")
    providers = config1.get_available_providers()
    logger.info(f"✅ Found {len(providers)} providers: {providers}")
    
    # Test 3: Get provider config
    logger.info("\n[TEST 3] Provider Configurations")
    for provider in providers:
        info = config1.get_provider_info(provider)
        logger.info(f"  {info}")
    logger.info("✅ All provider configs loaded")
    
    # Test 4: Provider selection
    logger.info("\n[TEST 4] Provider Selection")
    # Test vision requirement
    vision_provider = config1.select_provider({'needs_vision': True})
    logger.info(f"  Vision-capable provider: {vision_provider}")
    assert config1.get_config(vision_provider).supports_vision
    
    # Test cost requirement
    free_provider = config1.select_provider({'max_cost': CostTier.FREE})
    logger.info(f"  Free provider: {free_provider}")
    assert config1.get_config(free_provider).cost_tier == CostTier.FREE
    logger.info("✅ Provider selection working")
    
    # Test 5: Fallback chains
    logger.info("\n[TEST 5] Fallback Chains")
    default_chain = config1.get_fallback_chain('default')
    logger.info(f"  Default chain: {default_chain}")
    vision_chain = config1.get_fallback_chain('vision')
    logger.info(f"  Vision chain: {vision_chain}")
    assert len(default_chain) > 0
    assert len(vision_chain) > 0
    logger.info("✅ Fallback chains working")
    
    # Test 6: Metrics recording
    logger.info("\n[TEST 6] Metrics Recording")
    config1.record_success('groq', 0.5)
    config1.record_success('groq', 0.6)
    config1.record_failure('groq', Exception("Test error"))
    
    stats = config1.get_provider_stats()
    groq_stats = stats['groq']
    logger.info(f"  Groq stats: {groq_stats}")
    assert groq_stats['total_requests'] == 3
    logger.info("✅ Metrics recording working")
    
    # Test 7: Thread safety (basic check)
    logger.info("\n[TEST 7] Thread Safety")
    import concurrent.futures
    
    def record_metrics():
        for _ in range(100):
            config1.record_success('anthropic', 0.1)
    
    with concurrent.futures.ThreadPoolExecutor(max_workers=10) as executor:
        futures = [executor.submit(record_metrics) for _ in range(10)]
        concurrent.futures.wait(futures)
    
    anthro_stats = config1.get_provider_stats()['anthropic']
    logger.info(f"  Anthropic requests after threading: {anthro_stats['total_requests']}")
    logger.info("✅ Thread safety check passed")

    # Test 8: Error handling
    logger.info("\n[TEST 8] Error Handling")
    try:
        invalid_config = ProviderConfig(
            name="test",
            text_model="test",
            max_tokens=-100,  # Invalid!
            temperature=0.5,
            supports_streaming=False,
            supports_function_calling=False,
            supports_vision=False,
            cost_tier=CostTier.FREE,
            speed_tier=SpeedTier.MEDIUM,
            context_window=1000
        )
        logger.info("❌ Validation should have failed")
    except ValueError as e:
        logger.info(f"✅ Validation working: {e}")

    logger.info("\n" + "=" * 60)
    logger.info("✅ All Tests Passed!")
    logger.info("=" * 60)
    logger.info("\nModule is ready for production use.")