# agents/base_agent.py
"""
Base Agent Architecture for Agricultural Diagnostics.

This module provides the abstract base class for all diagnostic agents,
with built-in LLM integration, RAG support, conversation management,
and comprehensive error handling.

Features:
    - Abstract base class for consistent agent interface
    - LLM client management with retry logic
    - RAG system integration
    - Conversation history tracking
    - Performance metrics
    - Comprehensive error handling
"""
import os
os.environ["TOKENIZERS_PARALLELISM"] = "false"


import logging
import time
from abc import ABC, abstractmethod
from typing import Dict, Any, List, Optional, Union
from dataclasses import dataclass, field
from datetime import datetime

from agents.llm_factory import LLMFactory, LLMMessage, LLMResponse, LLMError
from config.settings import settings
from config.llm_providers import LLMProvider

# Setup logging
logger = logging.getLogger(__name__)


# ==================== EXCEPTIONS ====================

class AgentError(Exception):
    """Base exception for agent errors"""
    pass


class AgentInitializationError(AgentError):
    """Error during agent initialization"""
    pass


class AgentDiagnosisError(AgentError):
    """Error during diagnosis process"""
    pass


# ==================== DATA MODELS ====================

@dataclass
class DiagnosisRequest:
    """Structured diagnosis request"""
    vision_result: str = ""
    text_input: str = ""
    rag_context: str = ""
    image_metadata: Optional[Dict[str, Any]] = None
    user_location: Optional[str] = None
    timestamp: datetime = field(default_factory=datetime.now)
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary"""
        return {
            'vision_result': self.vision_result,
            'text_input': self.text_input,
            'rag_context': self.rag_context,
            'image_metadata': self.image_metadata,
            'user_location': self.user_location,
            'timestamp': self.timestamp.isoformat()
        }


@dataclass
class DiagnosisResponse:
    """Structured diagnosis response"""
    diagnosis: str
    confidence: float
    recommendations: List[str]
    metadata: Dict[str, Any]
    tokens_used: Dict[str, int]
    processing_time: float
    timestamp: datetime = field(default_factory=datetime.now)
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary"""
        return {
            'diagnosis': self.diagnosis,
            'confidence': self.confidence,
            'recommendations': self.recommendations,
            'metadata': self.metadata,
            'tokens_used': self.tokens_used,
            'processing_time': processing_time,
            'timestamp': self.timestamp.isoformat()
        }


@dataclass
class AgentStats:
    """Agent performance statistics"""
    queries_processed: int = 0
    total_tokens_used: int = 0
    total_processing_time: float = 0.0
    errors_count: int = 0
    last_query_time: Optional[datetime] = None
    
    def update(self, tokens: int, processing_time: float, is_error: bool = False):
        """Update statistics"""
        self.queries_processed += 1
        self.total_tokens_used += tokens
        self.total_processing_time += processing_time
        if is_error:
            self.errors_count += 1
        self.last_query_time = datetime.now()
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary"""
        return {
            'queries_processed': self.queries_processed,
            'total_tokens_used': self.total_tokens_used,
            'average_tokens_per_query': (
                self.total_tokens_used / self.queries_processed
                if self.queries_processed > 0 else 0
            ),
            'total_processing_time': self.total_processing_time,
            'average_processing_time': (
                self.total_processing_time / self.queries_processed
                if self.queries_processed > 0 else 0
            ),
            'errors_count': self.errors_count,
            'error_rate': (
                self.errors_count / self.queries_processed
                if self.queries_processed > 0 else 0
            ),
            'last_query_time': (
                self.last_query_time.isoformat()
                if self.last_query_time else None
            )
        }


# ==================== BASE AGENT ====================

class BaseAgent(ABC):
    """
    Abstract base class for diagnostic agents.
    
    All specialized agents (crop, animal, etc.) should inherit from this
    class and implement the required abstract methods.
    
    Features:
        - LLM client management
        - RAG system integration
        - Conversation history
        - Performance tracking
        - Error handling
    
    Example:
        class CropAgent(BaseAgent):
            def get_system_prompt(self) -> str:
                return "You are a crop disease expert..."
            
            def diagnose(self, **kwargs) -> Dict[str, Any]:
                # Implementation
                pass
    """
    
    def __init__(
        self,
        provider: Optional[str] = None,
        rag_system: Optional[Any] = None,
        enable_history: bool = True,
        max_history: int = 10
    ):
        """
        Initialize base agent.
        
        Args:
            provider: LLM provider name (uses default if None)
            rag_system: Optional RAG system instance
            enable_history: Whether to track conversation history
            max_history: Maximum conversation history entries
            
        Raises:
            AgentInitializationError: If initialization fails
        """
        # Set provider
        if provider is None:
            self.provider = settings.llm.default_provider.value
        else:
            # Validate provider
            try:
                LLMProvider(provider)
                self.provider = provider
            except ValueError:
                valid = [p.value for p in LLMProvider]
                raise AgentInitializationError(
                    f"Invalid provider: {provider}. Valid: {valid}"
                )
        
        # Initialize LLM client
        try:
            logger.info(f"Initializing {self.__class__.__name__} with {self.provider}")
            self.client = LLMFactory.create_client(self.provider)
        except Exception as e:
            logger.error(f"Failed to create LLM client: {e}", exc_info=True)
            raise AgentInitializationError(
                f"Could not initialize LLM client for {self.provider}"
            ) from e
        
        # Set RAG system
        self.rag_system = rag_system
        if self.rag_system is None:
            self._initialize_default_rag()
        
        # Conversation management
        self.enable_history = enable_history
        self.max_history = max_history
        self.conversation_history: List[LLMMessage] = []
        
        # Performance tracking
        self.stats = AgentStats()
        
        # Agent metadata
        self.agent_type = self.__class__.__name__
        self.created_at = datetime.now()
        
        logger.info(f"{self.agent_type} initialized successfully")
    
    def _initialize_default_rag(self) -> None:
        """Initialize default RAG system if not provided"""
        try:
            from llm.rag_system import DualRAGSystem
            
            logger.info("Initializing default RAG system")
            self.rag_system = DualRAGSystem()
            logger.info("RAG system initialized")
        except Exception as e:
            logger.warning(f"Could not initialize RAG system: {e}")
            self.rag_system = None
    
    def retrieve_context(
        self,
        query: str,
        category: str,
        k: int = 3
    ) -> str:
        """
        Retrieve relevant context from RAG system.
        
        Args:
            query: Search query
            category: 'crop' or 'animal'
            k: Number of documents to retrieve
            
        Returns:
            Concatenated context string
        """
        if self.rag_system is None:
            logger.warning("No RAG system available")
            return ""
        
        try:
            docs = self.rag_system.retrieve_by_category(query, category, k=k)
            
            if not docs:
                logger.warning(f"No relevant documents found for: {query}")
                return ""
            
            # Concatenate document contents
            context = "\n\n---\n\n".join([
                f"**Reference {i+1}:**\n{doc.page_content}"
                for i, doc in enumerate(docs)
            ])
            
            logger.debug(f"Retrieved {len(docs)} documents for context")
            return context
            
        except Exception as e:
            logger.error(f"RAG retrieval failed: {e}", exc_info=True)
            return ""
    
    def generate(
        self,
        prompt: str,
        system_message: Optional[str] = None,
        use_history: bool = False,
        add_to_history: bool = True,
        **kwargs
    ) -> LLMResponse:
        """
        Generate LLM response.
        
        Args:
            prompt: User prompt
            system_message: Optional system message
            use_history: Whether to include conversation history
            add_to_history: Whether to add this exchange to history
            **kwargs: Additional generation parameters
            
        Returns:
            LLMResponse object
            
        Raises:
            LLMError: If generation fails
        """
        # Build messages
        messages = []
        
        # Add system message
        if system_message:
            messages.append(LLMMessage("system", system_message))
        
        # Add conversation history if enabled
        if use_history and self.enable_history and self.conversation_history:
            messages.extend(self.conversation_history)
        
        # Add current prompt
        messages.append(LLMMessage("user", prompt))
        
        # Generate response
        try:
            response = self.client.generate(messages, **kwargs)
            
            # Update conversation history
            if add_to_history and self.enable_history:
                self.conversation_history.append(LLMMessage("user", prompt))
                self.conversation_history.append(
                    LLMMessage("assistant", response.content)
                )
                
                # Trim history if too long
                if len(self.conversation_history) > self.max_history * 2:
                    self.conversation_history = self.conversation_history[-(self.max_history * 2):]
            
            return response
            
        except Exception as e:
            logger.error(f"Generation failed: {e}", exc_info=True)
            raise
    
    def generate_text(
        self,
        prompt: str,
        system_message: Optional[str] = None,
        **kwargs
    ) -> str:
        """
        Convenience method: generate text response.
        
        Args:
            prompt: User prompt
            system_message: Optional system message
            **kwargs: Additional generation parameters
            
        Returns:
            Generated text string
        """
        response = self.generate(
            prompt=prompt,
            system_message=system_message,
            **kwargs
        )
        return response.content
    
    def clear_history(self) -> None:
        """Clear conversation history"""
        self.conversation_history.clear()
        logger.debug("Conversation history cleared")
    
    def get_history(self) -> List[Dict[str, str]]:
        """
        Get conversation history.
        
        Returns:
            List of message dictionaries
        """
        return [msg.to_dict() for msg in self.conversation_history]
    
    def get_stats(self) -> Dict[str, Any]:
        """
        Get agent statistics.
        
        Returns:
            Dictionary with performance metrics
        """
        return {
            'agent_type': self.agent_type,
            'provider': self.provider,
            'model': self.client.config.text_model,
            'created_at': self.created_at.isoformat(),
            'has_rag': self.rag_system is not None,
            'history_enabled': self.enable_history,
            'history_length': len(self.conversation_history),
            'performance': self.stats.to_dict()
        }
    
    def _track_diagnosis(
        self,
        tokens_used: int,
        processing_time: float,
        is_error: bool = False
    ) -> None:
        """Track diagnosis metrics"""
        self.stats.update(tokens_used, processing_time, is_error)
    
    @abstractmethod
    def get_system_prompt(self) -> str:
        """
        Get system prompt for this agent.
        
        Returns:
            System prompt string
        """
        pass
    
    @abstractmethod
    def diagnose(
        self,
        vision_result: str = "",
        text_input: str = "",
        rag_context: str = "",
        **kwargs
    ) -> Dict[str, Any]:
        """
        Perform diagnosis based on inputs.
        
        Args:
            vision_result: Computer vision analysis results
            text_input: User's text description
            rag_context: Retrieved context from RAG system
            **kwargs: Additional parameters
            
        Returns:
            Diagnosis result dictionary
        """
        pass
    
    def __repr__(self) -> str:
        """String representation"""
        return (
            f"{self.agent_type}("
            f"provider={self.provider}, "
            f"rag={'enabled' if self.rag_system else 'disabled'}, "
            f"queries={self.stats.queries_processed})"
        )


# ==================== HELPER FUNCTIONS ====================

def create_agent(
    agent_class: type,
    provider: Optional[str] = None,
    **kwargs
) -> BaseAgent:
    """
    Factory function to create agent instances.
    
    Args:
        agent_class: Agent class to instantiate
        provider: LLM provider
        **kwargs: Additional initialization parameters
        
    Returns:
        Initialized agent instance
    
    Example:
        from agents.crop_agent import CropAgent
        
        agent = create_agent(
            CropAgent,
            provider="groq"
        )
    """
    try:
        return agent_class(provider=provider, **kwargs)
    except Exception as e:
        logger.error(f"Failed to create {agent_class.__name__}: {e}")
        raise


# ==================== TESTING ====================

def test_base_agent():
    """Test base agent functionality"""
    print("🧪 Testing BaseAgent...\n")
    
    # Create a minimal test agent
    class TestAgent(BaseAgent):
        def get_system_prompt(self) -> str:
            return "You are a test agent."
        
        def diagnose(self, **kwargs) -> Dict[str, Any]:
            start_time = time.time()
            
            try:
                response = self.generate_text(
                    prompt="Say 'Hello, World!'",
                    system_message=self.get_system_prompt()
                )
                
                processing_time = time.time() - start_time
                self._track_diagnosis(
                    tokens_used=20,  # Approximate
                    processing_time=processing_time
                )
                
                return {
                    'result': response,
                    'processing_time': processing_time
                }
            except Exception as e:
                self._track_diagnosis(0, 0, is_error=True)
                raise
    
    # Test initialization
    print("1. Testing initialization...")
    try:
        agent = TestAgent()
        print(f"   ✅ Agent created: {agent}")
    except Exception as e:
        print(f"   ❌ Failed: {e}")
        return
    
    # Test diagnosis
    print("\n2. Testing diagnosis...")
    try:
        result = agent.diagnose()
        print(f"   ✅ Diagnosis completed")
        print(f"   Response: {result['result'][:50]}...")
    except Exception as e:
        print(f"   ❌ Failed: {e}")
    
    # Test stats
    print("\n3. Testing statistics...")
    stats = agent.get_stats()
    print(f"   Queries processed: {stats['performance']['queries_processed']}")
    print(f"   Provider: {stats['provider']}")
    print(f"   Has RAG: {stats['has_rag']}")


if __name__ == "__main__":
    test_base_agent()