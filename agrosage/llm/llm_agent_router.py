# llm/llm_agent_router.py
import logging
from typing import Dict, List, Optional, Union, Any
from enum import Enum

from llm.crop_agent import CropLLMAgent
from llm.animal_agent import AnimalLLMAgent

# Setup logging
logger = logging.getLogger(__name__)


class AgentCategory(str, Enum):
    """Enumeration of available agent categories"""
    CROP = "crop"
    ANIMAL = "animal"
    
    @classmethod
    def values(cls) -> List[str]:
        """Returns list of valid category values"""
        return [c.value for c in cls]
    
    @classmethod
    def from_string(cls, value: str) -> 'AgentCategory':
        """
        Convert string to AgentCategory enum.
        
        Raises:
            ValueError: If value is not a valid category
        """
        value_lower = value.lower().strip()
        try:
            return cls(value_lower)
        except ValueError:
            raise ValueError(
                f"Invalid category '{value}'. Valid options: {cls.values()}"
            )


class LLMAgentRouter:
    """
    Routes agricultural queries to specialized LLM agents based on category.
    
    Supports:
        - crop: Plant disease diagnosis and treatment
        - animal: Livestock health assessment and care
    
    Example:
        router = LLMAgentRouter()
        response = router.route(
            category="crop",
            vision_result="Detected: Early blight",
            text_input="Yellow spots on leaves",
            rag_context=["Alternaria causes leaf spots..."]
        )
    """
    
    def __init__(self, lazy_init: bool = False):
        """
        Initialize the LLM agent router.
        
        Args:
            lazy_init: If True, agents are initialized on first use.
                      If False, all agents are initialized immediately.
                      
        Raises:
            RuntimeError: If agent initialization fails
        """
        self._lazy_init = lazy_init
        self._agents: Dict[str, Any] = {}
        
        if not lazy_init:
            self._initialize_agents()
    
    def _initialize_agents(self) -> None:
        """Initialize all available agents"""
        try:
            logger.info("Initializing LLM agents...")
            
            self._agents = {
                AgentCategory.CROP.value: CropLLMAgent(),
                AgentCategory.ANIMAL.value: AnimalLLMAgent()
            }
            
            logger.info(f"Successfully initialized {len(self._agents)} agents")
            
        except Exception as e:
            logger.error(f"Failed to initialize agents: {str(e)}", exc_info=True)
            raise RuntimeError(
                "Agent initialization failed. Check API keys and dependencies."
            ) from e
    
    def _get_agent(self, category: str):
        """
        Get agent for category, initializing if needed (lazy loading).
        
        Args:
            category: Agent category ('crop' or 'animal')
            
        Returns:
            Initialized agent instance
            
        Raises:
            ValueError: If category is invalid
        """
        # Validate category
        category_enum = AgentCategory.from_string(category)
        category_value = category_enum.value
        
        # Lazy initialization if needed
        if self._lazy_init and category_value not in self._agents:
            logger.info(f"Lazy-initializing {category_value} agent")
            
            if category_value == AgentCategory.CROP.value:
                self._agents[category_value] = CropLLMAgent()
            elif category_value == AgentCategory.ANIMAL.value:
                self._agents[category_value] = AnimalLLMAgent()
        
        return self._agents[category_value]
    
    def route(
        self,
        category: str,
        vision_result: Optional[str] = "",
        text_input: Optional[str] = "",
        rag_context: Optional[List[str]] = None
    ) -> str:
        """
        Route request to appropriate LLM agent and return response.
        
        Args:
            category: Type of agricultural query ('crop' or 'animal')
            vision_result: Computer vision analysis results
            text_input: User's text description
            rag_context: List of relevant context retrieved from knowledge base
            
        Returns:
            Formatted response from the selected agent
            
        Raises:
            ValueError: If category is invalid
            RuntimeError: If agent execution fails
            
        Example:
            response = router.route(
                category="crop",
                vision_result="Tomato Early Blight detected",
                text_input="Leaves have brown spots",
                rag_context=["Early blight treatment info..."]
            )
        """
        # Validate and normalize category
        try:
            category_enum = AgentCategory.from_string(category)
            category_value = category_enum.value
        except ValueError as e:
            logger.warning(f"Invalid category received: {category}")
            return (
                f"❌ **Invalid Category**\n\n"
                f"'{category}' is not a valid category.\n"
                f"Please choose one of: {', '.join(AgentCategory.values())}"
            )
        
        # Process RAG context
        rag_context = rag_context or []
        
        # Filter out empty strings and join with double newlines
        filtered_context = [ctx.strip() for ctx in rag_context if ctx and ctx.strip()]
        full_context = "\n\n".join(filtered_context) if filtered_context else ""
        
        # Log routing decision
        logger.info(
            f"Routing to {category_value} agent | "
            f"Vision: {bool(vision_result)} | "
            f"Text: {bool(text_input)} | "
            f"RAG: {len(filtered_context)} docs"
        )
        
        try:
            # Get agent and execute
            agent = self._get_agent(category_value)
            
            response = agent.run(
                vision_result=vision_result or "",
                text_input=text_input or "",
                rag_context=full_context
            )
            
            logger.info(f"Successfully generated response for {category_value}")
            return response
            
        except Exception as e:
            logger.error(
                f"Agent execution failed for {category_value}: {str(e)}",
                exc_info=True
            )
            return (
                "⚠️ **System Error**\n\n"
                f"Unable to process your {category_value} query. "
                "This may be due to:\n"
                "- Temporary service unavailability\n"
                "- Network connectivity issues\n"
                "- Invalid input format\n\n"
                "Please try again in a moment. If the issue persists, "
                f"contact support with error code: ROUTER-{category_value.upper()}-001"
            )
    
    def route_with_metadata(
        self,
        category: str,
        vision_result: Optional[str] = "",
        text_input: Optional[str] = "",
        rag_context: Optional[List[str]] = None
    ) -> Dict[str, Any]:
        """
        Extended routing method that returns response with metadata.
        
        Returns:
            Dict containing:
                - response: The agent's response text
                - success: Boolean indicating if request succeeded
                - category: The category that was routed to
                - error: Error message if failed, else None
                - metadata: Additional routing information
        """
        try:
            response = self.route(category, vision_result, text_input, rag_context)
            
            return {
                "response": response,
                "success": not response.startswith("⚠️") and not response.startswith("❌"),
                "category": category,
                "error": None,
                "metadata": {
                    "has_vision": bool(vision_result),
                    "has_text": bool(text_input),
                    "rag_docs_count": len(rag_context) if rag_context else 0
                }
            }
        except Exception as e:
            return {
                "response": None,
                "success": False,
                "category": category,
                "error": str(e),
                "metadata": None
            }
    
    def get_available_categories(self) -> List[str]:
        """
        Returns list of available agent categories.
        
        Returns:
            List of valid category strings
        """
        return AgentCategory.values()
    
    def health_check(self) -> Dict[str, bool]:
        """
        Check if all agents are properly initialized.
        
        Returns:
            Dict mapping category names to initialization status
        """
        health = {}
        
        for category in AgentCategory.values():
            try:
                agent = self._get_agent(category)
                health[category] = agent is not None
            except Exception as e:
                logger.error(f"Health check failed for {category}: {e}")
                health[category] = False
        
        return health


# Optional: Singleton pattern for global router instance
_router_instance: Optional[LLMAgentRouter] = None

def get_router(lazy_init: bool = False) -> LLMAgentRouter:
    """
    Get global router instance (singleton pattern).
    
    Args:
        lazy_init: Whether to use lazy initialization for agents
        
    Returns:
        Global LLMAgentRouter instance
    """
    global _router_instance
    
    if _router_instance is None:
        _router_instance = LLMAgentRouter(lazy_init=lazy_init)
    
    return _router_instance


# Testing function
def test_router():
    """Simple test to verify router works"""
    router = LLMAgentRouter()
    
    # Test crop routing
    print("Testing crop agent...")
    response = router.route(
        category="crop",
        vision_result="Early blight detected on tomato leaves",
        text_input="Yellow spots appearing",
        rag_context=["Early blight is caused by Alternaria solani"]
    )
    print(response[:200] + "...\n")
    
    # Test invalid category
    print("Testing invalid category...")
    response = router.route(category="invalid")
    print(response + "\n")
    
    # Test health check
    print("Health check:", router.health_check())


if __name__ == "__main__":
    test_router()