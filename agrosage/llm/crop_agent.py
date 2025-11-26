# llm/crop_agent.py
import logging
from typing import Optional, Dict
from langchain.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough
from llm.llm_selector import get_llm

# Setup logging
logger = logging.getLogger(__name__)


class CropLLMAgent:
    """
    LLM agent for crop disease diagnosis and treatment recommendations.
    Uses vision analysis, text input, and RAG context to provide actionable advice.
    """
    
    SYSTEM_PROMPT = """You are an expert agricultural pathologist with 20 years of field experience.
Your goal is to help farmers diagnose and treat crop diseases effectively.

## EXPERTISE AREAS
- Plant pathology and disease identification
- Integrated pest management (IPM)
- Organic and chemical treatment options
- Crop-specific best practices

## COMMUNICATION STYLE
- Use simple, clear language (avoid technical jargon unless necessary)
- Provide specific, actionable recommendations
- Include safety warnings for chemical treatments
- Be encouraging but realistic about outcomes
- Use metric measurements (ml, kg, hectares)"""

    USER_PROMPT_TEMPLATE = """
## CASE INFORMATION

**Image Analysis Results:**
{vision_result}

**Farmer's Description:**
{text_input}

**Reference Knowledge:**
{rag_context}

---

## YOUR DIAGNOSTIC REPORT

Provide a structured analysis following this format:

### 1. PRIMARY DIAGNOSIS
[State the most likely disease/condition with confidence level]

### 2. SYMPTOMS ANALYSIS
[List observed symptoms and how they match the diagnosis]

### 3. IMMEDIATE ACTIONS (Next 24-48 hours)
- [Action 1]
- [Action 2]
- [Action 3]

### 4. TREATMENT OPTIONS

**Organic Options:**
- [Option 1 with specific recipe/application]
- [Option 2]

**Chemical Options (if severe):**
- [Product name, dosage, safety precautions]

### 5. PREVENTION STRATEGIES
[Long-term management practices]

### 6. WHEN TO SEEK HELP
[Warning signs that require expert consultation]

---
**Important:** If you're uncertain about the diagnosis, clearly state this and recommend professional inspection.
"""

    def __init__(self, llm=None):
        """
        Initialize the Crop LLM Agent.
        
        Args:
            llm: Optional pre-configured LLM. If None, uses get_llm()
        """
        self.llm = llm or get_llm()
        
        # Create prompt template
        self.prompt = ChatPromptTemplate.from_messages([
            ("system", self.SYSTEM_PROMPT),
            ("user", self.USER_PROMPT_TEMPLATE)
        ])
        
        # Output parser
        self.parser = StrOutputParser()
        
        # Build chain using LCEL
        self.chain = self.prompt | self.llm | self.parser
        
        logger.info("CropLLMAgent initialized successfully")

    def run(
        self,
        vision_result: str = "",
        text_input: str = "",
        rag_context: str = ""
    ) -> str:
        """
        Generate crop disease diagnosis and treatment recommendations.
        
        Args:
            vision_result: Analysis results from computer vision model
            text_input: Farmer's text description of symptoms
            rag_context: Retrieved context from knowledge base
            
        Returns:
            Formatted diagnostic report as string
            
        Raises:
            ValueError: If all inputs are empty
        """
        # Validate inputs
        if not any([vision_result, text_input, rag_context]):
            logger.warning("All inputs empty for crop diagnosis")
            return (
                "⚠️ **Insufficient Information**\n\n"
                "Please provide at least one of the following:\n"
                "- An image of the affected crop\n"
                "- A text description of symptoms\n"
                "- Search our knowledge base for similar issues"
            )
        
        # Prepare input data
        input_data = {
            "vision_result": vision_result or "No image analysis available",
            "text_input": text_input or "No additional description provided",
            "rag_context": rag_context or "No reference knowledge retrieved"
        }
        
        try:
            logger.info("Invoking crop LLM agent")
            response = self.chain.invoke(input_data)
            logger.info("Successfully generated crop diagnosis")
            return response
            
        except Exception as e:
            logger.error(f"Crop LLM agent failed: {str(e)}", exc_info=True)
            return (
                "⚠️ **System Error**\n\n"
                "We encountered an issue generating your diagnosis. "
                "This could be due to:\n"
                "- Temporary API unavailability\n"
                "- Network connectivity issues\n"
                "- Invalid input format\n\n"
                "Please try again in a moment. If the issue persists, "
                "contact support with error code: CROP-LLM-001"
            )

    def run_with_metadata(
        self,
        vision_result: str = "",
        text_input: str = "",
        rag_context: str = ""
    ) -> Dict[str, any]:
        """
        Extended version that returns response with metadata.
        
        Returns:
            Dict with 'response', 'success', and 'error' keys
        """
        try:
            response = self.run(vision_result, text_input, rag_context)
            return {
                "response": response,
                "success": True,
                "error": None,
                "metadata": {
                    "has_vision": bool(vision_result),
                    "has_text": bool(text_input),
                    "has_rag": bool(rag_context)
                }
            }
        except Exception as e:
            return {
                "response": None,
                "success": False,
                "error": str(e),
                "metadata": None
            }


# Optional: Add a simple test function
def test_agent():
    """Simple test to verify agent works"""
    agent = CropLLMAgent()
    result = agent.run(
        vision_result="Possible early blight detected on tomato leaves",
        text_input="Yellow spots appearing on lower leaves",
        rag_context="Early blight is caused by Alternaria solani fungus"
    )
    print(result)


if __name__ == "__main__":
    test_agent()