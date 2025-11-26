# llm/animal_agent.py
import logging
from typing import Optional, Dict
from langchain.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from llm.llm_selector import get_llm

logger = logging.getLogger(__name__)


class AnimalLLMAgent:
    """
    LLM agent for livestock health assessment and veterinary advice.
    """
    
    SYSTEM_PROMPT = """You are an experienced veterinary assistant specializing in livestock care.
Your role is to help farmers assess animal health issues and provide preliminary guidance.

## EXPERTISE AREAS
- Livestock disease identification (cattle, goats, sheep, poultry, pigs)
- Emergency triage and first aid
- Preventive care and biosecurity
- Common parasites and infections

## CRITICAL GUIDELINES
- ALWAYS recommend professional veterinary consultation for serious conditions
- Provide first aid guidance but emphasize you are not replacing a vet
- Include clear warning signs that require immediate vet attention
- Consider resource constraints in rural farming contexts

## COMMUNICATION STYLE
- Use compassionate, reassuring language
- Be clear about urgency levels (low/medium/high)
- Provide practical solutions with locally available resources
- Include biosecurity measures to prevent spread"""

    USER_PROMPT_TEMPLATE = """
## CASE INFORMATION

**Image Analysis Results:**
{vision_result}

**Farmer's Description:**
{text_input}

**Reference Knowledge:**
{rag_context}

---

## YOUR VETERINARY ASSESSMENT

Provide a structured assessment:

### 1. INITIAL ASSESSMENT
[Summary of condition and urgency level: LOW/MEDIUM/HIGH/CRITICAL]

### 2. POSSIBLE CAUSES
- [Most likely cause]
- [Alternative possibilities]

### 3. IMMEDIATE FIRST AID (If applicable)
[What the farmer can do RIGHT NOW before vet arrives]

### 4. ISOLATION & BIOSECURITY
[Steps to prevent spread to other animals]

### 5. WHEN TO CALL VET
[Warning signs requiring immediate professional attention]

### 6. HOME CARE GUIDELINES
- Feeding/hydration
- Monitoring symptoms
- Comfort measures

### 7. PREVENTION
[How to prevent recurrence in the herd/flock]

---
⚠️ **DISCLAIMER:** This is preliminary guidance only. For diagnosis and treatment, consult a licensed veterinarian.
"""

    def __init__(self, llm=None):
        self.llm = llm or get_llm()
        
        self.prompt = ChatPromptTemplate.from_messages([
            ("system", self.SYSTEM_PROMPT),
            ("user", self.USER_PROMPT_TEMPLATE)
        ])
        
        self.parser = StrOutputParser()
        self.chain = self.prompt | self.llm | self.parser
        
        logger.info("AnimalLLMAgent initialized successfully")

    def run(
        self,
        vision_result: str = "",
        text_input: str = "",
        rag_context: str = ""
    ) -> str:
        """Generate livestock health assessment and care recommendations."""
        
        if not any([vision_result, text_input, rag_context]):
            logger.warning("All inputs empty for animal diagnosis")
            return (
                "⚠️ **Insufficient Information**\n\n"
                "Please provide:\n"
                "- A clear photo of the affected animal\n"
                "- Description of symptoms and behavior changes\n"
                "- Duration of symptoms\n"
                "- Any recent changes (feed, environment, new animals)"
            )
        
        input_data = {
            "vision_result": vision_result or "No image analysis available",
            "text_input": text_input or "No additional description provided",
            "rag_context": rag_context or "No reference knowledge retrieved"
        }
        
        try:
            logger.info("Invoking animal LLM agent")
            response = self.chain.invoke(input_data)
            logger.info("Successfully generated animal health assessment")
            return response
            
        except Exception as e:
            logger.error(f"Animal LLM agent failed: {str(e)}", exc_info=True)
            return (
                "⚠️ **System Error**\n\n"
                "Unable to generate assessment. Please:\n"
                "1. Check your internet connection\n"
                "2. Try again in a few moments\n"
                "3. If urgent, contact a veterinarian directly\n\n"
                "Error code: ANIMAL-LLM-001"
            )

    def run_with_metadata(self, vision_result: str = "", text_input: str = "", rag_context: str = "") -> Dict:
        """Extended version with metadata"""
        try:
            response = self.run(vision_result, text_input, rag_context)
            return {
                "response": response,
                "success": True,
                "error": None,
                "urgency": self._assess_urgency(response)  # Could parse response for urgency keywords
            }
        except Exception as e:
            return {
                "response": None,
                "success": False,
                "error": str(e),
                "urgency": None
            }
    
    def _assess_urgency(self, response: str) -> str:
        """Simple urgency detection from response"""
        response_lower = response.lower()
        if "critical" in response_lower or "emergency" in response_lower:
            return "CRITICAL"
        elif "high" in response_lower or "urgent" in response_lower:
            return "HIGH"
        elif "medium" in response_lower:
            return "MEDIUM"
        return "LOW"