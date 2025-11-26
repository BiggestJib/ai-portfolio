# agents/crop_agent.py
"""
Crop Disease Diagnostic Agent.

Production-ready agent for comprehensive crop disease diagnosis,
treatment recommendations, and prevention strategies.
"""

import logging
import time
import json
import re
from typing import Dict, Any, Optional, List

from agents.base_agent import BaseAgent

# Setup logging
logger = logging.getLogger(__name__)


class CropAgent(BaseAgent):
    """
    Specialized agent for crop disease diagnosis and treatment planning.
    
    Features:
        - Vision AI integration for disease detection
        - RAG-powered knowledge retrieval (uses DualRAGSystem)
        - Weather-aware recommendations
        - Organic and chemical treatment options
        - Prevention and monitoring strategies
    
    Example:
        agent = CropAgent()
        
        # Method 1: Using standard signature
        result = agent.diagnose(
            vision_result='{"disease": "Early Blight", "confidence": 0.85}',
            text_input="Yellow spots on lower leaves"
        )
        
        # Method 2: Using custom params
        result = agent.diagnose(
            disease_info={'disease': 'Early Blight', 'confidence': 0.85},
            user_location="Nairobi",
            weather_data={'temp': 28, 'humidity': 75}
        )
    """
    
    def get_system_prompt(self) -> str:
        """
        Get system prompt for crop diagnostic agent.
        
        Returns:
            System prompt string
        """
        return """You are an expert agricultural pathologist and agronomist with 20+ years of field experience.

Your expertise includes:
- Plant disease identification and pathology
- Integrated Pest Management (IPM)
- Organic and chemical treatment protocols
- Climate-smart agriculture practices
- Resource-constrained farming solutions

Guidelines:
- Provide practical, actionable advice
- Consider local farming practices and resource availability
- Include both organic and chemical treatment options
- Specify exact product names, dosages, and application methods
- Account for weather conditions
- Recommend when to seek professional help
- Prioritize farmer safety and environmental sustainability
- Use metric measurements (kg, liters, meters)
- Be cost-conscious and suggest affordable alternatives"""
    
    def diagnose(
        self,
        vision_result: str = "",
        text_input: str = "",
        rag_context: str = "",
        **kwargs
    ) -> Dict[str, Any]:
        """
        Generate comprehensive crop diagnosis and treatment plan.
        
        This method implements BaseAgent's abstract diagnose method.
        Supports both standard and legacy parameter patterns.
        
        Args:
            vision_result: Computer vision analysis (JSON string or plain text)
            text_input: User's text description of symptoms
            rag_context: Pre-retrieved RAG context (optional)
            **kwargs: Additional parameters:
                - disease_info: Dict with detection results (legacy support)
                - user_location: Farmer's location
                - weather_data: Current weather dict
                - additional_symptoms: Same as text_input (legacy)
                
        Returns:
            Comprehensive diagnosis dict with treatment plan
        """
        start_time = time.time()
        
        try:
            # ==================== PARAMETER EXTRACTION ====================
            
            # Support both new and legacy parameter names
            disease_info = kwargs.get('disease_info')
            user_location = kwargs.get('user_location', '')
            weather_data = kwargs.get('weather_data')
            additional_symptoms = kwargs.get('additional_symptoms', text_input)
            
            # Parse vision_result if it's JSON string
            if vision_result and not disease_info:
                try:
                    disease_info = json.loads(vision_result)
                except json.JSONDecodeError:
                    # Treat as plain text description
                    disease_info = {
                        'disease': vision_result,
                        'crop': 'Unknown',
                        'confidence': 0.5,
                        'is_healthy': False
                    }
            
            # Extract disease information
            if disease_info:
                disease_name = disease_info.get('disease', 'Unknown')
                crop_type = disease_info.get('crop', 'Unknown')
                confidence = disease_info.get('confidence', 0.0)
                is_healthy = disease_info.get('is_healthy', False)
            else:
                disease_name = "Unknown (text description only)"
                crop_type = "Unknown"
                confidence = 0.0
                is_healthy = False
            
            # ==================== RAG RETRIEVAL ====================
            
            # Retrieve knowledge if not provided
            if not rag_context and self.rag_system:
                query = f"{disease_name} {crop_type} {additional_symptoms}"
                logger.debug(f"Retrieving RAG context for: {query}")
                
                try:
                    # DualRAGSystem returns List[Document]
                    docs = self.rag_system.retrieve_crop_info(query, k=2)
                    
                    # Extract text from Document objects
                    knowledge_context = "\n\n".join([
                        doc.page_content for doc in docs
                    ]) if docs else "No specific knowledge base match found."
                    
                    logger.debug(f"Retrieved {len(docs)} documents from RAG")
                    
                except Exception as e:
                    logger.warning(f"RAG retrieval failed: {e}")
                    knowledge_context = "No specific knowledge base match found."
            else:
                knowledge_context = rag_context or "No specific knowledge base match found."
            
            # ==================== WEATHER CONTEXT ====================
            
            weather_context = ""
            if weather_data and isinstance(weather_data, dict):
                weather_context = f"""
CURRENT WEATHER IN {user_location or 'location'}:
- Temperature: {weather_data.get('temp', 'N/A')}°C
- Humidity: {weather_data.get('humidity', 'N/A')}%
- Conditions: {weather_data.get('description', 'N/A')}
- Wind Speed: {weather_data.get('wind_speed', 'N/A')} m/s
"""
            
            # ==================== BUILD PROMPT ====================
            
            prompt = f"""CROP HEALTH ANALYSIS REQUEST

DETECTION RESULTS:
- Identified Issue: {disease_name}
- Crop Type: {crop_type}
- Detection Confidence: {confidence:.1%}
- Appears Healthy: {is_healthy}
- Location: {user_location or 'Not specified'}
- Additional Symptoms Described: {additional_symptoms or 'None'}

{weather_context}

KNOWLEDGE BASE INFORMATION:
{knowledge_context}

YOUR TASK:
Provide a comprehensive, actionable treatment and care plan. Be specific with product names, dosages, and timing.

REQUIRED JSON RESPONSE FORMAT:
{{
  "assessment": {{
    "disease_confirmed": "Disease name with scientific name if applicable",
    "severity_level": "low/medium/high/critical",
    "confidence_explanation": "Brief explanation of diagnosis confidence",
    "is_healthy": true/false
  }},
  "immediate_actions": [
    "Specific action 1 with details",
    "Specific action 2 with details",
    "Specific action 3 with details"
  ],
  "organic_treatment": {{
    "methods": ["Method 1 with specific instructions", "Method 2", "Method 3"],
    "application_timing": "When and how often to apply",
    "materials_needed": ["Specific material 1 with quantity", "Material 2"],
    "duration": "How long to continue treatment"
  }},
  "chemical_treatment": {{
    "recommended_products": [
      "Product name 1 with exact dosage (e.g., Mancozeb 75% WP at 2g per liter)",
      "Product name 2 with exact dosage",
      "Alternative product with dosage"
    ],
    "application_method": "Specific instructions on how to apply",
    "frequency": "How often to apply (e.g., every 7-10 days)",
    "safety_precautions": ["Precaution 1", "Precaution 2", "Precaution 3"],
    "withdrawal_period": "Days to wait before harvest"
  }},
  "weather_specific_advice": {{
    "current_conditions_impact": "How current weather affects disease/treatment",
    "best_spray_time": "Optimal time to apply treatments given weather",
    "precautions": ["Weather-related precaution 1", "Precaution 2"]
  }},
  "prevention_strategies": [
    "Specific prevention method 1",
    "Specific prevention method 2",
    "Specific prevention method 3",
    "Crop rotation advice"
  ],
  "monitoring": {{
    "what_to_watch": ["Sign 1 to monitor", "Sign 2", "Sign 3"],
    "check_frequency": "How often to inspect plants",
    "improvement_timeline": "When to expect improvement"
  }},
  "expert_consultation": {{
    "needed": true/false,
    "urgency": "immediate/within_24hrs/within_week/not_needed",
    "reason": "Why professional help is/isn't needed"
  }},
  "estimated_impact": {{
    "recovery_time": "Expected time to recovery",
    "yield_loss_if_untreated": "Percentage or description",
    "yield_loss_if_treated": "Expected loss even with treatment",
    "spread_risk": "Risk of spreading to other plants"
  }},
  "additional_tips": [
    "Practical tip 1 specific to {user_location or 'the region'}",
    "Practical tip 2",
    "Cost-saving tip"
  ]
}}

IMPORTANT: Return ONLY valid JSON, no markdown formatting. Be practical and consider limited resources. Prioritize affordable, locally available solutions."""
            
            # ==================== GENERATE RESPONSE ====================
            
            logger.info(f"Generating crop diagnosis for: {disease_name}")
            
            # Call BaseAgent.generate() which returns LLMResponse
            response = self.generate(
                prompt=prompt,
                system_message=self.get_system_prompt(),
                max_tokens=3500,
                temperature=0.2,
                use_history=False,
                add_to_history=False
            )
            
            # Extract string content from LLMResponse
            response_text = response.content
            
            # ==================== PARSE JSON ====================
            
            try:
                result = self._parse_json_response(response_text)
            except Exception as e:
                logger.warning(f"JSON parsing failed: {e}")
                # Fallback response
                result = {
                    "assessment": {
                        "disease_confirmed": disease_name,
                        "severity_level": "medium",
                        "confidence_explanation": f"Detection confidence: {confidence:.1%}",
                        "is_healthy": is_healthy
                    },
                    "response_text": response_text[:1000],
                    "parse_error": True,
                    "error_message": str(e)
                }
            
            # ==================== TRACK PERFORMANCE ====================
            
            processing_time = time.time() - start_time
            tokens_used = response.tokens_used.get('total_tokens', 0)
            
            self._track_diagnosis(
                tokens_used=tokens_used,
                processing_time=processing_time,
                is_error=False
            )
            
            logger.info(
                f"Crop diagnosis completed | "
                f"Time: {processing_time:.2f}s | "
                f"Tokens: {tokens_used}"
            )
            
            return result
            
        except Exception as e:
            logger.error(f"Crop diagnosis failed: {str(e)}", exc_info=True)
            
            # Track error
            processing_time = time.time() - start_time
            self._track_diagnosis(0, processing_time, is_error=True)
            
            # Return error response
            return {
                "assessment": {
                    "disease_confirmed": "System Error",
                    "severity_level": "unknown",
                    "confidence_explanation": f"Error: {str(e)}",
                    "is_healthy": False
                },
                "immediate_actions": [
                    "System encountered an error during diagnosis",
                    "Try again with a clearer image or description",
                    "Consult an agricultural expert if problem persists"
                ],
                "error": True,
                "error_message": str(e)
            }
    
    def _parse_json_response(self, response_text: str) -> Dict[str, Any]:
        """
        Robustly parse JSON from LLM response.
        
        Args:
            response_text: Raw text from LLM
            
        Returns:
            Parsed JSON dict
            
        Raises:
            ValueError: If JSON cannot be parsed
        """
        # Try direct parse
        try:
            return json.loads(response_text)
        except json.JSONDecodeError:
            pass
        
        # Try extracting from markdown code blocks
        json_match = re.search(
            r'```(?:json)?\s*(\{.*?\})\s*```',
            response_text,
            re.DOTALL | re.IGNORECASE
        )
        
        if json_match:
            try:
                return json.loads(json_match.group(1))
            except json.JSONDecodeError:
                pass
        
        # Try finding raw JSON object
        json_match = re.search(
            r'\{[^{}]*(?:\{[^{}]*\}[^{}]*)*\}',
            response_text,
            re.DOTALL
        )
        
        if json_match:
            try:
                return json.loads(json_match.group(0))
            except json.JSONDecodeError:
                pass
        
        # If all fails, raise error
        raise ValueError("Could not extract valid JSON from response")
    
    def answer_question(
        self,
        question: str,
        context: str = ""
    ) -> str:
        """
        Answer general farming questions.
        
        Args:
            question: Farmer's question
            context: Optional context
            
        Returns:
            Answer string
        """
        try:
            # Retrieve relevant knowledge
            knowledge = ""
            if self.rag_system:
                try:
                    docs = self.rag_system.retrieve_crop_info(question, k=3)
                    knowledge = "\n\n".join([doc.page_content for doc in docs])
                except Exception as e:
                    logger.warning(f"RAG retrieval failed in answer_question: {e}")
            
            prompt = f"""FARMER'S QUESTION: {question}

CONTEXT: {context if context else 'General farming inquiry'}

RELEVANT KNOWLEDGE:
{knowledge or 'No specific knowledge retrieved'}

Provide a clear, practical answer that a farmer can understand and implement. Include specific recommendations, timings, and dosages where applicable."""
            
            # Use generate_text helper from BaseAgent
            response = self.generate(
                prompt=prompt,
                system_message=self.get_system_prompt(),
                max_tokens=1500,
                temperature=0.3,
                use_history=False
            )
            
            return response.content
            
        except Exception as e:
            logger.error(f"Question answering failed: {e}")
            return (
                "I encountered an error processing your question. "
                "Please try rephrasing it or consult an agricultural expert."
            )


# ==================== CONVENIENCE FUNCTIONS ====================

def create_crop_agent(provider: Optional[str] = None) -> CropAgent:
    """
    Create and initialize crop diagnostic agent.
    
    Args:
        provider: LLM provider name (optional)
        
    Returns:
        Initialized CropAgent
    """
    return CropAgent(provider=provider)


# ==================== TESTING ====================

def test_crop_agent():
    """Test crop agent functionality"""
    print("🧪 Testing CropAgent...\n")
    
    try:
        # Test creation
        print("1. Creating agent...")
        agent = create_crop_agent()
        print(f"   ✅ Created: {agent}")
        
        # Test diagnosis
        print("\n2. Testing diagnosis...")
        result = agent.diagnose(
            disease_info={
                'disease': 'Early Blight',
                'crop': 'Tomato',
                'confidence': 0.85,
                'is_healthy': False
            },
            text_input="Yellow spots on lower leaves",
            user_location="Test Location"
        )
        
        print("   ✅ Diagnosis completed")
        if 'assessment' in result:
            print(f"   Disease: {result['assessment'].get('disease_confirmed', 'N/A')}")
            print(f"   Severity: {result['assessment'].get('severity_level', 'N/A')}")
        
        # Test Q&A
        print("\n3. Testing Q&A...")
        answer = agent.answer_question("How do I prevent tomato blight?")
        print(f"   ✅ Answer: {answer[:100]}...")
        
        # Stats
        print("\n4. Agent statistics:")
        stats = agent.get_stats()
        print(f"   Queries: {stats['performance']['queries_processed']}")
        print(f"   Provider: {stats['provider']}")
        
    except Exception as e:
        print(f"   ❌ Test failed: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    test_crop_agent()