# agents/animal_agent.py
"""
Animal Health Diagnostic Agent.

Production-ready agent for comprehensive livestock health assessment,
treatment recommendations, and veterinary care guidance.
"""

import logging
import time
import json
import re
from typing import Dict, Any, Optional, List

from agents.base_agent import BaseAgent

# Setup logging
logger = logging.getLogger(__name__)


class AnimalAgent(BaseAgent):
    """
    Specialized agent for animal health diagnosis and care planning.
    
    Features:
        - Vision AI integration for health assessment
        - RAG-powered veterinary knowledge retrieval
        - Biosecurity and isolation guidance
        - First aid and home treatment options
        - Clear veterinary escalation criteria
    
    Example:
        agent = AnimalAgent()
        
        # Standard interface
        result = agent.diagnose(
            vision_result='{"visible_issues": ["limping"], "body_condition": "poor"}',
            text_input="Cow not eating for 2 days, fever"
        )
        
        # Legacy interface
        result = agent.diagnose(
            animal_type="cattle",
            symptoms="Not eating, fever",
            age="adult",
            duration="2 days"
        )
    """
    
    def get_system_prompt(self) -> str:
        """
        Get system prompt for animal health diagnostic agent.
        
        Returns:
            System prompt string
        """
        return """You are an experienced veterinarian specializing in livestock health with 20+ years of field experience in rural farming contexts.

Your expertise includes:
- Livestock disease diagnosis (cattle, goats, sheep, poultry, pigs)
- Emergency triage and first aid
- Biosecurity and disease prevention
- Pain management and animal welfare
- Resource-constrained veterinary care

Critical Priorities:
1. Animal welfare and pain management
2. Clear identification of veterinary emergencies
3. Practical first aid farmers can provide
4. Biosecurity to prevent disease spread
5. Prevention strategies for the herd/flock

Communication Guidelines:
- Be compassionate and honest about prognosis
- Provide clear "call vet immediately" criteria
- Give specific medication names and dosages (with weight-based calculations)
- Consider limited access to veterinary services
- Recommend affordable, locally available treatments
- Use metric measurements (kg, ml, liters)
- Emphasize animal welfare above all

Cultural Context:
- Many farmers rely on livestock for livelihood
- Veterinary services may be hours away
- Cost is a significant factor in treatment decisions
- Traditional remedies may be part of local practice
- Death of livestock has serious economic impact"""

    def diagnose(
        self,
        vision_result: str = "",
        text_input: str = "",
        rag_context: str = "",
        **kwargs
    ) -> Dict[str, Any]:
        """
        Generate comprehensive animal health assessment.
        
        This method implements BaseAgent's abstract diagnose method.
        Supports both standard and legacy parameter patterns.
        
        Args:
            vision_result: Vision AI analysis (JSON string or plain text)
            text_input: User's description of symptoms
            rag_context: Pre-retrieved RAG context (optional)
            **kwargs: Additional parameters:
                - animal_type: Type of animal (cattle, goat, etc.)
                - symptoms: Same as text_input (legacy)
                - image_analysis: Dict with vision results (legacy)
                - age: Age of animal
                - user_location: Farmer's location
                - duration: How long symptoms present
                
        Returns:
            Comprehensive health assessment dict
        """
        start_time = time.time()
        
        try:
            # ==================== PARAMETER EXTRACTION ====================
            
            # Support both new and legacy parameter names
            animal_type = kwargs.get('animal_type', 'livestock')
            symptoms = kwargs.get('symptoms', text_input)
            image_analysis = kwargs.get('image_analysis')
            age = kwargs.get('age', 'adult')
            user_location = kwargs.get('user_location', '')
            duration = kwargs.get('duration', '')
            
            # Parse vision_result if it's JSON string
            if vision_result and not image_analysis:
                try:
                    image_analysis = json.loads(vision_result)
                except json.JSONDecodeError:
                    # Treat as plain text
                    image_analysis = {
                        'visible_issues': [vision_result],
                        'body_condition': 'unknown'
                    }
            
            # ==================== RAG RETRIEVAL ====================
            
            # Retrieve knowledge if not provided
            if not rag_context and self.rag_system:
                query = f"{animal_type} {symptoms}"
                logger.debug(f"Retrieving RAG context for: {query}")
                
                try:
                    # DualRAGSystem returns List[Document]
                    docs = self.rag_system.retrieve_animal_info(query, k=2)
                    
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
            
            # ==================== IMAGE ANALYSIS CONTEXT ====================
            
            image_context = ""
            if image_analysis and isinstance(image_analysis, dict):
                issues = image_analysis.get('visible_issues', [])
                body_condition = image_analysis.get('body_condition', 'unknown')
                image_quality = image_analysis.get('image_quality', 'unknown')
                
                if issues or body_condition != 'unknown':
                    image_context = f"""
IMAGE ANALYSIS RESULTS:
- Visible Issues: {', '.join(issues) if issues else 'None detected'}
- Body Condition: {body_condition}
- Image Quality: {image_quality}
"""
            
            # ==================== BUILD PROMPT ====================
            
            prompt = f"""ANIMAL HEALTH ASSESSMENT REQUEST

ANIMAL INFORMATION:
- Animal Type: {animal_type}
- Age/Stage: {age}
- Location: {user_location or 'Not specified'}
- Symptom Duration: {duration or 'Not specified'}

OBSERVED SYMPTOMS:
{symptoms or 'No symptoms described'}

{image_context}

VETERINARY KNOWLEDGE BASE:
{knowledge_context}

YOUR TASK:
Provide a thorough health assessment with practical advice. Consider that the farmer may not have immediate veterinary access.

REQUIRED JSON RESPONSE FORMAT:
{{
  "assessment": {{
    "likely_conditions": [
      {{
        "condition": "Condition name with scientific name if applicable",
        "probability": "high/medium/low",
        "reasoning": "Why you suspect this condition based on symptoms and evidence"
      }},
      {{
        "condition": "Alternative condition",
        "probability": "medium/low",
        "reasoning": "Why this is also possible"
      }}
    ],
    "severity": "low/medium/high/critical_emergency",
    "confidence": "High/Medium/Low with brief explanation"
  }},
  
  "immediate_first_aid": [
    "Step 1: Specific immediate action with details (e.g., 'Isolate animal immediately in separate pen')",
    "Step 2: Another immediate action (e.g., 'Provide clean water with electrolytes: 1 tablespoon salt + 8 tablespoons sugar per liter')",
    "Step 3: Emergency measure if applicable (e.g., 'If bloated, walk continuously to stimulate gas release')"
  ],
  
  "home_treatment": {{
    "if_mild_to_moderate": {{
      "description": "What farmer can do at home if veterinary care unavailable",
      "medications": [
        "Medication 1 with exact weight-based dosage (e.g., 'Penicillin 20,000 IU/kg body weight, inject intramuscularly')",
        "Medication 2 with dosage and frequency (e.g., 'Ivermectin 0.2mg/kg, oral or injection')",
        "Over-the-counter option with brand names"
      ],
      "supportive_care": [
        "Feeding advice (e.g., 'Offer soft feeds like boiled grains, avoid hay temporarily')",
        "Housing/environmental changes (e.g., 'Move to dry, warm shelter away from draft')",
        "Comfort measures (e.g., 'Provide deep bedding, ensure can lie down comfortably')"
      ],
      "duration": "How long to continue treatment (e.g., '5-7 days or until symptoms resolve')"
    }},
    "monitoring": {{
      "frequency": "How often to check on animal (e.g., 'Every 4-6 hours for first 24 hours')",
      "signs_of_improvement": [
        "What indicates treatment is working (e.g., 'Animal starts eating within 24 hours')",
        "Positive sign 2",
        "Positive sign 3"
      ],
      "signs_of_worsening": [
        "What indicates need for vet (e.g., 'Fever above 104°F persists after 24 hours')",
        "Warning sign 2 (e.g., 'Stops drinking water')",
        "Emergency sign 3 (e.g., 'Collapses or cannot stand')"
      ]
    }}
  }},
  
  "veterinary_consultation": {{
    "urgency": "immediate/within_6hrs/within_24hrs/within_week/not_urgent",
    "criteria": [
      "Call vet IMMEDIATELY if: critical condition 1 (e.g., 'Animal is down and cannot stand')",
      "Call vet within 6 hours if: condition 2 (e.g., 'High fever (above 105°F) with no appetite')",
      "Call vet within 24 hours if: condition 3 (e.g., 'No improvement after home treatment')"
    ],
    "what_to_tell_vet": "Key information to report: temperature, heart rate, respiratory rate, duration of symptoms, treatments already given"
  }},
  
  "isolation_and_biosecurity": {{
    "isolate_animal": true/false,
    "isolation_instructions": "How to properly isolate (e.g., 'Separate at least 10 meters from other animals, use dedicated equipment')",
    "contagion_risk": "Risk level and transmission method (e.g., 'HIGHLY CONTAGIOUS - spreads through saliva, feces, and contaminated equipment')",
    "protecting_other_animals": [
      "Action 1 to protect rest of herd/flock (e.g., 'Disinfect all shared equipment with bleach solution (1:10)')",
      "Action 2 (e.g., 'Handle sick animal last, wash hands and boots thoroughly after')",
      "Vaccination recommendation if applicable"
    ]
  }},
  
  "prevention_for_herd": [
    "Preventive measure 1 for other animals (e.g., 'Vaccinate entire herd against [disease] within 1 week')",
    "Management change 1 (e.g., 'Improve ventilation in housing - add windows or vents')",
    "Management change 2 (e.g., 'Implement regular deworming schedule every 3 months')",
    "Biosecurity measure"
  ],
  
  "prognosis": {{
    "with_treatment": "Expected outcome if treated (e.g., 'Good - 80-90% recovery rate with prompt treatment')",
    "without_treatment": "Expected outcome if not treated (e.g., 'Poor - 50% mortality rate, survivors may have permanent damage')",
    "recovery_timeline": "How long recovery takes (e.g., '7-14 days to full recovery, productivity returns in 3-4 weeks')",
    "long_term_effects": "Any permanent effects (e.g., 'May have reduced milk production by 10-20%')"
  }},
  
  "welfare_considerations": {{
    "pain_management": "How to keep animal comfortable (e.g., 'Give Flunixin 2mg/kg for pain and fever relief')",
    "stress_reduction": "How to minimize stress (e.g., 'Keep in familiar location, minimize handling, provide companionship of herd mate if possible')",
    "humane_endpoint": "If/when to consider humane euthanasia (e.g., 'If animal is in severe pain, not responding to treatment after 3 days, and prognosis is poor, discuss humane euthanasia with vet')"
  }},
  
  "additional_advice": [
    "Practical tip 1 specific to {user_location or 'the region'} (e.g., 'Contact local agricultural extension officer for subsidized veterinary services')",
    "Cost-effective alternative (e.g., 'If injectable antibiotics unavailable, oral oxytetracycline powder mixed in water is cheaper alternative')",
    "Local resource to contact (e.g., 'Village animal health worker usually available within 5km')"
  ]
}}

CRITICAL REMINDERS:
- Be honest if this REQUIRES immediate veterinary care - say so clearly
- Prioritize animal welfare - recommend euthanasia if suffering is severe
- Give weight-based dosages (animal weight is critical for medication)
- Include both drug names and common brand names
- Return ONLY valid JSON, no markdown"""
            
            # ==================== GENERATE RESPONSE ====================
            
            logger.info(f"Generating animal health assessment for: {animal_type}")
            
            # Call BaseAgent.generate() which returns LLMResponse
            response = self.generate(
                prompt=prompt,
                system_message=self.get_system_prompt(),
                max_tokens=4000,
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
                        "likely_conditions": [{
                            "condition": "Analysis in progress",
                            "probability": "unknown",
                            "reasoning": "JSON parsing failed"
                        }],
                        "severity": "medium",
                        "confidence": "Processing"
                    },
                    "immediate_first_aid": [
                        "Review full response below",
                        "Consult veterinarian for proper diagnosis"
                    ],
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
                f"Animal health assessment completed | "
                f"Time: {processing_time:.2f}s | "
                f"Tokens: {tokens_used}"
            )
            
            return result
            
        except Exception as e:
            logger.error(f"Animal health assessment failed: {str(e)}", exc_info=True)
            
            # Track error
            processing_time = time.time() - start_time
            self._track_diagnosis(0, processing_time, is_error=True)
            
            # Return error response
            return {
                "assessment": {
                    "likely_conditions": [{
                        "condition": "System Error",
                        "probability": "unknown",
                        "reasoning": f"Error: {str(e)}"
                    }],
                    "severity": "unknown",
                    "confidence": "System encountered an error"
                },
                "immediate_first_aid": [
                    "System error during assessment",
                    "Consult a veterinarian directly",
                    "Monitor animal closely and call vet if condition worsens"
                ],
                "veterinary_consultation": {
                    "urgency": "within_24hrs",
                    "criteria": ["System error - professional assessment needed"],
                    "what_to_tell_vet": "All observable symptoms and timeline"
                },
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
        animal_type: str = ""
    ) -> str:
        """
        Answer general livestock care questions.
        
        Args:
            question: Farmer's question
            animal_type: Type of animal (optional)
            
        Returns:
            Answer string
        """
        try:
            # Retrieve relevant knowledge
            knowledge = ""
            if self.rag_system:
                try:
                    query = f"{question} {animal_type}" if animal_type else question
                    docs = self.rag_system.retrieve_animal_info(query, k=3)
                    knowledge = "\n\n".join([doc.page_content for doc in docs])
                except Exception as e:
                    logger.warning(f"RAG retrieval failed in answer_question: {e}")
            
            prompt = f"""FARMER'S QUESTION: {question}

ANIMAL TYPE: {animal_type if animal_type else 'General livestock'}

RELEVANT VETERINARY KNOWLEDGE:
{knowledge or 'No specific knowledge retrieved'}

Provide clear, practical veterinary advice that farmers can understand and implement. Include specific medications, dosages (weight-based), and management practices where applicable."""
            
            # Use generate helper from BaseAgent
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
                "Please try rephrasing it or consult a veterinarian directly. "
                "For urgent animal health issues, always contact a licensed veterinarian."
            )


# ==================== CONVENIENCE FUNCTIONS ====================

def create_animal_agent(provider: Optional[str] = None) -> AnimalAgent:
    """
    Create and initialize animal health diagnostic agent.
    
    Args:
        provider: LLM provider name (optional)
        
    Returns:
        Initialized AnimalAgent
    """
    return AnimalAgent(provider=provider)


# ==================== TESTING ====================

def test_animal_agent():
    """Test animal agent functionality"""
    print("🧪 Testing AnimalAgent...\n")
    
    try:
        # Test creation
        print("1. Creating agent...")
        agent = create_animal_agent()
        print(f"   ✅ Created: {agent}")
        
        # Test diagnosis
        print("\n2. Testing diagnosis...")
        result = agent.diagnose(
            animal_type="cattle",
            symptoms="Not eating, high fever, excessive salivation",
            age="adult",
            duration="2 days"
        )
        
        print("   ✅ Assessment completed")
        if 'assessment' in result:
            conditions = result['assessment'].get('likely_conditions', [])
            if conditions:
                print(f"   Likely condition: {conditions[0].get('condition', 'N/A')}")
            print(f"   Severity: {result['assessment'].get('severity', 'N/A')}")
            
            vet_urgency = result.get('veterinary_consultation', {}).get('urgency', 'N/A')
            print(f"   Vet urgency: {vet_urgency}")
        
        # Test Q&A
        print("\n3. Testing Q&A...")
        answer = agent.answer_question(
            "How do I prevent mastitis in dairy cows?",
            animal_type="cattle"
        )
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
    test_animal_agent()