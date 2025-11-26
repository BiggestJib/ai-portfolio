"""
HuggingFace Inference API Client
Supports Hermes-3-Llama-3.1-8B and Mistral-Nemo-Instruct-2407
"""

import requests
import logging
from typing import Dict, Any, Optional
from config.settings import APIConfig

logger = logging.getLogger(__name__)


class HuggingFaceClient:
    """Client for HuggingFace Inference API"""
    
    def __init__(self, api_key: str, model_name: str, max_tokens: int = 512, temperature: float = 0.8, timeout: int = 30):
        self.api_key = api_key
        self.model_name = model_name
        self.max_tokens = max_tokens
        self.temperature = temperature
        self.timeout = timeout
        self.api_url = f"https://api-inference.huggingface.co/models/{model_name}"
        self.headers = {"Authorization": f"Bearer {api_key}"}
        
        logger.info(f"🤗 Initialized HuggingFace client with model: {model_name}")
    
    def _format_prompt_hermes(self, system_prompt: str, user_prompt: str) -> str:
        """Format prompt for Hermes-3 model using ChatML format"""
        return f"""<|im_start|>system
{system_prompt}<|im_end|>
<|im_start|>user
{user_prompt}<|im_end|>
<|im_start|>assistant
"""
    
    def _format_prompt_mistral(self, system_prompt: str, user_prompt: str) -> str:
        """Format prompt for Mistral model"""
        return f"""[INST] {system_prompt}

{user_prompt} [/INST]"""
    
    def generate(self, system_prompt: str, user_prompt: str) -> Dict[str, Any]:
        """
        Generate text using HuggingFace Inference API
        
        Returns:
            {
                "text": "generated response",
                "tokens": estimated_token_count,
                "model": model_name
            }
        """
        try:
            # Format prompt based on model type
            if "hermes" in self.model_name.lower():
                formatted_prompt = self._format_prompt_hermes(system_prompt, user_prompt)
            elif "mistral" in self.model_name.lower():
                formatted_prompt = self._format_prompt_mistral(system_prompt, user_prompt)
            else:
                # Default: simple concatenation
                formatted_prompt = f"{system_prompt}\n\n{user_prompt}"
            
            logger.info(f"🤗 Calling HuggingFace API: {self.model_name}")
            
            # Make API request
            payload = {
                "inputs": formatted_prompt,
                "parameters": {
                    "max_new_tokens": self.max_tokens,
                    "temperature": self.temperature,
                    "return_full_text": False,
                    "do_sample": True,
                }
            }
            
            response = requests.post(
                self.api_url,
                headers=self.headers,
                json=payload,
                timeout=self.timeout
            )
            
            response.raise_for_status()
            result = response.json()
            
            # Handle different response formats
            if isinstance(result, list) and len(result) > 0:
                generated_text = result[0].get("generated_text", "")
            elif isinstance(result, dict):
                generated_text = result.get("generated_text", result.get("text", ""))
            else:
                generated_text = str(result)
            
            # Clean up the response (remove thinking tokens, artifacts)
            generated_text = self._clean_response(generated_text)
            
            # Estimate tokens (rough approximation)
            estimated_tokens = len(formatted_prompt.split()) + len(generated_text.split())
            
            logger.info(f"✅ Generated {len(generated_text)} chars from HuggingFace")
            
            return {
                "text": generated_text.strip(),
                "tokens": estimated_tokens,
                "model": self.model_name,
                "provider": "huggingface"
            }
            
        except requests.exceptions.Timeout:
            logger.error(f"❌ HuggingFace API timeout after {self.timeout}s")
            return {"text": "", "tokens": 0, "error": "timeout"}
        
        except requests.exceptions.HTTPError as e:
            logger.error(f"❌ HuggingFace API error: {e}")
            if e.response.status_code == 503:
                logger.warning("Model is loading, please retry in a few seconds")
            return {"text": "", "tokens": 0, "error": str(e)}
        
        except Exception as e:
            logger.error(f"❌ Unexpected error in HuggingFace generation: {e}")
            return {"text": "", "tokens": 0, "error": str(e)}
    
    def _clean_response(self, text: str) -> str:
        """Clean up model response artifacts"""
        # Remove common artifacts
        text = text.replace("<|im_end|>", "")
        text = text.replace("<|im_start|>", "")
        text = text.replace("[/INST]", "")
        
        # Remove excessive whitespace
        text = " ".join(text.split())
        
        return text.strip()
