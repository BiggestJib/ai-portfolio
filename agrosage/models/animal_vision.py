# models/animal_vision.py
"""
Animal Health Vision Analysis using Vision-Language Models.

This module provides production-ready animal health assessment
through vision-LLM APIs (Groq, Anthropic, OpenAI).

Features:
    - Multi-provider support (Groq, Anthropic, OpenAI)
    - Automatic image optimization and validation
    - Robust JSON parsing with fallbacks
    - Retry logic for API failures
    - Structured output with Pydantic models
    - Comprehensive error handling
"""

import logging
import base64
import json
from io import BytesIO
from typing import Dict, List, Optional, Union, Any
from enum import Enum
from pathlib import Path

from PIL import Image
from pydantic import BaseModel, Field, validator
from tenacity import retry, stop_after_attempt, wait_exponential, retry_if_exception_type

# Setup logging
logger = logging.getLogger(__name__)


# ==================== ENUMS ====================

class BodyCondition(str, Enum):
    """Body condition scores"""
    EXCELLENT = "excellent"
    GOOD = "good"
    FAIR = "fair"
    POOR = "poor"
    CRITICAL = "critical"
    UNKNOWN = "unknown"


class ImageQuality(str, Enum):
    """Image quality assessment"""
    EXCELLENT = "excellent"
    GOOD = "good"
    FAIR = "fair"
    POOR = "poor"
    UNUSABLE = "unusable"
    UNKNOWN = "unknown" 


class UrgencyLevel(str, Enum):
    """Veterinary urgency levels"""
    ROUTINE = "routine"
    SOON = "soon"
    URGENT = "urgent"
    EMERGENCY = "emergency"


# ==================== DATA MODELS ====================

class AnimalHealthAnalysis(BaseModel):
    """Structured analysis result from vision-LLM"""
    
    visible_issues: List[str] = Field(
        default_factory=list,
        description="List of visible health issues"
    )
    body_condition: BodyCondition = Field(
        default=BodyCondition.UNKNOWN,
        description="Overall body condition"
    )
    confidence: float = Field(
        default=0.0,
        ge=0.0,
        le=1.0,
        description="Confidence in analysis"
    )
    recommendations: List[str] = Field(
        default_factory=list,
        description="Actionable recommendations"
    )
    requires_vet: bool = Field(
        default=False,
        description="Whether veterinary consultation needed"
    )
    urgency: UrgencyLevel = Field(
        default=UrgencyLevel.ROUTINE,
        description="Urgency level"
    )
    image_quality: ImageQuality = Field(
        default=ImageQuality.UNKNOWN,
        description="Quality of input image"
    )
    analysis_notes: Optional[str] = Field(
        None,
        description="Additional notes from analysis"
    )
    
    class Config:
        use_enum_values = True
    
    @validator("visible_issues")
    def filter_empty_issues(cls, v):
        """Remove empty strings from issues list"""
        return [issue.strip() for issue in v if issue and issue.strip()]
    
    @validator("recommendations")
    def filter_empty_recommendations(cls, v):
        """Remove empty recommendations"""
        return [rec.strip() for rec in v if rec and rec.strip()]


class VisionAnalysisConfig(BaseModel):
    """Configuration for vision analysis"""
    max_image_size: int = Field(default=768, gt=0, description="Max image dimension")
    jpeg_quality: int = Field(default=85, ge=1, le=100, description="JPEG quality")
    max_tokens: int = Field(default=1500, gt=0, description="Max response tokens")
    temperature: float = Field(default=0.2, ge=0.0, le=2.0, description="LLM temperature")
    timeout: int = Field(default=60, gt=0, description="API timeout seconds")


# ==================== PROMPT TEMPLATES ====================

class AnimalHealthPrompts:
    """Centralized prompt templates for animal health analysis"""
    
    SYSTEM_PROMPT = """You are an experienced veterinary diagnostician with expertise in livestock health assessment through visual inspection.

Your role:
- Analyze animal images for health indicators
- Identify visible abnormalities, diseases, or distress
- Provide practical recommendations for farmers
- Assess urgency and recommend veterinary consultation when needed

Guidelines:
- Be specific and actionable
- Consider resource constraints in rural farming
- If image quality is poor, state limitations clearly
- Use metric measurements (kg, cm, °C)
- Prioritize animal welfare"""

    @staticmethod
    def get_analysis_prompt(
        animal_type: str,
        context: str = "",
        require_json: bool = True
    ) -> str:
        """
        Generate analysis prompt for specific animal type.
        
        Args:
            animal_type: Type of animal (cattle, goat, etc.)
            context: Additional context from farmer
            require_json: Whether to request JSON response
            
        Returns:
            Formatted prompt string
        """
        base_prompt = f"""Analyze this {animal_type} for health assessment.

**Farmer's Context:** {context if context else 'No additional information provided'}

**Required Analysis:**
1. **Visible Issues**: List any abnormalities (wounds, skin conditions, posture issues, discharge, etc.)
2. **Body Condition**: Assess overall health (excellent/good/fair/poor/critical)
3. **Behavioral Indicators**: Any signs of distress, lethargy, or abnormal behavior visible
4. **Immediate Concerns**: Issues requiring urgent attention
5. **Recommendations**: Specific, actionable steps for the farmer
6. **Veterinary Need**: Whether professional consultation is needed and urgency level

**Image Quality Check:**
- If image is blurry, too far, or unclear: state limitations
- If animal is partially visible: mention what you can/cannot see"""

        if require_json:
            base_prompt += """

**Response Format:**
Provide your analysis as valid JSON matching this schema:
```json
{
    "visible_issues": ["issue 1", "issue 2"],
    "body_condition": "excellent|good|fair|poor|critical",
    "confidence": 0.0-1.0,
    "recommendations": ["recommendation 1", "recommendation 2"],
    "requires_vet": true|false,
    "urgency": "routine|soon|urgent|emergency",
    "image_quality": "excellent|good|fair|poor|unusable",
    "analysis_notes": "Additional observations or limitations"
}
```

**Important:** Return ONLY valid JSON, no markdown formatting."""
        
        return base_prompt


# ==================== MAIN VISION CLASS ====================

class AnimalHealthVision:
    """
    Production-ready animal health vision analyzer.
    
    Supports multiple vision-LLM providers with automatic fallback,
    image optimization, and robust error handling.
    
    Example:
        from config.settings import settings
        
        analyzer = AnimalHealthVision(
            provider="groq",
            api_key=settings.llm.get_api_key(LLMProvider.GROQ)
        )
        
        image = Image.open("sick_cow.jpg")
        result = analyzer.analyze_image(
            image,
            animal_type="cattle",
            additional_context="Not eating for 2 days"
        )
        
        print(f"Issues: {result.visible_issues}")
        print(f"Requires vet: {result.requires_vet}")
    """
    
    def __init__(
        self,
        provider: Optional[str] = None,
        api_key: Optional[str] = None,
        config: Optional[VisionAnalysisConfig] = None
    ):
        """
        Initialize animal health vision analyzer.
        
        Args:
            provider: LLM provider ("groq", "anthropic", "openai")
            api_key: API key for the provider (loads from settings if None)
            config: Optional configuration (uses defaults if None)
        """
        # Load from settings if not provided
        if provider is None or api_key is None:
            try:
                from config.settings import settings
                from config.llm_providers import LLMProvider
                
                provider = provider or settings.llm.default_provider.value
                if api_key is None:
                    api_key = settings.llm.get_api_key(
                        LLMProvider(provider)
                    )
            except ImportError:
                logger.warning("Could not load settings, using defaults")
                provider = provider or "groq"
        
        # Validate provider
        valid_providers = ["groq", "anthropic", "openai"]
        if provider not in valid_providers:
            raise ValueError(
                f"Invalid provider: {provider}. "
                f"Must be one of: {valid_providers}"
            )
        
        self.provider = provider
        self.api_key = api_key
        self.config = config or VisionAnalysisConfig()
        
        # Load provider configuration
        try:
            from config.llm_providers import LLMProviderRegistry, LLMProvider
            provider_enum = LLMProvider(provider)
            self.provider_config = LLMProviderRegistry.get_provider(provider_enum)
        except Exception as e:
            logger.warning(f"Could not load provider config: {e}")
            self.provider_config = None
        
        logger.info(
            f"AnimalHealthVision initialized | "
            f"Provider: {provider} | "
            f"Max image size: {self.config.max_image_size}px"
        )
    
    def _validate_and_resize_image(
        self,
        image: Image.Image,
        max_size: Optional[int] = None
    ) -> Image.Image:
        """
        Validate and optimize image for API submission.
        
        Args:
            image: Input PIL Image
            max_size: Max dimension (uses config if None)
            
        Returns:
            Optimized PIL Image
            
        Raises:
            ValueError: If image is invalid
        """
        if image is None:
            raise ValueError("Image cannot be None")
        
        if not isinstance(image, Image.Image):
            raise TypeError(f"Expected PIL.Image, got {type(image)}")
        
        # Convert to RGB if needed
        if image.mode not in ('RGB', 'L'):
            logger.debug(f"Converting image from {image.mode} to RGB")
            image = image.convert('RGB')
        elif image.mode == 'L':
            image = image.convert('RGB')
        
        # Check minimum size
        if min(image.size) < 100:
            raise ValueError(
                f"Image too small ({image.size}). "
                f"Minimum dimension should be at least 100px"
            )
        
        # Resize if needed
        max_size = max_size or self.config.max_image_size
        if max(image.size) > max_size:
            original_size = image.size
            image.thumbnail((max_size, max_size), Image.Resampling.LANCZOS)
            logger.debug(
                f"Resized image from {original_size} to {image.size}"
            )
        
        return image
    
    def _image_to_base64(
        self,
        image: Image.Image,
        format: str = "JPEG"
    ) -> str:
        """
        Convert PIL Image to optimized base64 string.
        
        Args:
            image: PIL Image
            format: Output format (JPEG or PNG)
            
        Returns:
            Base64-encoded string
        """
        buffered = BytesIO()
        
        if format.upper() == "JPEG":
            image.save(
                buffered,
                format="JPEG",
                quality=self.config.jpeg_quality,
                optimize=True
            )
        else:
            image.save(buffered, format=format, optimize=True)
        
        encoded = base64.b64encode(buffered.getvalue()).decode('utf-8')
        
        # Log size for monitoring
        size_kb = len(encoded) / 1024
        logger.debug(f"Encoded image size: {size_kb:.1f}KB")
        
        return encoded
    
    def _parse_json_response(
        self,
        text: str,
        fallback_analysis: Optional[str] = None
    ) -> Dict[str, Any]:
        """
        Robustly parse JSON from LLM response.
        
        Handles:
        - Direct JSON
        - JSON in markdown code blocks
        - Malformed JSON with best-effort parsing
        
        Args:
            text: Response text from LLM
            fallback_analysis: Text to use if parsing fails
            
        Returns:
            Parsed dictionary
        """
        # Try direct JSON parse
        try:
            return json.loads(text)
        except json.JSONDecodeError:
            pass
        
        # Try extracting from markdown code block
        import re
        
        # Look for ```json ... ```
        json_match = re.search(
            r'```(?:json)?\s*(\{.*?\})\s*```',
            text,
            re.DOTALL | re.IGNORECASE
        )
        
        if json_match:
            try:
                return json.loads(json_match.group(1))
            except json.JSONDecodeError:
                pass
        
        # Look for raw JSON object
        json_match = re.search(r'\{[^{}]*(?:\{[^{}]*\}[^{}]*)*\}', text, re.DOTALL)
        if json_match:
            try:
                return json.loads(json_match.group(0))
            except json.JSONDecodeError:
                pass
        
        # Fallback: create structured response from text
        logger.warning("Failed to parse JSON, creating fallback response")
        
        return {
            "visible_issues": ["Analysis completed (see notes)"],
            "body_condition": "unknown",
            "confidence": 0.5,
            "recommendations": ["Review full analysis below"],
            "requires_vet": True,
            "urgency": "soon",
            "image_quality": "unknown",
            "analysis_notes": fallback_analysis or text[:500]
        }
    
    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=2, max=10),
        retry=retry_if_exception_type((TimeoutError, ConnectionError))
    )
    def _call_groq_api(
        self,
        image_base64: str,
        prompt: str
    ) -> str:
        """
        Call Groq vision API with retry logic.
        
        Args:
            image_base64: Base64-encoded image
            prompt: Analysis prompt
            
        Returns:
            API response text
        """
        try:
            from groq import Groq
        except ImportError:
            raise ImportError(
                "Groq SDK not installed. Install with: pip install groq"
            )
        
        client = Groq(api_key=self.api_key)
        
        model = (
            self.provider_config.vision_model
            if self.provider_config
            else "meta-llama/llama-4-scout-17b-16e-instruct"
        )
        
        logger.debug(f"Calling Groq API with model: {model}")
        
        response = client.chat.completions.create(
            model=model,
            messages=[
                {
                    "role": "system",
                    "content": AnimalHealthPrompts.SYSTEM_PROMPT
                },
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt},
                        {
                            "type": "image_url",
                            "image_url": {
                                "url": f"data:image/jpeg;base64,{image_base64}"
                            }
                        }
                    ]
                }
            ],
            temperature=self.config.temperature,
            max_tokens=self.config.max_tokens,
            timeout=self.config.timeout
        )
        
        return response.choices[0].message.content
    
    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=2, max=10),
        retry=retry_if_exception_type((TimeoutError, ConnectionError))
    )
    def _call_anthropic_api(
        self,
        image_base64: str,
        prompt: str
    ) -> str:
        """Call Anthropic (Claude) vision API with retry logic."""
        try:
            import anthropic
        except ImportError:
            raise ImportError(
                "Anthropic SDK not installed. Install with: pip install anthropic"
            )
        
        client = anthropic.Anthropic(api_key=self.api_key)
        
        model = (
            self.provider_config.text_model
            if self.provider_config
            else "claude-sonnet-4-20250514"
        )
        
        logger.debug(f"Calling Anthropic API with model: {model}")
        
        response = client.messages.create(
            model=model,
            max_tokens=self.config.max_tokens,
            temperature=self.config.temperature,
            system=AnimalHealthPrompts.SYSTEM_PROMPT,
            messages=[
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "image",
                            "source": {
                                "type": "base64",
                                "media_type": "image/jpeg",
                                "data": image_base64
                            }
                        },
                        {
                            "type": "text",
                            "text": prompt
                        }
                    ]
                }
            ],
            timeout=self.config.timeout
        )
        
        return response.content[0].text
    
    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=2, max=10),
        retry=retry_if_exception_type((TimeoutError, ConnectionError))
    )
    def _call_openai_api(
        self,
        image_base64: str,
        prompt: str
    ) -> str:
        """Call OpenAI vision API with retry logic."""
        try:
            from openai import OpenAI
        except ImportError:
            raise ImportError(
                "OpenAI SDK not installed. Install with: pip install openai"
            )
        
        client = OpenAI(api_key=self.api_key)
        
        model = (
            self.provider_config.vision_model
            if self.provider_config
            else "gpt-4o"
        )
        
        logger.debug(f"Calling OpenAI API with model: {model}")
        
        response = client.chat.completions.create(
            model=model,
            messages=[
                {
                    "role": "system",
                    "content": AnimalHealthPrompts.SYSTEM_PROMPT
                },
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt},
                        {
                            "type": "image_url",
                            "image_url": {
                                "url": f"data:image/jpeg;base64,{image_base64}"
                            }
                        }
                    ]
                }
            ],
            temperature=self.config.temperature,
            max_tokens=self.config.max_tokens,
            timeout=self.config.timeout
        )
        
        return response.choices[0].message.content
    
    def analyze_image(
        self,
        image: Image.Image,
        animal_type: str = "livestock",
        additional_context: str = ""
    ) -> AnimalHealthAnalysis:
        """
        Analyze animal image for health assessment.
        
        Args:
            image: PIL Image of the animal
            animal_type: Type of animal (cattle, goat, chicken, pig, etc.)
            additional_context: Additional symptoms or observations
            
        Returns:
            AnimalHealthAnalysis object with structured results
            
        Raises:
            ValueError: If image is invalid
            RuntimeError: If API call fails after retries
        """
        logger.info(
            f"Analyzing {animal_type} image | "
            f"Provider: {self.provider} | "
            f"Context: {bool(additional_context)}"
        )
        
        try:
            # Validate and optimize image
            image = self._validate_and_resize_image(image)
            image_base64 = self._image_to_base64(image)
            
            # Generate prompt
            prompt = AnimalHealthPrompts.get_analysis_prompt(
                animal_type=animal_type,
                context=additional_context,
                require_json=True
            )
            
            # Call appropriate API
            if self.provider == "groq":
                response_text = self._call_groq_api(image_base64, prompt)
            elif self.provider == "anthropic":
                response_text = self._call_anthropic_api(image_base64, prompt)
            elif self.provider == "openai":
                response_text = self._call_openai_api(image_base64, prompt)
            else:
                raise ValueError(f"Unsupported provider: {self.provider}")
            
            # Parse response
            result_dict = self._parse_json_response(
                response_text,
                fallback_analysis=response_text
            )
            
            # Convert to Pydantic model (validates structure)
            analysis = AnimalHealthAnalysis(**result_dict)
            
            logger.info(
                f"Analysis complete | "
                f"Issues: {len(analysis.visible_issues)} | "
                f"Requires vet: {analysis.requires_vet}"
            )
            
            return analysis
            
        except Exception as e:
            logger.error(f"Analysis failed: {str(e)}", exc_info=True)
            
            # Return error analysis
            return AnimalHealthAnalysis(
                visible_issues=[f"Analysis error: {str(e)}"],
                body_condition=BodyCondition.UNKNOWN,
                confidence=0.0,
                recommendations=[
                    "Unable to complete automated analysis",
                    "Please consult a veterinarian directly",
                    "You can try again or provide text description"
                ],
                requires_vet=True,
                urgency=UrgencyLevel.SOON,
                image_quality=ImageQuality.UNKNOWN,
                analysis_notes=f"System error: {type(e).__name__}"
            )
    
    def batch_analyze(
        self,
        images: List[Image.Image],
        animal_types: List[str],
        contexts: Optional[List[str]] = None
    ) -> List[AnimalHealthAnalysis]:
        """
        Analyze multiple animal images in batch.
        
        Args:
            images: List of PIL Images
            animal_types: List of animal types (same length as images)
            contexts: Optional list of contexts
            
        Returns:
            List of AnimalHealthAnalysis objects
        """
        if len(images) != len(animal_types):
            raise ValueError("images and animal_types must have same length")
        
        contexts = contexts or [""] * len(images)
        
        results = []
        for i, (image, animal_type, context) in enumerate(
            zip(images, animal_types, contexts)
        ):
            try:
                logger.info(f"Batch analysis {i+1}/{len(images)}")
                result = self.analyze_image(image, animal_type, context)
                results.append(result)
            except Exception as e:
                logger.error(f"Batch item {i} failed: {e}")
                results.append(AnimalHealthAnalysis(
                    visible_issues=[f"Batch error: {str(e)}"],
                    requires_vet=True
                ))
        
        return results


# ==================== CONVENIENCE FUNCTIONS ====================

def analyze_animal_health(
    image: Image.Image,
    animal_type: str = "livestock",
    context: str = "",
    provider: str = "groq"
) -> AnimalHealthAnalysis:
    """
    Convenience function for quick animal health analysis.
    
    Example:
        result = analyze_animal_health(
            image=Image.open("cow.jpg"),
            animal_type="cattle",
            context="Not eating",
            provider="groq"
        )
    """
    analyzer = AnimalHealthVision(provider=provider)
    return analyzer.analyze_image(image, animal_type, context)


# ==================== TESTING ====================

def test_animal_vision():
    """Test function for animal vision"""
    print("🧪 Testing AnimalHealthVision...\n")
    
    try:
        analyzer = AnimalHealthVision(provider="groq")
        print(f"✅ Initialized with provider: {analyzer.provider}")
        print(f"   Max image size: {analyzer.config.max_image_size}px")
        print(f"   JPEG quality: {analyzer.config.jpeg_quality}%")
    except Exception as e:
        print(f"❌ Initialization failed: {e}")


if __name__ == "__main__":
    test_animal_vision()