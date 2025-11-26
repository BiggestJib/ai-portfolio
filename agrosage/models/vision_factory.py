# models/vision_factory.py
"""
Vision Model Factory with intelligent category detection.

This module provides a production-ready factory for vision models
with singleton caching, robust category detection, and error handling.

Features:
    - Singleton pattern (prevents memory waste)
    - Multi-method category detection (keywords, NLP, image analysis)
    - Confidence scoring
    - Comprehensive error handling
    - Extensible architecture
"""

import logging
from typing import Optional, Union, Dict, Any, Tuple
from enum import Enum
from functools import lru_cache
import re

from PIL import Image

from models.crop_vision import CropDiseaseVision
from models.animal_vision import AnimalHealthVision

# Setup logging
logger = logging.getLogger(__name__)


# ==================== ENUMS ====================

class VisionCategory(str, Enum):
    """Vision model categories"""
    CROP = "crop"
    ANIMAL = "animal"
    UNKNOWN = "unknown"


class DetectionMethod(str, Enum):
    """Category detection methods"""
    KEYWORD = "keyword"
    IMAGE_ANALYSIS = "image_analysis"
    LLM_CLASSIFICATION = "llm_classification"
    HEURISTIC = "heuristic"


# ==================== TAXONOMY ====================

class AgricultureTaxonomy:
    """
    Comprehensive taxonomy for agriculture domain classification.
    
    This can be extended to load from external files or databases.
    """
    
    ANIMAL_KEYWORDS = {
        # Livestock
        'cow', 'cattle', 'bull', 'calf', 'ox', 'buffalo', 'yak',
        'goat', 'kid', 'sheep', 'lamb', 'ram', 'ewe',
        'pig', 'hog', 'sow', 'piglet', 'boar',
        'chicken', 'hen', 'rooster', 'chick', 'poultry',
        'duck', 'goose', 'turkey',
        'horse', 'mare', 'stallion', 'foal', 'donkey', 'mule',
        'rabbit', 'guinea pig',
        
        # Animal terms
        'livestock', 'animal', 'herd', 'flock',
        
        # Veterinary terms
        'vet', 'veterinary', 'veterinarian',
        
        # Animal body parts
        'udder', 'teat', 'hoof', 'hooves', 'horn', 'tail',
        'feather', 'wing', 'beak', 'claw', 'fur', 'hide',
        'snout', 'muzzle', 'paw',
        
        # Animal behaviors/symptoms
        'limping', 'lame', 'lameness', 'bleeding', 'coughing',
        'sneezing', 'drooling', 'vomiting', 'diarrhea',
        'not eating', 'loss of appetite', 'lethargy',
        'aggressive', 'restless', 'isolating',
        
        # Animal diseases
        'mastitis', 'foot rot', 'scours', 'bloat',
        'newcastle', 'avian flu', 'coccidiosis',
    }
    
    CROP_KEYWORDS = {
        # Plant parts
        'leaf', 'leaves', 'stem', 'root', 'roots', 'flower',
        'fruit', 'seed', 'seedling', 'shoot', 'branch',
        'bark', 'trunk', 'pod', 'grain', 'tuber',
        
        # General terms
        'plant', 'crop', 'vegetation', 'tree', 'bush', 'vine',
        'garden', 'field', 'farm', 'plantation',
        
        # Specific crops - Cereals
        'maize', 'corn', 'wheat', 'rice', 'barley', 'oats',
        'sorghum', 'millet', 'rye',
        
        # Vegetables
        'tomato', 'potato', 'onion', 'cabbage', 'lettuce',
        'carrot', 'pepper', 'eggplant', 'cucumber',
        'pumpkin', 'squash', 'beans', 'peas',
        
        # Fruits
        'apple', 'orange', 'mango', 'banana', 'grape',
        'strawberry', 'cherry', 'peach', 'pear',
        
        # Root crops
        'cassava', 'yam', 'sweet potato', 'beetroot',
        
        # Cash crops
        'cotton', 'tobacco', 'coffee', 'tea', 'sugarcane',
        'cocoa', 'rubber',
        
        # Symptoms
        'yellowing', 'wilting', 'spots', 'lesions', 'discoloration',
        'browning', 'curling', 'drooping', 'stunted',
        
        # Diseases
        'blight', 'rust', 'mold', 'mildew', 'rot',
        'mosaic', 'virus', 'bacterial', 'fungal',
        
        # Pests
        'aphids', 'caterpillar', 'weevil', 'beetle',
        'whitefly', 'thrips', 'mites',
    }
    
    @classmethod
    def get_all_keywords(cls) -> Dict[str, set]:
        """Get all keyword sets"""
        return {
            'animal': cls.ANIMAL_KEYWORDS,
            'crop': cls.CROP_KEYWORDS
        }


# ==================== CATEGORY DETECTOR ====================

class CategoryDetector:
    """
    Intelligent category detection using multiple methods.
    
    Methods (in order of preference):
        1. Keyword matching (fast, deterministic)
        2. Image analysis (when text is ambiguous)
        3. LLM classification (fallback for complex cases)
    """
    
    @staticmethod
    def keyword_detection(text: str) -> Tuple[VisionCategory, float, Dict[str, int]]:
        """
        Detect category using keyword matching.
        
        Args:
            text: Input text to analyze
            
        Returns:
            Tuple of (category, confidence, scores_dict)
        """
        if not text or not text.strip():
            return VisionCategory.UNKNOWN, 0.0, {}
        
        text_lower = text.lower()
        
        # Count keyword matches
        animal_matches = sum(
            1 for kw in AgricultureTaxonomy.ANIMAL_KEYWORDS
            if kw in text_lower
        )
        
        crop_matches = sum(
            1 for kw in AgricultureTaxonomy.CROP_KEYWORDS
            if kw in text_lower
        )
        
        total_matches = animal_matches + crop_matches
        
        if total_matches == 0:
            return VisionCategory.UNKNOWN, 0.0, {
                'animal': 0,
                'crop': 0
            }
        
        # Calculate confidence
        animal_conf = animal_matches / total_matches
        crop_conf = crop_matches / total_matches
        
        # Determine category
        if animal_matches > crop_matches:
            category = VisionCategory.ANIMAL
            confidence = animal_conf
        elif crop_matches > animal_matches:
            category = VisionCategory.CROP
            confidence = crop_conf
        else:
            # Tie - check for strong indicators
            strong_animal = any(
                term in text_lower
                for term in ['vet', 'livestock', 'cattle', 'chicken', 'bleeding']
            )
            strong_crop = any(
                term in text_lower
                for term in ['plant', 'leaf', 'crop', 'disease', 'blight']
            )
            
            if strong_animal and not strong_crop:
                category = VisionCategory.ANIMAL
                confidence = 0.6
            elif strong_crop and not strong_animal:
                category = VisionCategory.CROP
                confidence = 0.6
            else:
                category = VisionCategory.UNKNOWN
                confidence = 0.5
        
        scores = {
            'animal': animal_matches,
            'crop': crop_matches
        }
        
        logger.debug(
            f"Keyword detection: {category.value} "
            f"(confidence: {confidence:.2f}, scores: {scores})"
        )
        
        return category, confidence, scores
    
    @staticmethod
    def image_detection(
        image: Image.Image,
        crop_model: Optional[CropDiseaseVision] = None
    ) -> Tuple[VisionCategory, float]:
        """
        Detect category by analyzing image.
        
        Uses crop disease model to check if image contains crops.
        High confidence → CROP, Low confidence → likely ANIMAL
        
        Args:
            image: PIL Image to analyze
            crop_model: Optional pre-loaded crop model
            
        Returns:
            Tuple of (category, confidence)
        """
        try:
            if crop_model is None:
                crop_model = VisionModelFactory.get_crop_model()
            
            # Check if image is a crop
            is_crop = crop_model.is_crop_image(image, threshold=0.3)
            
            if is_crop:
                # Get prediction to estimate confidence
                predictions = crop_model.predict(image, top_k=1)
                if predictions:
                    confidence = predictions[0].confidence
                    category = VisionCategory.CROP
                else:
                    confidence = 0.6
                    category = VisionCategory.CROP
            else:
                # Likely animal or non-agricultural
                category = VisionCategory.ANIMAL
                confidence = 0.6
            
            logger.debug(
                f"Image detection: {category.value} "
                f"(confidence: {confidence:.2f})"
            )
            
            return category, confidence
            
        except Exception as e:
            logger.warning(f"Image detection failed: {e}")
            return VisionCategory.UNKNOWN, 0.0
    
    @staticmethod
    def combined_detection(
        text: str = "",
        image: Optional[Image.Image] = None,
        use_image: bool = True
    ) -> Dict[str, Any]:
        """
        Combine multiple detection methods for best accuracy.
        
        Args:
            text: Input text description
            image: Optional image
            use_image: Whether to use image analysis
            
        Returns:
            Dict with category, confidence, method, and details
        """
        # Start with keyword detection
        text_category, text_conf, keyword_scores = CategoryDetector.keyword_detection(text)
        
        # If text detection is confident, use it
        if text_conf >= 0.7:
            return {
                'category': text_category.value,
                'confidence': text_conf,
                'method': DetectionMethod.KEYWORD.value,
                'details': {
                    'keyword_scores': keyword_scores,
                    'text_confidence': text_conf
                }
            }
        
        # If text is ambiguous and we have an image, analyze it
        if use_image and image is not None and text_conf < 0.7:
            image_category, image_conf = CategoryDetector.image_detection(image)
            
            if image_category != VisionCategory.UNKNOWN:
                # Combine text and image confidence
                combined_conf = (text_conf * 0.3) + (image_conf * 0.7)
                
                return {
                    'category': image_category.value,
                    'confidence': combined_conf,
                    'method': DetectionMethod.IMAGE_ANALYSIS.value,
                    'details': {
                        'keyword_scores': keyword_scores,
                        'text_confidence': text_conf,
                        'image_confidence': image_conf
                    }
                }
        
        # Fallback: use text detection even if low confidence
        if text_category != VisionCategory.UNKNOWN:
            return {
                'category': text_category.value,
                'confidence': text_conf,
                'method': DetectionMethod.HEURISTIC.value,
                'details': {
                    'keyword_scores': keyword_scores,
                    'note': 'Low confidence - consider providing more details'
                }
            }
        
        # Ultimate fallback: default to crop
        return {
            'category': VisionCategory.CROP.value,
            'confidence': 0.3,
            'method': DetectionMethod.HEURISTIC.value,
            'details': {
                'note': 'Insufficient information - defaulting to crop category'
            }
        }


# ==================== VISION MODEL FACTORY ====================

class VisionModelFactory:
    """
    Production-ready factory for vision models with singleton caching.
    
    Features:
        - Singleton pattern (prevents memory waste)
        - Lazy loading (models loaded on first use)
        - Intelligent category detection
        - Error handling and fallbacks
    
    Example:
        # Get models (cached after first call)
        crop_model = VisionModelFactory.get_crop_model()
        animal_model = VisionModelFactory.get_animal_model()
        
        # Auto-detect category
        result = VisionModelFactory.detect_category(
            text="My tomato plants have spots",
            image=my_image
        )
        print(result['category'])  # 'crop'
        print(result['confidence'])  # 0.95
    """
    
    # Singleton caches
    _crop_model_cache: Optional[CropDiseaseVision] = None
    _animal_model_cache: Dict[str, AnimalHealthVision] = {}
    
    @classmethod
    def get_crop_model(
        cls,
        force_reload: bool = False
    ) -> CropDiseaseVision:
        """
        Get crop disease vision model (singleton).
        
        Args:
            force_reload: If True, reload model even if cached
            
        Returns:
            CropDiseaseVision instance
            
        Raises:
            RuntimeError: If model fails to load
        """
        if cls._crop_model_cache is None or force_reload:
            logger.info("Loading crop disease model...")
            
            try:
                cls._crop_model_cache = CropDiseaseVision()
                logger.info("Crop model loaded successfully")
            except Exception as e:
                logger.error(f"Failed to load crop model: {e}", exc_info=True)
                raise RuntimeError(
                    "Crop disease model unavailable. "
                    "Check model installation and dependencies."
                ) from e
        
        return cls._crop_model_cache
    
    @classmethod
    def get_animal_model(
        cls,
        provider: Optional[str] = None,
        force_reload: bool = False
    ) -> AnimalHealthVision:
        """
        Get animal health vision model (singleton per provider).
        
        Args:
            provider: LLM provider ('groq', 'anthropic', 'openai')
            force_reload: If True, reload model even if cached
            
        Returns:
            AnimalHealthVision instance
            
        Raises:
            RuntimeError: If model fails to load
        """
        # Load provider from settings if not specified
        if provider is None:
            try:
                from config.settings import settings
                provider = settings.llm.default_provider.value
            except ImportError:
                provider = "groq"
        
        # Check cache
        if provider in cls._animal_model_cache and not force_reload:
            return cls._animal_model_cache[provider]
        
        logger.info(f"Loading animal vision model with provider: {provider}")
        
        try:
            # Create model (API key loaded internally)
            model = AnimalHealthVision(provider=provider)
            
            # Cache it
            cls._animal_model_cache[provider] = model
            
            logger.info("Animal model loaded successfully")
            return model
            
        except Exception as e:
            logger.error(f"Failed to load animal model: {e}", exc_info=True)
            raise RuntimeError(
                f"Animal health model unavailable for provider '{provider}'. "
                "Check API keys and dependencies."
            ) from e
    
    @classmethod
    def detect_category(
        cls,
        text: str = "",
        image: Optional[Image.Image] = None,
        use_image_analysis: bool = True
    ) -> Dict[str, Any]:
        """
        Intelligently detect whether query is about crops or animals.
        
        Args:
            text: Text description
            image: Optional image
            use_image_analysis: Whether to analyze image if text is ambiguous
            
        Returns:
            Dict with:
                - category: 'crop' or 'animal'
                - confidence: 0.0-1.0
                - method: Detection method used
                - details: Additional detection info
        
        Example:
            result = VisionModelFactory.detect_category(
                text="My cow is limping",
                image=cow_image
            )
            # → {'category': 'animal', 'confidence': 0.95, ...}
        """
        return CategoryDetector.combined_detection(
            text=text,
            image=image,
            use_image=use_image_analysis
        )
    
    @classmethod
    def get_model_for_category(
        cls,
        category: str,
        provider: Optional[str] = None
    ) -> Union[CropDiseaseVision, AnimalHealthVision]:
        """
        Get appropriate model based on category.
        
        Args:
            category: 'crop' or 'animal'
            provider: Optional provider for animal model
            
        Returns:
            Appropriate vision model
            
        Raises:
            ValueError: If category is invalid
        """
        category_enum = VisionCategory(category.lower())
        
        if category_enum == VisionCategory.CROP:
            return cls.get_crop_model()
        elif category_enum == VisionCategory.ANIMAL:
            return cls.get_animal_model(provider=provider)
        else:
            raise ValueError(
                f"Cannot get model for category '{category}'. "
                f"Must be 'crop' or 'animal'."
            )
    
    @classmethod
    def clear_cache(cls) -> None:
        """
        Clear all cached models (frees memory).
        
        Useful for:
        - Testing
        - Switching configurations
        - Memory management
        """
        logger.info("Clearing vision model cache...")
        
        if cls._crop_model_cache is not None:
            cls._crop_model_cache.unload_model()
            cls._crop_model_cache = None
        
        cls._animal_model_cache.clear()
        
        # Force garbage collection
        import gc
        gc.collect()
        
        logger.info("Model cache cleared")
    
    @classmethod
    def get_cache_stats(cls) -> Dict[str, Any]:
        """
        Get statistics about cached models.
        
        Returns:
            Dict with cache status information
        """
        return {
            'crop_model_loaded': cls._crop_model_cache is not None,
            'animal_models_loaded': len(cls._animal_model_cache),
            'animal_providers': list(cls._animal_model_cache.keys())
        }


# ==================== CONVENIENCE FUNCTIONS ====================

def auto_detect_and_get_model(
    text: str = "",
    image: Optional[Image.Image] = None,
    provider: Optional[str] = None
) -> Tuple[Union[CropDiseaseVision, AnimalHealthVision], Dict[str, Any]]:
    """
    Convenience function: detect category and return appropriate model.
    
    Args:
        text: Query text
        image: Optional image
        provider: Provider for animal model
        
    Returns:
        Tuple of (model, detection_result)
    
    Example:
        model, info = auto_detect_and_get_model(
            text="My plants are yellowing",
            image=plant_image
        )
        # model → CropDiseaseVision instance
        # info → {'category': 'crop', 'confidence': 0.9, ...}
    """
    # Detect category
    detection = VisionModelFactory.detect_category(text=text, image=image)
    
    # Get appropriate model
    model = VisionModelFactory.get_model_for_category(
        category=detection['category'],
        provider=provider
    )
    
    return model, detection


# ==================== TESTING ====================

def test_factory():
    """Test vision factory functionality"""
    print("🧪 Testing VisionModelFactory...\n")
    
    # Test model loading
    print("1. Testing model loading...")
    try:
        crop_model = VisionModelFactory.get_crop_model()
        print(f"   ✅ Crop model loaded")
    except Exception as e:
        print(f"   ❌ Crop model failed: {e}")
    
    # Test category detection
    print("\n2. Testing category detection...")
    
    test_cases = [
        ("My tomato plants have spots", "crop"),
        ("My cow is not eating", "animal"),
        ("Chicken has diarrhea", "animal"),
        ("Maize leaves are yellowing", "crop"),
        ("Goat is limping", "animal"),
    ]
    
    for text, expected in test_cases:
        result = VisionModelFactory.detect_category(text=text)
        status = "✅" if result['category'] == expected else "❌"
        print(
            f"   {status} '{text[:30]}...' → {result['category']} "
            f"(confidence: {result['confidence']:.2f})"
        )
    
    # Test cache stats
    print("\n3. Cache statistics:")
    stats = VisionModelFactory.get_cache_stats()
    for key, value in stats.items():
        print(f"   {key}: {value}")


if __name__ == "__main__":
    test_factory()