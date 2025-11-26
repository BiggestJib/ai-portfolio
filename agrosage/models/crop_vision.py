# models/crop_vision.py
"""
Crop Disease Detection using Computer Vision.

This module provides a production-ready interface for detecting
plant diseases from images using pre-trained transformers models.

Features:
    - Lazy model loading (memory efficient)
    - Automatic device selection (CPU/CUDA/MPS)
    - Image validation and preprocessing
    - Confidence thresholding
    - Comprehensive error handling
    - Performance monitoring
"""

import logging
import time
from pathlib import Path
from typing import List, Dict, Optional, Tuple, Union
from functools import lru_cache

import torch
from PIL import Image
from transformers import pipeline, Pipeline
from pydantic import BaseModel, Field, validator

# Setup logging
logger = logging.getLogger(__name__)


# ==================== DATA MODELS ====================

class PredictionResult(BaseModel):
    """Structured prediction result"""
    disease: str = Field(..., description="Human-readable disease name")
    crop: str = Field(..., description="Detected crop type")
    confidence: float = Field(..., ge=0.0, le=1.0, description="Prediction confidence")
    is_healthy: bool = Field(..., description="Whether plant is healthy")
    raw_label: str = Field(..., description="Original model label")
    severity: Optional[str] = Field(None, description="Disease severity estimate")
    
    class Config:
        frozen = True  # Make immutable


class VisionModelConfig(BaseModel):
    """Configuration for vision model"""
    model_name: str
    device: Union[int, str] = -1
    confidence_threshold: float = Field(default=0.1, ge=0.0, le=1.0)
    max_image_size: int = Field(default=1024, gt=0)
    top_k: int = Field(default=3, gt=0, le=10)
    
    @validator("device")
    def validate_device(cls, v):
        """Ensure device is valid"""
        if isinstance(v, int) and v < -1:
            raise ValueError("Device must be -1 (CPU) or >= 0 (GPU)")
        return v


# ==================== DISEASE MAPPING ====================

class DiseaseMapper:
    """
    Maps raw model labels to clean, human-readable disease names.
    
    This class can be extended to load mappings from external files
    or databases for easier maintenance.
    """
    
    # Complete disease mapping (38 PlantVillage classes)
    DISEASE_MAP = {
        # Apple diseases
        'apple___apple_scab': 'Apple Scab',
        'apple___black_rot': 'Apple Black Rot',
        'apple___cedar_apple_rust': 'Cedar Apple Rust',
        'apple___healthy': 'Healthy Apple',
        
        # Blueberry
        'blueberry___healthy': 'Healthy Blueberry',
        
        # Cherry
        'cherry___powdery_mildew': 'Cherry Powdery Mildew',
        'cherry___healthy': 'Healthy Cherry',
        
        # Corn
        'corn___cercospora_leaf_spot': 'Corn Cercospora Leaf Spot',
        'corn___common_rust': 'Corn Common Rust',
        'corn___northern_leaf_blight': 'Corn Northern Leaf Blight',
        'corn___healthy': 'Healthy Corn',
        
        # Grape
        'grape___black_rot': 'Grape Black Rot',
        'grape___esca_(black_measles)': 'Grape Esca (Black Measles)',
        'grape___leaf_blight_(isariopsis_leaf_spot)': 'Grape Leaf Blight',
        'grape___healthy': 'Healthy Grape',
        
        # Orange
        'orange___haunglongbing_(citrus_greening)': 'Citrus Greening Disease',
        
        # Peach
        'peach___bacterial_spot': 'Peach Bacterial Spot',
        'peach___healthy': 'Healthy Peach',
        
        # Pepper
        'pepper,_bell___bacterial_spot': 'Bell Pepper Bacterial Spot',
        'pepper,_bell___healthy': 'Healthy Bell Pepper',
        
        # Potato
        'potato___early_blight': 'Potato Early Blight',
        'potato___late_blight': 'Potato Late Blight',
        'potato___healthy': 'Healthy Potato',
        
        # Raspberry
        'raspberry___healthy': 'Healthy Raspberry',
        
        # Soybean
        'soybean___healthy': 'Healthy Soybean',
        
        # Squash
        'squash___powdery_mildew': 'Squash Powdery Mildew',
        
        # Strawberry
        'strawberry___leaf_scorch': 'Strawberry Leaf Scorch',
        'strawberry___healthy': 'Healthy Strawberry',
        
        # Tomato
        'tomato___bacterial_spot': 'Tomato Bacterial Spot',
        'tomato___early_blight': 'Tomato Early Blight',
        'tomato___late_blight': 'Tomato Late Blight',
        'tomato___leaf_mold': 'Tomato Leaf Mold',
        'tomato___septoria_leaf_spot': 'Tomato Septoria Leaf Spot',
        'tomato___spider_mites_two_spotted_spider_mite': 'Tomato Spider Mites',
        'tomato___target_spot': 'Tomato Target Spot',
        'tomato___mosaic_virus': 'Tomato Mosaic Virus',
        'tomato___yellow_leaf_curl_virus': 'Tomato Yellow Leaf Curl Virus',
        'tomato___healthy': 'Healthy Tomato',
    }
    
    @classmethod
    def clean_label(cls, raw_label: str) -> str:
        """Convert raw label to clean name"""
        return cls.DISEASE_MAP.get(
            raw_label.lower(),
            raw_label.replace('___', ' - ').replace('_', ' ').title()
        )
    
    @classmethod
    def parse_label(cls, raw_label: str) -> Tuple[str, str]:
        """
        Extract crop and disease from label.
        
        Returns:
            Tuple of (crop, disease)
        """
        if '___' in raw_label:
            parts = raw_label.split('___', 1)
            crop = parts[0].replace('_', ' ').title()
            disease = parts[1].replace('_', ' ').title()
        else:
            crop = "Unknown"
            disease = raw_label.replace('_', ' ').title()
        
        return crop, disease
    
    @classmethod
    def estimate_severity(cls, disease: str, confidence: float) -> str:
        """
        Estimate disease severity based on name and confidence.
        
        Returns:
            "Mild", "Moderate", or "Severe"
        """
        severe_keywords = ['blight', 'rot', 'virus', 'wilt']
        is_severe_disease = any(kw in disease.lower() for kw in severe_keywords)
        
        if confidence > 0.8 and is_severe_disease:
            return "Severe"
        elif confidence > 0.5:
            return "Moderate"
        else:
            return "Mild"


# ==================== VISION MODEL ====================

class CropDiseaseVision:
    """
    Production-ready crop disease detection model.
    
    Features:
        - Lazy model loading (saves memory)
        - Automatic device selection
        - Image validation and preprocessing
        - Confidence filtering
        - Performance monitoring
    
    Example:
        detector = CropDiseaseVision()
        image = Image.open("sick_tomato.jpg")
        predictions = detector.predict(image, top_k=3)
        
        for pred in predictions:
            print(f"{pred.disease}: {pred.confidence:.1%}")
    """
    
    def __init__(
        self,
        model_name: Optional[str] = None,
        device: Optional[Union[int, str]] = None,
        confidence_threshold: float = 0.1
    ):
        """
        Initialize crop disease detector.
        
        Args:
            model_name: HuggingFace model identifier
            device: Compute device (-1 for CPU, 0+ for GPU, "mps" for Apple Silicon)
            confidence_threshold: Minimum confidence for predictions
        """
        # Load config from settings if not provided
        if model_name is None:
            try:
                from config.settings import settings
                model_name = settings.vision.crop_disease_model
            except ImportError:
                model_name = "linkanjarad/mobilenet_v2_1.0_224-plant-disease-identification"
        
        # Auto-detect device if not specified
        if device is None:
            device = self._auto_detect_device()
        
        # Store configuration
        self.config = VisionModelConfig(
            model_name=model_name,
            device=device,
            confidence_threshold=confidence_threshold
        )
        
        # Lazy-loaded classifier (will be initialized on first use)
        self._classifier: Optional[Pipeline] = None
        self._model_load_time: Optional[float] = None
        
        logger.info(
            f"CropDiseaseVision initialized | "
            f"Model: {model_name} | Device: {device}"
        )
    
    def _auto_detect_device(self) -> Union[int, str]:
        """
        Automatically detect best available device.
        
        Returns:
            Device identifier
        """
        try:
            if torch.cuda.is_available():
                # Check if GPU has enough memory
                gpu_memory = torch.cuda.get_device_properties(0).total_memory
                if gpu_memory > 2 * 1024**3:  # > 2GB
                    logger.info("CUDA GPU detected and selected")
                    return 0
                else:
                    logger.warning("GPU has insufficient memory, using CPU")
            
            if hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
                logger.info("Apple Silicon (MPS) detected and selected")
                return "mps"
            
            logger.info("Using CPU for inference")
            return -1
            
        except Exception as e:
            logger.warning(f"Device detection failed: {e}, defaulting to CPU")
            return -1
    
    @property
    def classifier(self) -> Pipeline:
        """
        Lazy-load the classifier pipeline.
        
        This ensures the model is only loaded when actually needed,
        saving memory during application startup.
        """
        if self._classifier is None:
            logger.info(f"Loading model: {self.config.model_name}")
            start_time = time.time()
            
            try:
                self._classifier = pipeline(
                    "image-classification",
                    model=self.config.model_name,
                    device=self.config.device
                )
                
                self._model_load_time = time.time() - start_time
                logger.info(f"Model loaded in {self._model_load_time:.2f}s")
                
            except Exception as e:
                logger.error(f"Failed to load model: {e}")
                raise RuntimeError(
                    f"Could not load vision model '{self.config.model_name}'. "
                    f"Error: {str(e)}"
                ) from e
        
        return self._classifier
    
    def _validate_and_preprocess(self, image: Image.Image) -> Image.Image:
        """
        Validate and preprocess input image.
        
        Args:
            image: Input PIL Image
            
        Returns:
            Preprocessed PIL Image
            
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
        
        # Resize if too large (for memory efficiency)
        max_size = self.config.max_image_size
        if max(image.size) > max_size:
            logger.debug(f"Resizing image from {image.size} to fit {max_size}px")
            image.thumbnail((max_size, max_size), Image.Resampling.LANCZOS)
        
        # Validate minimum size
        if min(image.size) < 50:
            raise ValueError(
                f"Image too small ({image.size}). "
                f"Minimum dimension should be at least 50px"
            )
        
        return image
    
    def predict(
        self,
        image: Image.Image,
        top_k: Optional[int] = None,
        return_all: bool = False
    ) -> List[PredictionResult]:
        """
        Predict crop disease from image.
        
        Args:
            image: PIL Image of crop/plant
            top_k: Number of top predictions (default from config)
            return_all: If True, include predictions below threshold
            
        Returns:
            List of PredictionResult objects sorted by confidence
            
        Raises:
            ValueError: If image is invalid
            RuntimeError: If prediction fails
        """
        # Use config value if not specified
        if top_k is None:
            top_k = self.config.top_k
        
        # Validate and preprocess
        try:
            image = self._validate_and_preprocess(image)
        except Exception as e:
            logger.error(f"Image validation failed: {e}")
            raise ValueError(f"Invalid image: {str(e)}") from e
        
        # Run inference
        try:
            logger.debug(f"Running inference with top_k={top_k}")
            start_time = time.time()
            
            raw_predictions = self.classifier(image, top_k=top_k)
            
            inference_time = time.time() - start_time
            logger.debug(f"Inference completed in {inference_time:.3f}s")
            
        except Exception as e:
            logger.error(f"Prediction failed: {e}", exc_info=True)
            raise RuntimeError(f"Model inference failed: {str(e)}") from e
        
        # Process results
        predictions = []
        for pred in raw_predictions:
            confidence = pred['score']
            
            # Skip low-confidence predictions unless return_all=True
            if not return_all and confidence < self.config.confidence_threshold:
                continue
            
            raw_label = pred['label']
            clean_label = DiseaseMapper.clean_label(raw_label)
            crop, disease = DiseaseMapper.parse_label(raw_label)
            
            predictions.append(PredictionResult(
                disease=clean_label,
                crop=crop,
                confidence=confidence,
                is_healthy='healthy' in raw_label.lower(),
                raw_label=raw_label,
                severity=DiseaseMapper.estimate_severity(clean_label, confidence)
            ))
        
        logger.info(
            f"Generated {len(predictions)} predictions | "
            f"Top: {predictions[0].disease if predictions else 'None'} "
            f"({predictions[0].confidence:.1%})" if predictions else ""
        )
        
        return predictions
    
    def is_crop_image(self, image: Image.Image, threshold: float = 0.15) -> bool:
        """
        Quick validation that image appears to be a crop/plant.
        
        Args:
            image: PIL Image to check
            threshold: Minimum confidence to consider it a crop
            
        Returns:
            True if image appears to be a plant/crop
        """
        try:
            image = self._validate_and_preprocess(image)
            result = self.classifier(image, top_k=1)[0]
            
            is_crop = result['score'] > threshold
            logger.debug(
                f"Crop detection: {is_crop} "
                f"(confidence: {result['score']:.1%})"
            )
            
            return is_crop
            
        except Exception as e:
            logger.warning(f"Crop detection failed: {e}")
            return False
    
    def batch_predict(
        self,
        images: List[Image.Image],
        top_k: int = 3
    ) -> List[List[PredictionResult]]:
        """
        Predict diseases for multiple images (batch processing).
        
        Args:
            images: List of PIL Images
            top_k: Number of predictions per image
            
        Returns:
            List of prediction lists (one per image)
        """
        results = []
        
        for i, image in enumerate(images):
            try:
                preds = self.predict(image, top_k=top_k)
                results.append(preds)
            except Exception as e:
                logger.error(f"Batch prediction failed for image {i}: {e}")
                results.append([])
        
        return results
    
    def get_stats(self) -> Dict[str, any]:
        """
        Get model statistics and status.
        
        Returns:
            Dict with model info and performance metrics
        """
        return {
            "model_name": self.config.model_name,
            "device": str(self.config.device),
            "is_loaded": self._classifier is not None,
            "load_time_seconds": self._model_load_time,
            "confidence_threshold": self.config.confidence_threshold,
            "supported_diseases": len(DiseaseMapper.DISEASE_MAP)
        }
    
    def unload_model(self) -> None:
        """
        Unload model from memory (useful for memory management).
        """
        if self._classifier is not None:
            logger.info("Unloading vision model from memory")
            self._classifier = None
            
            # Force garbage collection
            import gc
            gc.collect()
            
            if torch.cuda.is_available():
                torch.cuda.empty_cache()


# ==================== FACTORY FUNCTION ====================

@lru_cache(maxsize=1)
def get_crop_vision_model() -> CropDiseaseVision:
    """
    Get singleton crop vision model instance.
    
    This ensures only one model is loaded in memory.
    """
    return CropDiseaseVision()


# ==================== TESTING ====================

def test_crop_vision():
    """Simple test function"""
    print("🧪 Testing CropDiseaseVision...\n")
    
    detector = CropDiseaseVision()
    
    # Print stats
    stats = detector.get_stats()
    print("📊 Model Stats:")
    for key, value in stats.items():
        print(f"   {key}: {value}")
    
    print(f"\n✅ Test completed")


if __name__ == "__main__":
    test_crop_vision()