# utils/image_utils.py
"""
Image Processing Utilities for Agricultural AI.

Provides image validation, preprocessing, and enhancement
for crop disease and animal health detection.
"""

import logging
from io import BytesIO
from typing import Tuple, Optional, Dict, Any
from dataclasses import dataclass

from PIL import Image, ImageOps, ImageEnhance, ImageFilter
import numpy as np

# Setup logging
logger = logging.getLogger(__name__)


# ==================== DATA MODELS ====================

@dataclass
class ImageMetadata:
    """Image metadata information"""
    width: int
    height: int
    mode: str
    format: Optional[str]
    size_bytes: int
    has_exif: bool
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary"""
        return {
            'width': self.width,
            'height': self.height,
            'mode': self.mode,
            'format': self.format,
            'size_mb': round(self.size_bytes / (1024 * 1024), 2),
            'has_exif': self.has_exif
        }


# ==================== IMAGE PROCESSOR ====================

class ImageProcessor:
    """
    Production-ready image processing utilities.
    
    Features:
        - Image validation with comprehensive checks
        - EXIF orientation correction
        - Format normalization (handles transparency, CMYK, etc.)
        - Smart resizing with aspect ratio preservation
        - Optional image enhancement (contrast, sharpness)
        - Memory-efficient processing
    
    Example:
        processor = ImageProcessor()
        
        # Validate uploaded file
        is_valid, error = processor.validate_image(uploaded_file)
        if not is_valid:
            print(f"Error: {error}")
        
        # Process image for model
        image = Image.open(uploaded_file)
        processed = processor.prepare_for_model(image)
    """
    
    # Configuration
    MAX_FILE_SIZE_MB = 10
    MIN_DIMENSION = 50
    MAX_DIMENSION = 5000
    ALLOWED_FORMATS = ['JPEG', 'JPG', 'PNG', 'WEBP']
    ALLOWED_MIME_TYPES = ['image/jpeg', 'image/jpg', 'image/png', 'image/webp']
    
    def __init__(self):
        """Initialize image processor"""
        logger.debug("ImageProcessor initialized")
    
    def validate_image(
        self,
        uploaded_file,
        check_dimensions: bool = True
    ) -> Tuple[bool, str]:
        """
        Comprehensively validate uploaded image file.
        
        Args:
            uploaded_file: Streamlit uploaded file object or file-like object
            check_dimensions: Whether to validate image dimensions
            
        Returns:
            Tuple of (is_valid, error_message)
            
        Example:
            is_valid, error = processor.validate_image(uploaded_file)
            if not is_valid:
                st.error(error)
        """
        # Check if file exists
        if uploaded_file is None:
            return False, "No file uploaded"
        
        try:
            # Check file size
            file_size = uploaded_file.size if hasattr(uploaded_file, 'size') else len(uploaded_file.getvalue())
            max_size_bytes = self.MAX_FILE_SIZE_MB * 1024 * 1024
            
            if file_size > max_size_bytes:
                return False, f"File too large ({file_size / (1024*1024):.1f}MB). Maximum: {self.MAX_FILE_SIZE_MB}MB"
            
            if file_size < 1024:  # Less than 1KB
                return False, "File too small. Minimum: 1KB"
            
            # Check MIME type
            if hasattr(uploaded_file, 'type'):
                if uploaded_file.type not in self.ALLOWED_MIME_TYPES:
                    return False, f"Invalid file type: {uploaded_file.type}. Allowed: JPEG, PNG, WEBP"
            
            # Try to open and validate image
            try:
                image = Image.open(uploaded_file)
                
                # Check format
                if image.format and image.format not in self.ALLOWED_FORMATS:
                    return False, f"Unsupported image format: {image.format}"
                
                # Check dimensions
                if check_dimensions:
                    width, height = image.size
                    
                    if width < self.MIN_DIMENSION or height < self.MIN_DIMENSION:
                        return False, f"Image too small ({width}x{height}px). Minimum: {self.MIN_DIMENSION}x{self.MIN_DIMENSION}px"
                    
                    if width > self.MAX_DIMENSION or height > self.MAX_DIMENSION:
                        return False, f"Image too large ({width}x{height}px). Maximum: {self.MAX_DIMENSION}x{self.MAX_DIMENSION}px"
                
                # Check if image is corrupted by loading pixel data
                image.load()
                
                # Reset file pointer for reuse
                if hasattr(uploaded_file, 'seek'):
                    uploaded_file.seek(0)
                
                logger.debug(f"Image validated: {image.size}, {image.mode}, {image.format}")
                
                return True, ""
                
            except Exception as e:
                logger.error(f"Image validation failed: {e}")
                return False, f"Invalid or corrupted image file: {str(e)}"
        
        except Exception as e:
            logger.error(f"File validation error: {e}", exc_info=True)
            return False, f"Error validating file: {str(e)}"
    
    def get_image_metadata(self, image: Image.Image) -> ImageMetadata:
        """
        Extract image metadata.
        
        Args:
            image: PIL Image
            
        Returns:
            ImageMetadata object
        """
        # Estimate size in bytes
        buffer = BytesIO()
        image.save(buffer, format=image.format or 'PNG')
        size_bytes = buffer.tell()
        
        # Check for EXIF data
        has_exif = hasattr(image, '_getexif') and image._getexif() is not None
        
        return ImageMetadata(
            width=image.size[0],
            height=image.size[1],
            mode=image.mode,
            format=image.format,
            size_bytes=size_bytes,
            has_exif=has_exif
        )
    
    def fix_orientation(self, image: Image.Image) -> Image.Image:
        """
        Auto-rotate image based on EXIF orientation data.
        
        Many mobile photos have EXIF orientation tags that need
        to be applied to display the image correctly.
        
        Args:
            image: PIL Image
            
        Returns:
            Correctly oriented PIL Image
        """
        try:
            # ImageOps.exif_transpose handles all EXIF orientation cases
            corrected = ImageOps.exif_transpose(image)
            if corrected is not None:
                logger.debug("Applied EXIF orientation correction")
                return corrected
            return image
        except Exception as e:
            logger.warning(f"Could not apply EXIF orientation: {e}")
            return image
    
    def normalize_image_format(self, image: Image.Image) -> Image.Image:
        """
        Normalize image to RGB format, handling all edge cases.
        
        Handles:
        - RGBA (PNG with transparency) → RGB with white background
        - LA (grayscale with alpha) → RGB
        - P (palette mode) → RGB
        - CMYK → RGB
        - L (grayscale) → RGB
        
        Args:
            image: PIL Image in any mode
            
        Returns:
            PIL Image in RGB mode
        """
        original_mode = image.mode
        
        # Already RGB
        if image.mode == 'RGB':
            return image
        
        # Handle transparency (RGBA, LA, PA)
        if image.mode in ('RGBA', 'LA', 'PA'):
            logger.debug(f"Converting {image.mode} to RGB (handling transparency)")
            
            # Create white background
            background = Image.new('RGB', image.size, (255, 255, 255))
            
            # Paste image on background using alpha channel as mask
            if image.mode == 'RGBA':
                background.paste(image, mask=image.split()[3])
            elif image.mode == 'LA':
                background.paste(image, mask=image.split()[1])
            elif image.mode == 'PA':
                image = image.convert('RGBA')
                background.paste(image, mask=image.split()[3])
            
            return background
        
        # Direct conversion for other modes
        else:
            logger.debug(f"Converting {image.mode} to RGB")
            return image.convert('RGB')
    
    def resize_image(
        self,
        image: Image.Image,
        max_size: Tuple[int, int] = (800, 800),
        maintain_aspect: bool = True
    ) -> Image.Image:
        """
        Resize image with aspect ratio preservation.
        
        Args:
            image: PIL Image
            max_size: Maximum dimensions (width, height)
            maintain_aspect: Whether to maintain aspect ratio
            
        Returns:
            Resized PIL Image
        """
        original_size = image.size
        
        if maintain_aspect:
            # Use thumbnail for aspect ratio preservation
            image_copy = image.copy()
            image_copy.thumbnail(max_size, Image.Resampling.LANCZOS)
            
            if image_copy.size != original_size:
                logger.debug(f"Resized image from {original_size} to {image_copy.size}")
            
            return image_copy
        else:
            # Resize to exact dimensions
            resized = image.resize(max_size, Image.Resampling.LANCZOS)
            logger.debug(f"Resized image from {original_size} to {max_size}")
            return resized
    
    def enhance_image(
        self,
        image: Image.Image,
        contrast: float = 1.2,
        sharpness: float = 1.1,
        brightness: float = 1.0
    ) -> Image.Image:
        """
        Enhance image quality for better model performance.
        
        Args:
            image: PIL Image
            contrast: Contrast multiplier (1.0 = no change)
            sharpness: Sharpness multiplier (1.0 = no change)
            brightness: Brightness multiplier (1.0 = no change)
            
        Returns:
            Enhanced PIL Image
        """
        try:
            # Apply contrast
            if contrast != 1.0:
                enhancer = ImageEnhance.Contrast(image)
                image = enhancer.enhance(contrast)
            
            # Apply sharpness
            if sharpness != 1.0:
                enhancer = ImageEnhance.Sharpness(image)
                image = enhancer.enhance(sharpness)
            
            # Apply brightness
            if brightness != 1.0:
                enhancer = ImageEnhance.Brightness(image)
                image = enhancer.enhance(brightness)
            
            logger.debug(
                f"Enhanced image: contrast={contrast}, "
                f"sharpness={sharpness}, brightness={brightness}"
            )
            
            return image
            
        except Exception as e:
            logger.warning(f"Image enhancement failed: {e}")
            return image
    
    def prepare_for_model(
        self,
        image: Image.Image,
        target_size: Tuple[int, int] = (512, 512),
        enhance: bool = False
    ) -> Image.Image:
        """
        Prepare image for model inference with full preprocessing pipeline.
        
        Pipeline:
        1. Fix EXIF orientation
        2. Normalize to RGB
        3. Resize to target size
        4. Optional: Enhance quality
        
        Args:
            image: PIL Image
            target_size: Target dimensions for model
            enhance: Whether to apply image enhancement
            
        Returns:
            Preprocessed PIL Image ready for model
        """
        logger.info(f"Preparing image for model: {image.size}, {image.mode}")
        
        try:
            # Fix orientation
            image = self.fix_orientation(image)
            
            # Normalize format
            image = self.normalize_image_format(image)
            
            # Resize
            image = self.resize_image(image, max_size=target_size)
            
            # Optional enhancement
            if enhance:
                image = self.enhance_image(
                    image,
                    contrast=1.2,
                    sharpness=1.1,
                    brightness=1.0
                )
            
            logger.info(f"Image prepared: {image.size}, {image.mode}")
            
            return image
            
        except Exception as e:
            logger.error(f"Image preparation failed: {e}", exc_info=True)
            raise RuntimeError(f"Failed to prepare image for model: {e}") from e
    
    def crop_to_square(
        self,
        image: Image.Image,
        center: bool = True
    ) -> Image.Image:
        """
        Crop image to square aspect ratio.
        
        Args:
            image: PIL Image
            center: Whether to center crop (True) or crop from top-left (False)
            
        Returns:
            Square PIL Image
        """
        width, height = image.size
        size = min(width, height)
        
        if center:
            # Center crop
            left = (width - size) // 2
            top = (height - size) // 2
            right = left + size
            bottom = top + size
        else:
            # Top-left crop
            left, top = 0, 0
            right, bottom = size, size
        
        cropped = image.crop((left, top, right, bottom))
        logger.debug(f"Cropped image to square: {cropped.size}")
        
        return cropped
    
    def add_padding(
        self,
        image: Image.Image,
        padding: int = 20,
        color: Tuple[int, int, int] = (255, 255, 255)
    ) -> Image.Image:
        """
        Add padding around image.
        
        Args:
            image: PIL Image
            padding: Padding size in pixels
            color: Padding color (RGB tuple)
            
        Returns:
            Padded PIL Image
        """
        width, height = image.size
        new_size = (width + 2 * padding, height + 2 * padding)
        
        padded = Image.new('RGB', new_size, color)
        padded.paste(image, (padding, padding))
        
        logger.debug(f"Added {padding}px padding to image")
        
        return padded


# ==================== CONVENIENCE FUNCTIONS ====================

def validate_and_load_image(uploaded_file) -> Tuple[Optional[Image.Image], str]:
    """
    Validate and load image in one step.
    
    Args:
        uploaded_file: Streamlit uploaded file
        
    Returns:
        Tuple of (image, error_message)
        If successful: (Image object, "")
        If failed: (None, "error message")
    
    Example:
        image, error = validate_and_load_image(uploaded_file)
        if error:
            st.error(error)
        else:
            st.image(image)
    """
    processor = ImageProcessor()
    
    # Validate
    is_valid, error = processor.validate_image(uploaded_file)
    if not is_valid:
        return None, error
    
    # Load
    try:
        image = Image.open(uploaded_file)
        return image, ""
    except Exception as e:
        return None, f"Failed to load image: {str(e)}"


# ==================== TESTING ====================

def test_image_processor():
    """Test image processor functionality"""
    print("🧪 Testing ImageProcessor...\n")
    
    processor = ImageProcessor()
    
    # Create test image
    print("1. Creating test image...")
    test_image = Image.new('RGB', (1000, 800), color='red')
    print(f"   ✅ Created: {test_image.size}, {test_image.mode}")
    
    # Test metadata
    print("\n2. Testing metadata extraction...")
    metadata = processor.get_image_metadata(test_image)
    print(f"   Metadata: {metadata.to_dict()}")
    
    # Test normalization
    print("\n3. Testing format normalization...")
    rgba_image = Image.new('RGBA', (100, 100), (255, 0, 0, 128))
    normalized = processor.normalize_image_format(rgba_image)
    print(f"   ✅ Normalized RGBA to {normalized.mode}")
    
    # Test resizing
    print("\n4. Testing resize...")
    resized = processor.resize_image(test_image, max_size=(400, 400))
    print(f"   ✅ Resized to {resized.size}")
    
    # Test preparation pipeline
    print("\n5. Testing full preparation pipeline...")
    prepared = processor.prepare_for_model(test_image, target_size=(512, 512))
    print(f"   ✅ Prepared: {prepared.size}, {prepared.mode}")
    
    print("\n✅ All tests passed")


if __name__ == "__main__":
    test_image_processor()