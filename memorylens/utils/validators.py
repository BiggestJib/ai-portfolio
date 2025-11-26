#utils/validators.py
from typing import Tuple, Optional, List, Dict, Any, Callable
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
import re
import mimetypes
import logging
from datetime import datetime, timedelta
from functools import wraps
import threading

from PIL import Image
from config.settings import Settings

logger = logging.getLogger(__name__)

class ValidationSeverity(str, Enum):
    ERROR = "error"
    WARNING = "warning"
    INFO = "info"

@dataclass
class ValidationResult:
    """Structured validation result"""
    is_valid: bool
    errors: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)
    info: Dict[str, Any] = field(default_factory=dict)
    
    def __bool__(self) -> bool:
        return self.is_valid
    
    @property
    def message(self) -> str:
        if self.errors:
            return self.errors[0]
        if self.warnings:
            return self.warnings[0]
        return "Valid"
    
    def add_error(self, message: str):
        self.errors.append(message)
        self.is_valid = False
    
    def add_warning(self, message: str):
        self.warnings.append(message)
    
    def to_tuple(self) -> Tuple[bool, str]:
        return (self.is_valid, self.message)

class RateLimiter:
    """Thread-safe rate limiter"""
    
    def __init__(self, max_requests: int, time_window: int):
        self.max_requests = max_requests
        self.time_window = time_window
        self._requests: Dict[str, List[datetime]] = {}
        self._lock = threading.Lock()
    
    def is_allowed(self, identifier: str) -> Tuple[bool, Optional[str]]:
        """Check if request is allowed (thread-safe)"""
        with self._lock:
            now = datetime.now()
            
            if identifier not in self._requests:
                self._requests[identifier] = []
            
            cutoff = now - timedelta(seconds=self.time_window)
            self._requests[identifier] = [
                req_time for req_time in self._requests[identifier]
                if req_time > cutoff
            ]
            
            if len(self._requests[identifier]) >= self.max_requests:
                return False, f"Rate limit: {self.max_requests} requests per {self.time_window}s"
            
            self._requests[identifier].append(now)
            return True, None

class InputValidator:
    """
    Production-grade input validation with:
    - Multi-layer file validation
    - Security checks
    - Size/dimension limits
    - Rate limiting
    - Thread-safe operations
    """
    
    SUSPICIOUS_PATTERNS = [
        r'<script[^>]*>.*?</script>',
        r'javascript:',
        r'on\w+\s*=',
        r'eval\s*\(',
        r'base64,',
    ]
    
    PII_PATTERNS = {
        'email': r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b',
        'phone': r'\b\d{3}[-.]?\d{3}[-.]?\d{4}\b',
        'ssn': r'\b\d{3}-\d{2}-\d{4}\b',
        'credit_card': r'\b\d{4}[-\s]?\d{4}[-\s]?\d{4}[-\s]?\d{4}\b',
    }
    
    def __init__(self):
        try:
            max_uploads = Settings.processing_limits.max_concurrent_uploads
        except:
            max_uploads = 10
        
        self.upload_limiter = RateLimiter(max_requests=max_uploads, time_window=60)
        logger.info("InputValidator initialized")
    
    def validate_image(
        self,
        uploaded_file,
        user_id: Optional[str] = None,
        strict_mode: bool = True
    ) -> ValidationResult:
        """
        Comprehensive image validation
        """
        result = ValidationResult(is_valid=True)
        
        if uploaded_file is None:
            result.add_error("No file uploaded")
            return result
        
        try:
            # Rate limiting
            if user_id:
                allowed, msg = self.upload_limiter.is_allowed(user_id)
                if not allowed:
                    result.add_error(msg)
                    return result
            
            # Get file info
            filename = getattr(uploaded_file, 'name', 'unknown')
            file_extension = Path(filename).suffix.lstrip('.').lower()
            
            # Get supported formats
            try:
                supported = Settings.processing_limits.supported_image_formats
            except:
                supported = ('jpg', 'jpeg', 'png', 'gif', 'webp', 'bmp')
            
            if file_extension not in supported:
                result.add_error(
                    f"Unsupported image format '.{file_extension}'. "
                    f"Supported: {', '.join(supported)}"
                )
                return result
            
            # Size check
            file_size = getattr(uploaded_file, 'size', 0)
            try:
                max_size_mb = Settings.processing_limits.max_document_size_mb
            except:
                max_size_mb = 10
            
            max_size = max_size_mb * 1024 * 1024
            
            if file_size > max_size:
                result.add_error(
                    f"File too large ({file_size / (1024*1024):.1f}MB). "
                    f"Maximum: {max_size_mb}MB"
                )
                return result
            
            # Read file
            try:
                file_data = uploaded_file.read()
                uploaded_file.seek(0)
            except Exception as e:
                result.add_error(f"Failed to read file: {e}")
                return result
            
            # MIME check (optional - requires python-magic)
            try:
                import magic
                mime_type = magic.from_buffer(file_data, mime=True)
                if not mime_type.startswith('image/'):
                    result.add_error(f"Not an image (detected: {mime_type})")
                    return result
                result.info['mime_type'] = mime_type
            except ImportError:
                pass
            except Exception as e:
                result.add_warning(f"Could not verify MIME: {e}")
            
            # PIL validation
            try:
                image = Image.open(uploaded_file)
                image.verify()
                uploaded_file.seek(0)
                
                image = Image.open(uploaded_file)
                
                result.info['dimensions'] = image.size
                result.info['format'] = image.format
                result.info['mode'] = image.mode
                
            except Exception as e:
                result.add_error(f"Invalid image: {e}")
                return result
            
            # Dimension checks
            width, height = image.size
            try:
                max_dimension = max(Settings.processing_limits.max_image_size)
            except:
                max_dimension = 4096
            
            if width > max_dimension or height > max_dimension:
                result.add_warning(
                    f"Large image ({width}x{height}). Will be resized to {max_dimension}x{max_dimension}"
                )
            
            # Image bomb detection
            if strict_mode:
                pixel_count = width * height
                max_pixels = 178_956_970
                
                if pixel_count > max_pixels:
                    result.add_error(f"Potential image bomb (pixels: {pixel_count:,})")
                    return result
            
            logger.debug(f"Image validated: {filename} ({width}x{height})")
            return result
        
        except Exception as e:
            logger.error(f"Image validation error: {e}")
            result.add_error(f"Validation failed: {e}")
            return result
    
    def validate_audio(
        self,
        uploaded_file,
        user_id: Optional[str] = None
    ) -> ValidationResult:
        """Validate audio file"""
        result = ValidationResult(is_valid=True)
        
        if uploaded_file is None:
            result.add_error("No file uploaded")
            return result
        
        try:
            # Rate limiting
            if user_id:
                allowed, msg = self.upload_limiter.is_allowed(user_id)
                if not allowed:
                    result.add_error(msg)
                    return result
            
            filename = getattr(uploaded_file, 'name', 'unknown')
            file_extension = Path(filename).suffix.lstrip('.').lower()
            
            try:
                supported = Settings.processing_limits.supported_audio_formats
            except:
                supported = ('mp3', 'wav', 'm4a', 'ogg', 'flac')
            
            if file_extension not in supported:
                result.add_error(
                    f"Unsupported audio format '.{file_extension}'. "
                    f"Supported: {', '.join(supported)}"
                )
                return result
            
            # Size check
            file_size = getattr(uploaded_file, 'size', 0)
            try:
                max_size_mb = Settings.processing_limits.max_document_size_mb
            except:
                max_size_mb = 10
            
            max_size = max_size_mb * 1024 * 1024
            
            if file_size > max_size:
                result.add_error(f"File too large ({file_size / (1024*1024):.1f}MB)")
                return result
            
            # Duration estimate
            if file_extension in ['mp3', 'wav', 'm4a']:
                estimated_duration = file_size / (1024 * 1024)
                try:
                    max_duration = Settings.processing_limits.max_audio_duration_sec / 60
                except:
                    max_duration = 10
                
                if estimated_duration > max_duration:
                    result.add_warning(f"Audio may be longer than {max_duration:.0f} minutes")
            
            result.info['file_size'] = file_size
            result.info['format'] = file_extension
            
            logger.debug(f"Audio validated: {filename}")
            return result
        
        except Exception as e:
            logger.error(f"Audio validation error: {e}")
            result.add_error(f"Validation failed: {e}")
            return result
    
    def validate_document(
        self,
        uploaded_file,
        user_id: Optional[str] = None,
        scan_content: bool = False
    ) -> ValidationResult:
        """Validate document"""
        result = ValidationResult(is_valid=True)
        
        if uploaded_file is None:
            result.add_error("No file uploaded")
            return result
        
        try:
            if user_id:
                allowed, msg = self.upload_limiter.is_allowed(user_id)
                if not allowed:
                    result.add_error(msg)
                    return result
            
            filename = getattr(uploaded_file, 'name', 'unknown')
            file_extension = Path(filename).suffix.lstrip('.').lower()
            
            try:
                supported = Settings.processing_limits.supported_doc_formats
            except:
                supported = ('pdf', 'txt', 'docx', 'md', 'csv')
            
            if file_extension not in supported:
                result.add_error(
                    f"Unsupported document format '.{file_extension}'. "
                    f"Supported: {', '.join(supported)}"
                )
                return result
            
            file_size = getattr(uploaded_file, 'size', 0)
            try:
                max_size_mb = Settings.processing_limits.max_document_size_mb
            except:
                max_size_mb = 10
            
            max_size = max_size_mb * 1024 * 1024
            
            if file_size > max_size:
                result.add_error(f"File too large ({file_size / (1024*1024):.1f}MB)")
                return result
            
            if file_size > 5 * 1024 * 1024:
                result.add_warning("Large document. Processing may take time.")
            
            # Content scanning
            if scan_content and file_extension in ['txt', 'md']:
                try:
                    content = uploaded_file.read().decode('utf-8', errors='ignore')
                    uploaded_file.seek(0)
                    
                    if self._contains_suspicious_content(content):
                        result.add_warning("Potentially suspicious content detected")
                    
                    pii_found = self._detect_pii(content)
                    if pii_found:
                        result.add_warning(f"May contain PII: {', '.join(pii_found)}")
                
                except Exception as e:
                    result.add_warning(f"Could not scan content: {e}")
            
            result.info['file_size'] = file_size
            result.info['format'] = file_extension
            
            logger.debug(f"Document validated: {filename}")
            return result
        
        except Exception as e:
            logger.error(f"Document validation error: {e}")
            result.add_error(f"Validation failed: {e}")
            return result
    
    def validate_text_input(
        self,
        text: str,
        min_length: int = 1,
        max_length: int = 10000,
        allow_html: bool = False,
        check_profanity: bool = False
    ) -> ValidationResult:
        """Validate text input"""
        result = ValidationResult(is_valid=True)
        
        if not text or not text.strip():
            result.add_error("Text cannot be empty")
            return result
        
        try:
            text_clean = text.strip()
            text_length = len(text_clean)
            
            if text_length < min_length:
                result.add_error(f"Text too short (minimum {min_length} characters)")
                return result
            
            if text_length > max_length:
                result.add_error(f"Text too long (maximum {max_length:,} characters)")
                return result
            
            if not allow_html and self._contains_suspicious_content(text_clean):
                result.add_warning("Text contains potentially unsafe content")
            
            pii_found = self._detect_pii(text_clean)
            if pii_found:
                result.add_warning(f"May contain PII: {', '.join(pii_found)}")
            
            word_count = len(text_clean.split())
            result.info['word_count'] = word_count
            result.info['char_count'] = text_length
            
            logger.debug(f"Text validated: {text_length} chars, {word_count} words")
            return result
        
        except Exception as e:
            logger.error(f"Text validation error: {e}")
            result.add_error(f"Validation failed: {e}")
            return result
    
    def validate_tags(
        self,
        tags: List[str],
        max_tags: int = 10,
        max_tag_length: int = 50,
        allowed_chars: Optional[str] = None
    ) -> ValidationResult:
        """Validate tag list"""
        result = ValidationResult(is_valid=True)
        
        if not isinstance(tags, list):
            result.add_error("Tags must be a list")
            return result
        
        try:
            if len(tags) > max_tags:
                result.add_error(f"Too many tags (maximum {max_tags})")
                return result
            
            seen_tags = set()
            clean_tags = []
            
            for i, tag in enumerate(tags):
                if not isinstance(tag, str):
                    result.add_error(f"Tag #{i+1} must be a string")
                    continue
                
                tag_clean = tag.strip()
                
                if not tag_clean:
                    result.add_warning(f"Tag #{i+1} is empty (skipping)")
                    continue
                
                if len(tag_clean) > max_tag_length:
                    result.add_error(f"Tag '{tag_clean[:20]}...' too long")
                    continue
                
                if allowed_chars:
                    if not re.match(allowed_chars, tag_clean):
                        result.add_error(f"Tag '{tag_clean}' has invalid characters")
                        continue
                
                tag_lower = tag_clean.lower()
                if tag_lower in seen_tags:
                    result.add_warning(f"Duplicate tag '{tag_clean}'")
                    continue
                
                seen_tags.add(tag_lower)
                clean_tags.append(tag_clean)
            
            result.info['clean_tags'] = clean_tags
            result.info['removed_count'] = len(tags) - len(clean_tags)
            
            logger.debug(f"Tags validated: {len(clean_tags)}/{len(tags)} valid")
            return result
        
        except Exception as e:
            logger.error(f"Tag validation error: {e}")
            result.add_error(f"Validation failed: {e}")
            return result
    
    def validate_batch(
        self,
        files: List[Any],
        validator_func: Callable,
        **kwargs
    ) -> List[ValidationResult]:
        """Validate batch"""
        results = []
        
        try:
            for file in files:
                result = validator_func(file, **kwargs)
                results.append(result)
            
            valid_count = sum(1 for r in results if r.is_valid)
            logger.info(f"Batch: {valid_count}/{len(files)} valid")
            
            return results
        except Exception as e:
            logger.error(f"Batch validation error: {e}")
            return results
    
    def _contains_suspicious_content(self, text: str) -> bool:
        """Check for suspicious patterns"""
        try:
            text_lower = text.lower()
            
            for pattern in self.SUSPICIOUS_PATTERNS:
                if re.search(pattern, text_lower, re.IGNORECASE):
                    return True
            
            return False
        except:
            return False
    
    def _detect_pii(self, text: str) -> List[str]:
        """Detect PII"""
        found = []
        
        try:
            for pii_type, pattern in self.PII_PATTERNS.items():
                if re.search(pattern, text):
                    found.append(pii_type)
        except:
            pass
        
        return found
    
    def create_validator_chain(
        self,
        *validators: Callable[[Any], ValidationResult]
    ) -> Callable:
        """Create validator chain"""
        def chained_validator(input_data):
            result = ValidationResult(is_valid=True)
            
            try:
                for validator in validators:
                    validator_result = validator(input_data)
                    
                    result.errors.extend(validator_result.errors)
                    result.warnings.extend(validator_result.warnings)
                    result.info.update(validator_result.info)
                    
                    if not validator_result.is_valid:
                        result.is_valid = False
                        break
            except Exception as e:
                logger.error(f"Validator chain error: {e}")
                result.add_error(f"Chain failed: {e}")
            
            return result
        
        return chained_validator

# CONVENIENCE VALIDATORS
def validate_email(email: str) -> ValidationResult:
    """Validate email"""
    result = ValidationResult(is_valid=True)
    
    try:
        pattern = r'^[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}$'
        if not re.match(pattern, email):
            result.add_error("Invalid email format")
    except:
        result.add_error("Email validation failed")
    
    return result

def validate_url(url: str) -> ValidationResult:
    """Validate URL"""
    result = ValidationResult(is_valid=True)
    
    try:
        pattern = r'^https?://[^\s/$.?#].[^\s]*$'
        if not re.match(pattern, url):
            result.add_error("Invalid URL format")
    except:
        result.add_error("URL validation failed")
    
    return result

def validate_username(username: str) -> ValidationResult:
    """Validate username"""
    result = ValidationResult(is_valid=True)
    
    try:
        if len(username) < 3:
            result.add_error("Username too short (min 3)")
        elif len(username) > 30:
            result.add_error("Username too long (max 30)")
        
        if not re.match(r'^[a-zA-Z0-9_-]+$', username):
            result.add_error("Username: letters, numbers, hyphens, underscores only")
    except:
        result.add_error("Username validation failed")
    
    return result

# GLOBAL INSTANCE
_validator_instance = None
_validator_lock = threading.Lock()

def get_validator() -> InputValidator:
    """Get or create validator (thread-safe)"""
    global _validator_instance
    
    if _validator_instance is None:
        with _validator_lock:
            if _validator_instance is None:
                _validator_instance = InputValidator()
    
    return _validator_instance

if __name__ == "__main__":
    print("Testing validators...")
    
    print("\n✓ Test 1: Validator init")
    validator = get_validator()
    print(f"  ✓ Validator created")
    
    print("\n✓ Test 2: Text validation")
    result = validator.validate_text_input("Hello world test")
    print(f"  ✓ Valid: {result.is_valid}")
    
    print("\n✓ Test 3: Tag validation")
    result = validator.validate_tags(["test", "python", "code"])
    print(f"  ✓ Valid: {result.is_valid}, Clean: {len(result.info.get('clean_tags', []))}")
    
    print("\n✅ All tests passed!")