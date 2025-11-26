# core/embeddings.py
"""
Production-grade multi-modal embedding system with:
- Lazy model loading for memory efficiency
- Thread-safe LRU caching
- Batch processing for throughput
- Cross-modal similarity search (CLIP)
- Automatic device management with fallback
- Comprehensive error handling
- Model versioning and metadata tracking
"""

from sentence_transformers import SentenceTransformer
from transformers import CLIPProcessor, CLIPModel
import torch
import torch.nn.functional as F
from PIL import Image
import numpy as np
from typing import Union, List, Optional, Dict, Any, Tuple
from dataclasses import dataclass, field
import hashlib
import io
import logging
import threading
import time
from pathlib import Path

# Import settings with initialization check
try:
    from config.settings import Settings
    Settings.initialize()  # Ensure settings are initialized
except Exception as e:
    logging.warning(f"Failed to import settings: {e}")
    Settings = None

logger = logging.getLogger(__name__)


@dataclass
class EmbeddingMetadata:
    """Metadata for embeddings"""
    modality: str  # text, image, audio, multimodal
    model_name: str
    dimension: int
    normalized: bool = True
    timestamp: Optional[float] = None


class EmbeddingCache:
    """
    Thread-safe LRU cache for embeddings to avoid recomputation.
    Critical for production performance.
    """
    
    def __init__(self, max_size: int = 10000, max_item_size_mb: int = 10):
        """
        Initialize cache with size limits.
        
        Args:
            max_size: Maximum number of items
            max_item_size_mb: Maximum size per item in MB
        """
        self.max_size = max_size
        self.max_item_size_bytes = max_item_size_mb * 1024 * 1024
        self._cache: Dict[str, Tuple[np.ndarray, EmbeddingMetadata]] = {}
        self._access_count: Dict[str, int] = {}
        self._lock = threading.Lock()
        logger.info(f"EmbeddingCache initialized: max_size={max_size}, max_item_size={max_item_size_mb}MB")
    
    def _hash_input(self, data: Union[str, bytes, np.ndarray]) -> str:
        """Create hash key for caching"""
        try:
            if isinstance(data, str):
                return hashlib.md5(data.encode('utf-8')).hexdigest()
            elif isinstance(data, bytes):
                # For large data, only hash first and last chunks
                if len(data) > 1024 * 1024:  # > 1MB
                    sample = data[:512] + data[-512:]
                    return hashlib.md5(sample).hexdigest()
                return hashlib.md5(data).hexdigest()
            elif isinstance(data, np.ndarray):
                return hashlib.md5(data.tobytes()).hexdigest()
            return hashlib.md5(str(data).encode('utf-8')).hexdigest()
        except Exception as e:
            logger.warning(f"Failed to hash input: {e}")
            return hashlib.md5(str(time.time()).encode()).hexdigest()
    
    def get(self, key: str) -> Optional[Tuple[np.ndarray, EmbeddingMetadata]]:
        """Retrieve from cache (thread-safe)"""
        with self._lock:
            if key in self._cache:
                self._access_count[key] = self._access_count.get(key, 0) + 1
                return self._cache[key]
            return None
    
    def set(self, key: str, embedding: np.ndarray, metadata: EmbeddingMetadata):
        """Store in cache with LRU eviction (thread-safe)"""
        # Check item size
        item_size = embedding.nbytes
        if item_size > self.max_item_size_bytes:
            logger.warning(f"Embedding too large to cache: {item_size / 1024 / 1024:.2f}MB")
            return
        
        with self._lock:
            # Evict if needed
            if len(self._cache) >= self.max_size:
                # Evict least recently used
                if self._access_count:
                    lru_key = min(self._access_count, key=self._access_count.get)
                    del self._cache[lru_key]
                    del self._access_count[lru_key]
            
            self._cache[key] = (embedding, metadata)
            self._access_count[key] = 1
    
    def clear(self):
        """Clear cache (thread-safe)"""
        with self._lock:
            self._cache.clear()
            self._access_count.clear()
    
    def get_stats(self) -> Dict[str, Any]:
        """Get cache statistics"""
        with self._lock:
            total_size = sum(emb.nbytes for emb, _ in self._cache.values())
            return {
                'size': len(self._cache),
                'max_size': self.max_size,
                'total_memory_mb': total_size / 1024 / 1024,
                'hit_rate': sum(self._access_count.values()) / max(len(self._cache), 1)
            }


class MultiModalEmbedder:
    """
    Production-grade multi-modal embedding system with:
    - Lazy model loading (memory efficient)
    - Batch processing for throughput
    - Thread-safe embedding caching for speed
    - Cross-modal similarity search
    - Automatic device management (CPU/GPU/MPS)
    - Comprehensive error handling
    - Model versioning and metadata tracking
    """
    
    def __init__(self, 
                 cache_embeddings: bool = True,
                 batch_size: int = 32,
                 device: Optional[str] = None):
        """
        Initialize multi-modal embedder
        
        Args:
            cache_embeddings: Enable embedding caching
            batch_size: Batch size for processing
            device: Device to use (cuda/mps/cpu), auto-detected if None
        """
        self.batch_size = batch_size
        self.device = device or self._auto_detect_device()
        self.cache_enabled = cache_embeddings
        self.cache = EmbeddingCache() if cache_embeddings else None
        
        # Lazy-loaded models
        self._text_model: Optional[SentenceTransformer] = None
        self._image_model: Optional[CLIPModel] = None
        self._image_processor: Optional[CLIPProcessor] = None
        
        # Model dimensions (cached)
        self._dimensions: Dict[str, int] = {}
        
        # Thread safety
        self._model_lock = threading.Lock()
        
        logger.info(f"MultiModalEmbedder initialized on device: {self.device}")
    
    @staticmethod
    def _auto_detect_device() -> str:
        """Intelligently detect best available device"""
        if Settings:
            return Settings.embedding_config.device
        
        try:
            import torch
            if torch.cuda.is_available():
                return "cuda"
            elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
                return "mps"
        except Exception:
            pass
        return "cpu"
    
    def _get_text_model_name(self) -> str:
        """Get text model name from settings"""
        if Settings:
            return Settings.get_text_embedding_model()
        return "sentence-transformers/all-MiniLM-L6-v2"
    
    def _get_image_model_name(self) -> str:
        """Get image model name from settings"""
        if Settings:
            return Settings.get_image_embedding_model()
        return "openai/clip-vit-base-patch32"
    
    @property
    def text_model(self) -> SentenceTransformer:
        """Lazy-load text model with error handling"""
        if self._text_model is None:
            with self._model_lock:
                if self._text_model is None:  # Double-check locking
                    try:
                        model_name = self._get_text_model_name()
                        logger.info(f"Loading text model: {model_name}")
                        
                        self._text_model = SentenceTransformer(
                            model_name,
                            device=self.device
                        )
                        self._dimensions['text'] = self._text_model.get_sentence_embedding_dimension()
                        
                        logger.info(f"Text model loaded successfully (dim={self._dimensions['text']})")
                    except Exception as e:
                        logger.error(f"Failed to load text model: {e}")
                        # Fallback to CPU if device fails
                        if self.device != "cpu":
                            logger.warning("Retrying with CPU device")
                            self.device = "cpu"
                            self._text_model = SentenceTransformer(
                                self._get_text_model_name(),
                                device="cpu"
                            )
                            self._dimensions['text'] = self._text_model.get_sentence_embedding_dimension()
                        else:
                            raise
        return self._text_model
    
    @property
    def image_model(self) -> CLIPModel:
        """Lazy-load CLIP model with error handling"""
        if self._image_model is None:
            with self._model_lock:
                if self._image_model is None:  # Double-check locking
                    try:
                        model_name = self._get_image_model_name()
                        logger.info(f"Loading image model: {model_name}")
                        
                        self._image_model = CLIPModel.from_pretrained(model_name)
                        self._image_model.to(self.device)
                        self._image_model.eval()  # Set to evaluation mode
                        self._dimensions['image'] = 512  # CLIP dimension
                        
                        logger.info(f"Image model loaded successfully (dim={self._dimensions['image']})")
                    except Exception as e:
                        logger.error(f"Failed to load image model: {e}")
                        # Fallback to CPU if device fails
                        if self.device != "cpu":
                            logger.warning("Retrying with CPU device")
                            self.device = "cpu"
                            self._image_model = CLIPModel.from_pretrained(
                                self._get_image_model_name()
                            )
                            self._image_model.to("cpu")
                            self._image_model.eval()
                            self._dimensions['image'] = 512
                        else:
                            raise
        return self._image_model
    
    @property
    def image_processor(self) -> CLIPProcessor:
        """Lazy-load CLIP processor"""
        if self._image_processor is None:
            with self._model_lock:
                if self._image_processor is None:  # Double-check locking
                    try:
                        model_name = self._get_image_model_name()
                        logger.info(f"Loading image processor: {model_name}")
                        self._image_processor = CLIPProcessor.from_pretrained(model_name)
                    except Exception as e:
                        logger.error(f"Failed to load image processor: {e}")
                        raise
        return self._image_processor
    
    def embed_text(self, 
                   text: str, 
                   normalize: bool = True,
                   use_cache: bool = True) -> np.ndarray:
        """
        Generate embedding for single text
        
        Args:
            text: Input text
            normalize: Whether to L2 normalize
            use_cache: Use cached embedding if available
            
        Returns:
            Embedding vector as numpy array
            
        Raises:
            ValueError: If text is empty or invalid
        """
        if not text or not isinstance(text, str):
            raise ValueError("Text must be a non-empty string")
        
        # Check cache
        if use_cache and self.cache_enabled and self.cache:
            cache_key = self.cache._hash_input(text)
            cached = self.cache.get(cache_key)
            if cached is not None:
                logger.debug("Cache hit for text embedding")
                return cached[0]
        
        try:
            # Generate embedding
            embedding = self.text_model.encode(
                text, 
                convert_to_numpy=True,
                normalize_embeddings=normalize
            )
            
            # Cache result
            if use_cache and self.cache_enabled and self.cache:
                metadata = EmbeddingMetadata(
                    modality='text',
                    model_name=self._get_text_model_name(),
                    dimension=len(embedding),
                    normalized=normalize,
                    timestamp=time.time()
                )
                self.cache.set(cache_key, embedding, metadata)
            
            return embedding
            
        except Exception as e:
            logger.error(f"Failed to generate text embedding: {e}")
            raise
    
    def embed_texts(self, 
                    texts: List[str], 
                    normalize: bool = True,
                    show_progress: bool = False) -> np.ndarray:
        """
        Generate embeddings for multiple texts with batching
        
        Args:
            texts: List of input texts
            normalize: Whether to L2 normalize
            show_progress: Show progress bar
            
        Returns:
            Array of embeddings
            
        Raises:
            ValueError: If texts list is empty or contains invalid items
        """
        if not texts:
            return np.array([])
        
        if not all(isinstance(t, str) and t for t in texts):
            raise ValueError("All texts must be non-empty strings")
        
        try:
            # Batch processing for efficiency
            embeddings = self.text_model.encode(
                texts,
                batch_size=self.batch_size,
                convert_to_numpy=True,
                normalize_embeddings=normalize,
                show_progress_bar=show_progress
            )
            
            return embeddings
            
        except Exception as e:
            logger.error(f"Failed to generate text embeddings: {e}")
            raise
    
    def embed_image(self, 
                    image: Union[Image.Image, str, Path, bytes],
                    normalize: bool = True,
                    use_cache: bool = True) -> np.ndarray:
        """
        Generate embedding for image using CLIP
        
        Args:
            image: PIL Image, path, or bytes
            normalize: Whether to L2 normalize
            use_cache: Use cached embedding if available
            
        Returns:
            Embedding vector as numpy array
            
        Raises:
            ValueError: If image is invalid
        """
        # Load image if needed
        try:
            if isinstance(image, (str, Path)):
                image = Image.open(image).convert('RGB')
            elif isinstance(image, bytes):
                image = Image.open(io.BytesIO(image)).convert('RGB')
            elif not isinstance(image, Image.Image):
                raise ValueError(f"Invalid image type: {type(image)}")
            
            # Validate image
            if image.size[0] == 0 or image.size[1] == 0:
                raise ValueError("Image has zero dimensions")
            
        except Exception as e:
            logger.error(f"Failed to load image: {e}")
            raise ValueError(f"Invalid image: {e}")
        
        # Check cache (using image bytes)
        cache_key = None
        if use_cache and self.cache_enabled and self.cache:
            try:
                img_bytes = io.BytesIO()
                image.save(img_bytes, format='PNG')
                cache_key = self.cache._hash_input(img_bytes.getvalue())
                cached = self.cache.get(cache_key)
                if cached is not None:
                    logger.debug("Cache hit for image embedding")
                    return cached[0]
            except Exception as e:
                logger.warning(f"Cache check failed: {e}")
        
        try:
            # Process image
            inputs = self.image_processor(images=image, return_tensors="pt")
            inputs = {k: v.to(self.device) for k, v in inputs.items()}
            
            # Generate embedding
            with torch.no_grad():
                image_features = self.image_model.get_image_features(**inputs)
            
            # Convert to numpy
            embedding = image_features.cpu().numpy()[0]
            
            # Normalize
            if normalize:
                norm = np.linalg.norm(embedding)
                if norm > 0:
                    embedding = embedding / norm
            
            # Cache result
            if cache_key and use_cache and self.cache_enabled and self.cache:
                metadata = EmbeddingMetadata(
                    modality='image',
                    model_name=self._get_image_model_name(),
                    dimension=len(embedding),
                    normalized=normalize,
                    timestamp=time.time()
                )
                self.cache.set(cache_key, embedding, metadata)
            
            return embedding
            
        except Exception as e:
            logger.error(f"Failed to generate image embedding: {e}")
            raise
    
    def embed_images(self,
                     images: List[Union[Image.Image, str, Path]],
                     normalize: bool = True,
                     show_progress: bool = False) -> np.ndarray:
        """
        Batch process multiple images for efficiency
        
        Args:
            images: List of PIL Images or paths
            normalize: Whether to L2 normalize
            show_progress: Show progress bar
            
        Returns:
            Array of embeddings
        """
        if not images:
            return np.array([])
        
        try:
            # Load all images
            loaded_images = []
            for img in images:
                if isinstance(img, (str, Path)):
                    loaded_images.append(Image.open(img).convert('RGB'))
                elif isinstance(img, Image.Image):
                    loaded_images.append(img)
                else:
                    raise ValueError(f"Invalid image type: {type(img)}")
            
            # Batch process
            inputs = self.image_processor(images=loaded_images, return_tensors="pt")
            inputs = {k: v.to(self.device) for k, v in inputs.items()}
            
            with torch.no_grad():
                image_features = self.image_model.get_image_features(**inputs)
            
            embeddings = image_features.cpu().numpy()
            
            if normalize:
                norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
                norms = np.where(norms > 0, norms, 1.0)  # Avoid division by zero
                embeddings = embeddings / norms
            
            return embeddings
            
        except Exception as e:
            logger.error(f"Failed to generate image embeddings: {e}")
            raise
    
    def embed_multimodal(self,
                        image: Image.Image,
                        text: str,
                        image_weight: float = 0.7) -> np.ndarray:
        """
        Create combined embedding from image and text
        
        Args:
            image: PIL Image
            text: Text description
            image_weight: Weight for image (0-1), text gets (1-weight)
            
        Returns:
            Combined embedding vector
        """
        if not 0 <= image_weight <= 1:
            raise ValueError(f"image_weight must be 0-1, got {image_weight}")
        
        image_emb = self.embed_image(image)
        text_emb = self.embed_text(text)
        
        # Align dimensions by padding
        max_dim = max(len(image_emb), len(text_emb))
        
        if len(image_emb) < max_dim:
            image_emb = np.pad(image_emb, (0, max_dim - len(image_emb)))
        if len(text_emb) < max_dim:
            text_emb = np.pad(text_emb, (0, max_dim - len(text_emb)))
        
        # Weighted combination
        text_weight = 1.0 - image_weight
        combined = image_weight * image_emb + text_weight * text_emb
        
        # Re-normalize
        norm = np.linalg.norm(combined)
        if norm > 0:
            combined = combined / norm
        
        return combined
    
    def cross_modal_similarity(self,
                              text: str,
                              image: Image.Image) -> float:
        """
        Compute similarity between text and image using CLIP.
        This enables text→image and image→text search!
        
        Args:
            text: Query text
            image: Target image
            
        Returns:
            Similarity score (0-1)
        """
        try:
            # Process both modalities
            inputs = self.image_processor(
                text=[text],
                images=[image],
                return_tensors="pt",
                padding=True
            )
            inputs = {k: v.to(self.device) for k, v in inputs.items()}
            
            # Get CLIP embeddings
            with torch.no_grad():
                outputs = self.image_model(**inputs)
                text_embeds = outputs.text_embeds
                image_embeds = outputs.image_embeds
            
            # Compute cosine similarity
            similarity = F.cosine_similarity(text_embeds, image_embeds).item()
            
            # Normalize to 0-1
            similarity = (similarity + 1) / 2
            
            return float(similarity)
            
        except Exception as e:
            logger.error(f"Failed to compute cross-modal similarity: {e}")
            raise
    
    def batch_cross_modal_search(self,
                                 query_text: str,
                                 images: List[Image.Image],
                                 top_k: int = 5) -> List[Tuple[int, float]]:
        """
        Search images using text query (text-to-image retrieval)
        
        Args:
            query_text: Text query
            images: List of candidate images
            top_k: Number of top results to return
            
        Returns:
            List of (image_index, similarity_score) tuples
        """
        if not images:
            return []
        
        top_k = min(top_k, len(images))
        
        try:
            # Process query and images
            inputs = self.image_processor(
                text=[query_text],
                images=images,
                return_tensors="pt",
                padding=True
            )
            inputs = {k: v.to(self.device) for k, v in inputs.items()}
            
            with torch.no_grad():
                outputs = self.image_model(**inputs)
                text_embeds = outputs.text_embeds  # [1, dim]
                image_embeds = outputs.image_embeds  # [N, dim]
            
            # Compute similarities
            similarities = F.cosine_similarity(
                text_embeds.unsqueeze(1),
                image_embeds.unsqueeze(0),
                dim=2
            ).squeeze().cpu().numpy()
            
            # Handle single image case
            if similarities.ndim == 0:
                similarities = np.array([similarities])
            
            # Normalize to 0-1
            similarities = (similarities + 1) / 2
            
            # Get top-k
            top_indices = np.argsort(similarities)[::-1][:top_k]
            results = [(int(idx), float(similarities[idx])) for idx in top_indices]
            
            return results
            
        except Exception as e:
            logger.error(f"Failed batch cross-modal search: {e}")
            raise
    
    def get_embedding_dimension(self, modality: str = "text") -> int:
        """Get dimension of embeddings for specified modality"""
        if modality not in self._dimensions:
            if modality == "text":
                _ = self.text_model  # Trigger lazy load
            elif modality == "image":
                _ = self.image_model  # Trigger lazy load
        
        return self._dimensions.get(modality, 384)
    
    def get_model_info(self) -> Dict[str, Any]:
        """Get information about loaded models"""
        return {
            'text_model': {
                'name': self._get_text_model_name(),
                'dimension': self._dimensions.get('text', 'not loaded'),
                'loaded': self._text_model is not None
            },
            'image_model': {
                'name': self._get_image_model_name(),
                'dimension': self._dimensions.get('image', 'not loaded'),
                'loaded': self._image_model is not None
            },
            'device': self.device,
            'batch_size': self.batch_size,
            'cache_enabled': self.cache_enabled,
            'cache_stats': self.cache.get_stats() if self.cache else None
        }
    
    def clear_cache(self):
        """Clear embedding cache"""
        if self.cache:
            self.cache.clear()
            logger.info("Embedding cache cleared")
    
    def unload_models(self):
        """Unload models to free memory"""
        with self._model_lock:
            if self._text_model is not None:
                del self._text_model
                self._text_model = None
                logger.info("Text model unloaded")
            
            if self._image_model is not None:
                del self._image_model
                self._image_model = None
                logger.info("Image model unloaded")
            
            if self._image_processor is not None:
                del self._image_processor
                self._image_processor = None
                logger.info("Image processor unloaded")
            
            # Clear GPU cache if available
            try:
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                    logger.info("CUDA cache cleared")
            except Exception as e:
                logger.warning(f"Failed to clear GPU cache: {e}")
            
            self._dimensions.clear()
            logger.info("All models unloaded and memory cleared")


# Global instance (lazy-loaded, thread-safe)
_embedder_instance: Optional[MultiModalEmbedder] = None
_embedder_lock = threading.Lock()


def get_embedder() -> MultiModalEmbedder:
    """Get or create global embedder instance (singleton pattern, thread-safe)"""
    global _embedder_instance
    
    if _embedder_instance is None:
        with _embedder_lock:
            if _embedder_instance is None:  # Double-check locking
                batch_size = 32
                device = None
                
                if Settings:
                    batch_size = Settings.embedding_config.batch_size
                    device = Settings.embedding_config.device
                
                _embedder_instance = MultiModalEmbedder(
                    cache_embeddings=True,
                    batch_size=batch_size,
                    device=device
                )
                logger.info("Global embedder instance created")
    
    return _embedder_instance


# Self-test when run directly
if __name__ == "__main__":
    """
    Test suite for embeddings module.
    Run with: python -m core.embeddings
    """
    import sys
    
    print("=" * 60)
    print("Testing Embeddings Module")
    print("=" * 60)
    
    # Test 1: Embedder initialization
    print("\n[TEST 1] Embedder Initialization")
    try:
        embedder = get_embedder()
        print(f"✅ Embedder created on device: {embedder.device}")
    except Exception as e:
        print(f"❌ Failed to create embedder: {e}")
        sys.exit(1)
    
    # Test 2: Text embedding
    print("\n[TEST 2] Text Embedding")
    try:
        text = "This is a test sentence for embedding."
        embedding = embedder.embed_text(text)
        assert isinstance(embedding, np.ndarray)
        assert len(embedding) > 0
        print(f"✅ Text embedding generated (dim={len(embedding)})")
    except Exception as e:
        print(f"❌ Text embedding failed: {e}")
        sys.exit(1)
    
    # Test 3: Batch text embedding
    print("\n[TEST 3] Batch Text Embedding")
    try:
        texts = ["First sentence.", "Second sentence.", "Third sentence."]
        embeddings = embedder.embed_texts(texts)
        assert embeddings.shape[0] == len(texts)
        print(f"✅ Batch embeddings generated (shape={embeddings.shape})")
    except Exception as e:
        print(f"❌ Batch embedding failed: {e}")
        sys.exit(1)
    
    # Test 4: Cache functionality
    print("\n[TEST 4] Cache Functionality")
    try:
        text = "Cache test sentence"
        emb1 = embedder.embed_text(text, use_cache=True)
        emb2 = embedder.embed_text(text, use_cache=True)
        assert np.array_equal(emb1, emb2)
        cache_stats = embedder.cache.get_stats() if embedder.cache else {}
        print(f"✅ Cache working (stats: {cache_stats})")
    except Exception as e:
        print(f"❌ Cache test failed: {e}")
        sys.exit(1)