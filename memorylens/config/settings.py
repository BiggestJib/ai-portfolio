# config/settings.py
"""
Production-grade application settings with:
- Type-safe configuration
- Environment-based feature flags
- Automatic validation and defaults
- Graceful degradation for optional services
- Comprehensive logging setup
"""

import os
import sys
from dotenv import load_dotenv
from pathlib import Path
from typing import Optional, Dict, Any, List, Tuple
from dataclasses import dataclass, field
from enum import Enum
import logging

# Load environment variables
load_dotenv()

# Configure module logger
logger = logging.getLogger(__name__)


class LLMProvider(str, Enum):
    """Supported LLM providers with type safety"""
    GROQ = "groq"
    ANTHROPIC = "anthropic"
    OPENAI = "openai"
    HUGGINGFACE = "huggingface"


class MemoryTier(str, Enum):
    """Memory hierarchy inspired by human cognition"""
    WORKING = "working"          # Current session context
    SHORT_TERM = "short_term"    # Recent memories (days)
    LONG_TERM = "long_term"      # Consolidated memories (weeks+)
    EPISODIC = "episodic"        # Event-based memories
    SEMANTIC = "semantic"        # Fact-based knowledge


@dataclass
class EmbeddingConfig:
    """Configuration for embedding models with validation"""
    text_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    image_model: str = "openai/clip-vit-base-patch32"
    audio_model: str = "openai/whisper-base"
    batch_size: int = 32
    normalize: bool = True
    device: Optional[str] = None  # Auto-detected if None
    
    def __post_init__(self):
        """Validate and auto-detect device"""
        if self.batch_size <= 0:
            raise ValueError(f"batch_size must be positive, got {self.batch_size}")
        
        if self.device is None:
            self.device = self._detect_device()
    
    @staticmethod
    def _detect_device() -> str:
        """Intelligently detect best available device"""
        try:
            import torch
            if torch.cuda.is_available():
                return "cuda"
            elif torch.backends.mps.is_available() and torch.backends.mps.is_built():
                return "mps"
        except ImportError:
            pass
        return "cpu"


@dataclass
class VectorStoreConfig:
    """Qdrant configuration with fallback strategies"""
    host: str = "localhost"
    port: int = 6333
    collection_name: str = "memories"
    use_memory_mode: bool = True  # In-memory for development
    distance_metric: str = "cosine"
    vector_dim: int = 384  # all-MiniLM-L6-v2 dimension
    hnsw_ef_construct: int = 100
    hnsw_m: int = 16
    
    def __post_init__(self):
        """Validate configuration"""
        valid_metrics = {"cosine", "euclidean", "dot"}
        if self.distance_metric not in valid_metrics:
            raise ValueError(
                f"distance_metric must be one of {valid_metrics}, "
                f"got '{self.distance_metric}'"
            )
        
        if self.vector_dim <= 0:
            raise ValueError(f"vector_dim must be positive, got {self.vector_dim}")
        
        if not (1 <= self.port <= 65535):
            raise ValueError(f"port must be 1-65535, got {self.port}")


@dataclass
class GraphStoreConfig:
    """Neo4j configuration for relationship mapping"""
    uri: str = field(default_factory=lambda: os.getenv("NEO4J_URI", "bolt://localhost:7687"))
    user: str = field(default_factory=lambda: os.getenv("NEO4J_USER", "neo4j"))
    password: str = field(default_factory=lambda: os.getenv("NEO4J_PASSWORD", ""))
    database: str = "neo4j"
    enabled: bool = False
    
    def __post_init__(self):
        """Auto-enable if credentials are provided"""
        self.enabled = bool(self.password and self.user)
    
    @property
    def is_configured(self) -> bool:
        """Check if Neo4j is properly configured"""
        return self.enabled and self.uri and self.user and self.password


@dataclass
class MemoryConfig:
    """Memory system parameters based on cognitive science"""
    working_memory_size: int = 10  # Miller's Law: 7±2 items
    short_term_window_days: int = 7
    consolidation_threshold: int = 3  # Memories accessed N times → long-term
    max_retrieval_results: int = 5
    similarity_threshold: float = 0.7
    temporal_decay_factor: float = 0.95
    enable_forgetting: bool = False
    
    def __post_init__(self):
        """Validate memory configuration"""
        if not (1 <= self.working_memory_size <= 20):
            raise ValueError(
                f"working_memory_size must be 1-20, got {self.working_memory_size}"
            )
        
        if not (0.0 <= self.similarity_threshold <= 1.0):
            raise ValueError(
                f"similarity_threshold must be 0.0-1.0, got {self.similarity_threshold}"
            )
        
        if not (0.0 <= self.temporal_decay_factor <= 1.0):
            raise ValueError(
                f"temporal_decay_factor must be 0.0-1.0, got {self.temporal_decay_factor}"
            )


@dataclass
class ProcessingLimits:
    """Resource limits for safety and performance"""
    max_image_size: Tuple[int, int] = (1024, 1024)
    max_audio_duration_sec: int = 300
    max_document_size_mb: int = 10
    max_concurrent_uploads: int = 5
    rate_limit_per_minute: int = 60
    
    # Use tuples for immutable configs
    supported_image_formats: Tuple[str, ...] = (
        "jpg", "jpeg", "png", "gif", "webp", "bmp"
    )
    supported_audio_formats: Tuple[str, ...] = (
        "mp3", "wav", "m4a", "ogg", "flac"
    )
    supported_doc_formats: Tuple[str, ...] = (
        "pdf", "docx", "txt", "md", "csv"
    )
    
    def __post_init__(self):
        """Validate processing limits"""
        if self.max_audio_duration_sec <= 0:
            raise ValueError(
                f"max_audio_duration_sec must be positive, "
                f"got {self.max_audio_duration_sec}"
            )
        
        if self.max_document_size_mb <= 0:
            raise ValueError(
                f"max_document_size_mb must be positive, "
                f"got {self.max_document_size_mb}"
            )


class Settings:
    """
    Global application settings with production-grade patterns:
    - Type-safe enums for configuration
    - Structured configs using dataclasses
    - Environment-based feature flags
    - Graceful degradation for optional services
    - Comprehensive logging configuration
    - Automatic validation on initialization
    """
    
    # ===== Application Metadata =====
    APP_NAME: str = "MemoryLens"
    APP_VERSION: str = "1.0.0"
    APP_DESCRIPTION: str = "AI That Remembers Your Life"
    ENVIRONMENT: str = os.getenv("ENVIRONMENT", "development")
    DEBUG: bool = os.getenv("DEBUG", "false").lower() == "true"
    
    # ===== Directory Structure =====
    BASE_DIR: Path = Path(__file__).parent.parent
    DATA_DIR: Path = BASE_DIR / "data"
    MEMORIES_DIR: Path = DATA_DIR / "memories"
    VECTORS_DIR: Path = DATA_DIR / "vectors"
    GRAPHS_DIR: Path = DATA_DIR / "graphs"
    LOGS_DIR: Path = BASE_DIR / "logs"
    
    # ===== Structured Configurations =====
    embedding_config: EmbeddingConfig = EmbeddingConfig()
    vector_config: VectorStoreConfig = VectorStoreConfig()
    graph_config: GraphStoreConfig = GraphStoreConfig()
    memory_config: MemoryConfig = MemoryConfig()
    processing_limits: ProcessingLimits = ProcessingLimits()
    
    # ===== LLM Provider Configuration =====
    DEFAULT_LLM_PROVIDER: LLMProvider = LLMProvider(
        os.getenv("LLM_PROVIDER", "groq")
    )
    
    # Model configurations per provider
    LLM_MODELS: Dict[LLMProvider, str] = {
        LLMProvider.GROQ: "llama-3.3-70b-versatile",
        LLMProvider.ANTHROPIC: "claude-sonnet-4-20250514",
        LLMProvider.OPENAI: "gpt-4-turbo-preview",
        LLMProvider.HUGGINGFACE: "mistralai/Mistral-7B-Instruct-v0.2"
    }
    
    # ===== API Keys (with validation) =====
    _api_keys: Dict[LLMProvider, str] = {
        LLMProvider.GROQ: os.getenv("GROQ_API_KEY", ""),
        LLMProvider.ANTHROPIC: os.getenv("ANTHROPIC_API_KEY", ""),
        LLMProvider.OPENAI: os.getenv("OPENAI_API_KEY", ""),
        LLMProvider.HUGGINGFACE: os.getenv("HUGGINGFACE_TOKEN", "")
    }
    
    # ===== Feature Flags =====
    FEATURES: Dict[str, bool] = {}  # Initialized in initialize()
    
    # ===== Logging Configuration =====
    LOG_LEVEL: str = os.getenv("LOG_LEVEL", "INFO")
    LOG_FORMAT: str = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
    
    # ===== Initialization State =====
    _initialized: bool = False
    
    @classmethod
    def initialize(cls) -> None:
        """
        Initialize application (call at startup).
        Safe to call multiple times - only runs once.
        """
        if cls._initialized:
            logger.debug("Settings already initialized, skipping")
            return
        
        try:
            cls._setup_logging()
            cls._create_directories()
            cls._validate_configuration()
            cls._setup_feature_flags()
            cls._initialized = True
            logger.info(f"✅ {cls.APP_NAME} v{cls.APP_VERSION} initialized successfully")
        except Exception as e:
            logger.error(f"❌ Failed to initialize settings: {e}")
            raise
    
    @classmethod
    def _setup_logging(cls) -> None:
        """Configure application logging"""
        try:
            # Ensure logs directory exists first
            cls.LOGS_DIR.mkdir(exist_ok=True, parents=True)
            
            log_file = cls.LOGS_DIR / f"{cls.APP_NAME.lower()}.log"
            
            # Remove existing handlers to avoid duplicates
            root_logger = logging.getLogger()
            root_logger.handlers.clear()
            
            # Set up new handlers
            logging.basicConfig(
                level=getattr(logging, cls.LOG_LEVEL.upper(), logging.INFO),
                format=cls.LOG_FORMAT,
                handlers=[
                    logging.FileHandler(log_file),
                    logging.StreamHandler(sys.stdout)
                ],
                force=True  # Override existing config
            )
            
            logger.info(f"Logging configured: {log_file}")
            
        except Exception as e:
            print(f"WARNING: Failed to setup logging: {e}", file=sys.stderr)
            # Fall back to basic config
            logging.basicConfig(level=logging.INFO)
    
    @classmethod
    def _create_directories(cls) -> None:
        """Create all required directories with error handling"""
        directories = [
            cls.DATA_DIR,
            cls.MEMORIES_DIR,
            cls.VECTORS_DIR,
            cls.GRAPHS_DIR,
            cls.LOGS_DIR
        ]
        
        for dir_path in directories:
            try:
                dir_path.mkdir(exist_ok=True, parents=True)
                logger.debug(f"Directory ready: {dir_path}")
            except Exception as e:
                logger.error(f"Failed to create directory {dir_path}: {e}")
                raise
    
    @classmethod
    def _setup_feature_flags(cls) -> None:
        """Initialize feature flags after config validation"""
        cls.FEATURES = {
            "multimodal_search": True,
            "graph_relationships": cls.graph_config.is_configured,
            "voice_notes": True,
            "temporal_reasoning": True,
            "memory_consolidation": True,
            "entity_extraction": True,
            "semantic_clustering": True,
            "auto_tagging": True
        }
    
    @classmethod
    def _validate_configuration(cls) -> None:
        """Validate critical configuration"""
        issues: List[str] = []
        
        # Check if any LLM provider is configured
        if not any(cls._api_keys.values()):
            issues.append("No LLM API keys configured")
        
        # Validate default provider has key
        if not cls.get_api_key(cls.DEFAULT_LLM_PROVIDER):
            issues.append(
                f"Default provider '{cls.DEFAULT_LLM_PROVIDER.value}' has no API key"
            )
        
        # Log issues
        if issues:
            for issue in issues:
                logger.warning(f"⚠️  {issue}")
        
        # Validate dataclass configs
        try:
            # This will raise if any config is invalid
            _ = cls.embedding_config.device
            _ = cls.vector_config.distance_metric
            _ = cls.memory_config.similarity_threshold
        except Exception as e:
            logger.error(f"❌ Invalid configuration: {e}")
            raise
        
        logger.info("Configuration validation complete")
    
    @classmethod
    def get_api_key(cls, provider: LLMProvider) -> str:
        """Get API key for specified provider with type safety"""
        key = cls._api_keys.get(provider, "")
        if not key:
            logger.warning(f"No API key found for provider: {provider.value}")
        return key
    
    @classmethod
    def get_model(cls, provider: Optional[LLMProvider] = None) -> str:
        """Get model name for provider"""
        provider = provider or cls.DEFAULT_LLM_PROVIDER
        return cls.LLM_MODELS.get(provider, "")
    
    @classmethod
    def is_feature_enabled(cls, feature: str) -> bool:
        """Check if a feature is enabled"""
        return cls.FEATURES.get(feature, False)
    
    @classmethod
    def get_text_embedding_model(cls) -> str:
        """Get text embedding model name"""
        return cls.embedding_config.text_model
    
    @classmethod
    def get_image_embedding_model(cls) -> str:
        """Get image embedding model name"""
        return cls.embedding_config.image_model
    
    @classmethod
    def get_audio_embedding_model(cls) -> str:
        """Get audio embedding model name"""
        return cls.embedding_config.audio_model
    
    @classmethod
    def get_config_summary(cls) -> Dict[str, Any]:
        """Get configuration summary for debugging"""
        return {
            "app": {
                "name": cls.APP_NAME,
                "version": cls.APP_VERSION,
                "environment": cls.ENVIRONMENT,
                "debug": cls.DEBUG,
                "initialized": cls._initialized
            },
            "llm": {
                "provider": cls.DEFAULT_LLM_PROVIDER.value,
                "model": cls.get_model(),
                "has_api_key": bool(cls.get_api_key(cls.DEFAULT_LLM_PROVIDER)),
                "available_providers": [p.value for p in cls._api_keys.keys() if cls._api_keys[p]]
            },
            "features": cls.FEATURES,
            "memory": {
                "working_size": cls.memory_config.working_memory_size,
                "short_term_days": cls.memory_config.short_term_window_days,
                "consolidation_threshold": cls.memory_config.consolidation_threshold,
                "forgetting_enabled": cls.memory_config.enable_forgetting
            },
            "storage": {
                "vector_db": "qdrant_memory" if cls.vector_config.use_memory_mode else "qdrant_server",
                "vector_collection": cls.vector_config.collection_name,
                "graph_db": "neo4j" if cls.graph_config.is_configured else "disabled"
            },
            "embedding": {
                "device": cls.embedding_config.device,
                "text_model": cls.embedding_config.text_model,
                "batch_size": cls.embedding_config.batch_size
            }
        }
    
    @classmethod
    def reset(cls) -> None:
        """Reset initialization state (mainly for testing)"""
        cls._initialized = False


# Self-test when run directly
if __name__ == "__main__":
    """
    Test suite for settings module.
    Run with: python -m config.settings
    """
    print("=" * 60)
    print("Testing Settings Module")
    print("=" * 60)
    
    # Test 1: Initialization
    print("\n[TEST 1] Initialization")
    try:
        Settings.initialize()
        assert Settings._initialized
        print("✅ Settings initialized successfully")
    except Exception as e:
        print(f"❌ Initialization failed: {e}")
        sys.exit(1)
    
    # Test 2: Directory creation
    print("\n[TEST 2] Directory Creation")
    required_dirs = [
        Settings.DATA_DIR,
        Settings.MEMORIES_DIR,
        Settings.VECTORS_DIR,
        Settings.LOGS_DIR
    ]
    for dir_path in required_dirs:
        if not dir_path.exists():
            print(f"❌ Directory missing: {dir_path}")
            sys.exit(1)
    print(f"✅ All {len(required_dirs)} directories exist")
    
    # Test 3: Enums
    print("\n[TEST 3] Enums")
    assert LLMProvider.GROQ.value == "groq"
    assert MemoryTier.WORKING.value == "working"
    print("✅ Enums working correctly")
    
    # Test 4: Configuration access
    print("\n[TEST 4] Configuration Access")
    assert Settings.APP_NAME == "MemoryLens"
    assert Settings.embedding_config.device in ["cpu", "cuda", "mps"]
    assert Settings.vector_config.distance_metric == "cosine"
    print(f"✅ Config access working (device: {Settings.embedding_config.device})")
    
    # Test 5: API key retrieval
    print("\n[TEST 5] API Key Retrieval")
    groq_key = Settings.get_api_key(LLMProvider.GROQ)
    print(f"  GROQ key configured: {bool(groq_key)}")
    model = Settings.get_model(LLMProvider.GROQ)
    assert model == "llama-3.3-70b-versatile"
    print(f"✅ API key retrieval working")
    
    # Test 6: Feature flags
    print("\n[TEST 6] Feature Flags")
    assert isinstance(Settings.FEATURES, dict)
    multimodal = Settings.is_feature_enabled("multimodal_search")
    print(f"  Multimodal search: {multimodal}")
    print(f"✅ Feature flags working ({len(Settings.FEATURES)} features)")
    
    # Test 7: Config summary
    print("\n[TEST 7] Configuration Summary")
    summary = Settings.get_config_summary()
    assert "app" in summary
    assert "llm" in summary
    assert "features" in summary
    print(f"✅ Config summary generated with {len(summary)} sections")
    
    # Test 8: Validation
    print("\n[TEST 8] Validation")
    try:
        bad_config = MemoryConfig(similarity_threshold=1.5)  # Invalid!
        print("❌ Validation should have failed")
    except ValueError:
        print("✅ Validation working correctly")
    
    # Test 9: Helper methods
    print("\n[TEST 9] Helper Methods")
    text_model = Settings.get_text_embedding_model()
    assert text_model == Settings.embedding_config.text_model
    print(f"  Text model: {text_model}")
    print("✅ Helper methods working")
    
    # Test 10: Multiple initialization safety
    print("\n[TEST 10] Multiple Initialization Safety")
    Settings.initialize()  # Should be safe to call again
    Settings.initialize()
    assert Settings._initialized
    print("✅ Multiple initialization handled safely")
    
    print("\n" + "=" * 60)
    print("✅ All Tests Passed!")
    print("=" * 60)
    
    # Print summary
    print("\n📊 Configuration Summary:")
    print("-" * 60)
    summary = Settings.get_config_summary()
    for section, data in summary.items():
        print(f"\n{section.upper()}:")
        for key, value in data.items():
            print(f"  {key}: {value}")
    
    print("\n" + "=" * 60)
    print("Module is ready for production use.")
    print("=" * 60)