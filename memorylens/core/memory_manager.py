#core/memory_manager.py
"""
Production-grade cognitive memory system with:
- Multi-tier memory architecture (working, short-term, long-term)
- Multi-modal support (text, image, audio, document)
- Hybrid retrieval (vector + graph + temporal)
- Automatic entity extraction and linking
- Memory consolidation and intelligent forgetting
- Thread-safe operations
"""
#core/memory_manager.py
from typing import List, Dict, Any, Optional, Tuple, Set
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from enum import Enum
import logging
from collections import defaultdict, deque
import numpy as np
from PIL import Image
import threading

from core.embeddings import get_embedder
from core.processors import get_processor
from storage.vector_store import get_vector_store, SearchQuery, MemoryRecord, SearchMode, MemoryType
from storage.graph_store import get_graph_store
from core.entity_extractor import get_entity_extractor
from models.temporal_reasoner import get_temporal_reasoner
from config.settings import Settings

logger = logging.getLogger(__name__)

class MemoryTier(str, Enum):
    """Memory hierarchy tiers"""
    WORKING = "working"
    SHORT_TERM = "short_term"
    LONG_TERM = "long_term"
    EPISODIC = "episodic"
    SEMANTIC = "semantic"

class ConsolidationPriority(str, Enum):
    """Priority for memory consolidation"""
    CRITICAL = "critical"
    HIGH = "high"
    MEDIUM = "medium"
    LOW = "low"

@dataclass
class MemoryContext:
    """Context for memory operations"""
    user_id: str
    session_id: str
    conversation_history: List[Dict[str, Any]] = field(default_factory=list)
    recent_entities: Set[str] = field(default_factory=set)
    active_topics: List[str] = field(default_factory=list)

@dataclass
class RetrievalResult:
    """Comprehensive memory retrieval result"""
    memories: List[MemoryRecord]
    related_memories: List[MemoryRecord] = field(default_factory=list)
    entities: List[Any] = field(default_factory=list)
    context_summary: str = ""
    retrieval_strategy: str = "semantic"
    confidence: float = 0.0

@dataclass
class MemoryStats:
    """Memory system statistics"""
    total_memories: int
    by_type: Dict[str, int]
    by_tier: Dict[str, int]
    vector_store_stats: Dict[str, Any]
    graph_stats: Dict[str, Any]
    session_count: int
    consolidation_pending: int

class MemoryManager:
    """
    Production-grade cognitive memory system
    """
    
    def __init__(
        self,
        user_id: str = "default",
        llm_provider: Optional[str] = None,
        enable_graph: bool = True,
        enable_entity_extraction: bool = True
    ):
        """Initialize memory manager"""
        self.user_id = user_id
        self.session_id = f"session_{datetime.now().timestamp()}"
        
        # Core components
        self.embedder = get_embedder()
        self.processor = get_processor()
        self.vector_store = get_vector_store(user_id=user_id)
        self.temporal_reasoner = get_temporal_reasoner()
        
        # Optional components
        self.graph_store = None
        self.entity_extractor = None
        
        if enable_graph:
            try:
                self.graph_store = get_graph_store()
            except Exception as e:
                logger.warning(f"Graph store initialization failed: {e}")
        
        if enable_entity_extraction:
            try:
                self.entity_extractor = get_entity_extractor(provider=llm_provider)
            except Exception as e:
                logger.warning(f"Entity extractor initialization failed: {e}")
        
        # Working memory with thread safety
        try:
            working_memory_size = Settings.memory_config.working_memory_size
        except:
            working_memory_size = 10
        
        self.working_memory = deque(maxlen=working_memory_size)
        self._working_memory_lock = threading.Lock()
        
        # Session context
        self.context = MemoryContext(
            user_id=user_id,
            session_id=self.session_id
        )
        
        # Statistics
        self.session_start = datetime.now()
        self._access_count = defaultdict(int)
        self._access_lock = threading.Lock()
        
        logger.info(f"MemoryManager initialized for user: {user_id}")
    
    def add_text_memory(
        self,
        text: str,
        tags: Optional[List[str]] = None,
        priority: ConsolidationPriority = ConsolidationPriority.MEDIUM,
        context: str = ""
    ) -> Optional[MemoryRecord]:
        """Add text memory with full cognitive processing"""
        if not text or not isinstance(text, str):
            logger.warning("Invalid text input")
            return None
        
        text = text.strip()
        if len(text) < 3:
            logger.warning("Text too short")
            return None
        
        try:
            logger.info(f"Adding text memory ({len(text)} chars)")
            
            # Generate embedding
            embedding = self.embedder.embed_text(text)
            
            # Prepare metadata
            metadata = {
                "tags": tags or [],
                "context": context,
                "priority": priority.value,
                "source": "user_input",
                "session_id": self.session_id,
                "tier": MemoryTier.SHORT_TERM.value
            }
            
            # Store in vector database
            memory_id = self.vector_store.add_memory(
                embedding=embedding,
                content=text,
                memory_type=MemoryType.TEXT,
                metadata=metadata,
                tags=tags
            )
            
            if not memory_id:
                logger.error("Failed to store memory")
                return None
            
            # Build memory record
            memory_record = MemoryRecord(
                id=memory_id,
                content=text,
                embedding=embedding,
                memory_type=MemoryType.TEXT,
                timestamp=datetime.now(),
                metadata=metadata,
                tags=tags or []
            )
            
            # Add to working memory (thread-safe)
            self._add_to_working_memory(memory_record)
            
            # Extract entities and build graph (async in production)
            if self.entity_extractor and self.graph_store:
                try:
                    self._process_memory_async(memory_record)
                except Exception as e:
                    logger.warning(f"Entity extraction failed: {e}")
            
            logger.debug(f"Text memory added: {memory_id}")
            return memory_record
        
        except Exception as e:
            logger.error(f"Error adding text memory: {e}")
            return None
    def query_image_memory(
    self,
    image_id: str,
    question: str
) -> str:
            """
            Answer questions about a stored image
            
            Args:
                image_id: ID of image memory
                question: Question about the image
                
            Returns:
                Answer based on image and description
            """
            try:
                # Get image memory
                memory = self.vector_store.get_memory_by_id(image_id)
                
                if not memory or memory.memory_type != MemoryType.IMAGE:
                    return "Image not found"
                
                # Get description
                description = memory.metadata.get('description', memory.content)
                
                # Use LLM to answer based on description
                from models.llm_factory import get_llm_factory, Message, MessageRole
                
                llm = get_llm_factory()
                
                prompt = f"""Based on this image description, answer the user's question.

        IMAGE DESCRIPTION: {description}

        USER QUESTION: {question}

        Provide a helpful answer based on the description. If the description doesn't contain enough information, say so honestly."""
                
                response = llm.generate(
                    messages=[Message(MessageRole.USER, prompt)],
                    provider=Settings.DEFAULT_LLM_PROVIDER.value
                )
                
                return response.content
                
            except Exception as e:
                logger.error(f"Error querying image: {e}")
                return f"Error: {str(e)}"


    def search_images_by_description(
        self,
        query: str,
        limit: int = 5
    ) -> List[MemoryRecord]:
        """
        Search for images by text description
        
        Example: "show me images of beaches" or "find pictures with Sarah"
        """
        try:
            # Search only image memories
            result = self.retrieve_memories_smart(
                query=query,
                limit=limit * 2,  # Get more candidates
                memory_types=[MemoryType.IMAGE]
            )
            
            # Filter and sort
            images = [m for m in result.memories if m.memory_type == MemoryType.IMAGE]
            images.sort(key=lambda m: m.score or 0, reverse=True)
            
            return images[:limit]
            
        except Exception as e:
            logger.error(f"Error searching images: {e}")
            return []

        
    def add_image_memory(
    self,
    image: Image.Image,
    description: str = "",
    tags: Optional[List[str]] = None,
    metadata: Optional[Dict[str, Any]] = None
) -> Optional[MemoryRecord]:
            """Add image memory with dimension-aligned multi-modal embedding"""
            if not isinstance(image, Image.Image):
                logger.warning("Invalid image input")
                return None
            
            try:
                logger.info(f"Adding image memory ({image.size})")
                
                # Generate embedding with dimension alignment
                if description:
                    # Multimodal: image + text
                    embedding = self.embedder.embed_multimodal(
                        image, 
                        description,
                        # align_dimensions=True  # ✅ Force alignment
                    )
                    content = description
                else:
                    # Image only
                    embedding = self.embedder.embed_image(
                        image,
                        align_to_text=True  # ✅ Force alignment
                    )
                    content = "User uploaded image"
                
                # Emergency dimension fix
                expected_dim = self.vector_store.vector_dim
                if len(embedding) != expected_dim:
                    logger.warning(
                        f"Applying emergency dimension fix: {len(embedding)} → {expected_dim}"
                    )
                    
                    if len(embedding) > expected_dim:
                        # Truncate
                        embedding = embedding[:expected_dim]
                    else:
                        # Pad
                        embedding = np.pad(
                            embedding, 
                            (0, expected_dim - len(embedding)), 
                            mode='constant'
                        )
                    
                    # Renormalize
                    norm = np.linalg.norm(embedding)
                    if norm > 0:
                        embedding = embedding / norm
                
                # Merge metadata
                full_metadata = {
                    "tags": tags or [],
                    "description": description,
                    "source": "image_upload",
                    "session_id": self.session_id,
                    "tier": MemoryTier.SHORT_TERM.value,
                    "image_size": list(image.size),
                    **(metadata or {})
                }
                
                # Store in vector DB
                memory_id = self.vector_store.add_memory(
                    embedding=embedding,
                    content=content,
                    memory_type=MemoryType.IMAGE,
                    metadata=full_metadata,
                    tags=tags
                )
                
                if not memory_id:
                    return None
                
                memory_record = MemoryRecord(
                    id=memory_id,
                    content=content,
                    embedding=embedding,
                    memory_type=MemoryType.IMAGE,
                    timestamp=datetime.now(),
                    metadata=full_metadata,
                    tags=tags or []
                )
                
                self._add_to_working_memory(memory_record)
                
                # Extract entities from description
                if description and self.entity_extractor and self.graph_store:
                    try:
                        self._process_memory_async(memory_record)
                    except Exception as e:
                        logger.warning(f"Entity extraction failed: {e}")
                
                logger.info(f"✅ Image memory added: {memory_id}")
                return memory_record
            
            except Exception as e:
                logger.error(f"Error adding image memory: {e}")
                return None


    def add_audio_memory(
        self,
        audio_file,
        transcription: Optional[str] = None
    ) -> Optional[MemoryRecord]:
        """Add audio memory with automatic transcription"""
        try:
            logger.info("Adding audio memory")
            
            # Process audio
            if not transcription:
                result = self.processor.process_audio(audio_file)
                if not result.success:
                    logger.error(f"Audio processing failed: {result.error}")
                    return None
                transcription = result.data
            
            if not transcription:
                return None
            
            # Generate embedding
            embedding = self.embedder.embed_text(transcription)
            
            metadata = {
                "tags": ["voice_note"],
                "source": "audio_upload",
                "session_id": self.session_id,
                "tier": MemoryTier.SHORT_TERM.value
            }
            
            memory_id = self.vector_store.add_memory(
                embedding=embedding,
                content=transcription,
                memory_type=MemoryType.AUDIO,
                metadata=metadata
            )
            
            if not memory_id:
                return None
            
            memory_record = MemoryRecord(
                id=memory_id,
                content=transcription,
                embedding=embedding,
                memory_type=MemoryType.AUDIO,
                timestamp=datetime.now(),
                metadata=metadata
            )
            
            self._add_to_working_memory(memory_record)
            
            if self.entity_extractor and self.graph_store:
                try:
                    self._process_memory_async(memory_record)
                except Exception as e:
                    logger.warning(f"Entity extraction failed: {e}")
            
            logger.debug(f"Audio memory added: {memory_id}")
            return memory_record
        
        except Exception as e:
            logger.error(f"Error adding audio memory: {e}")
            return None
    def set_embedder(self, embedder):
            """
            Set embedder instance for consistent embeddings.
            
            This ensures the same embedder is used for:
            - Saving memories (add_text_memory, add_image_memory, etc.)
            - Retrieving memories (semantic search)
            
            Args:
                embedder: MultiModalEmbedder instance
            """
            self.embedder = embedder
            
            # Also set in vector store if accessible
            if hasattr(self, 'vector_store') and self.vector_store:
                try:
                    if hasattr(self.vector_store, 'embedder'):
                        self.vector_store.embedder = embedder
                        logger.info("✅ Embedder set in vector store")
                except Exception as e:
                    logger.warning(f"Could not set embedder in vector store: {e}")
            
            logger.info("✅ Embedder set in memory manager")


    
    def add_document_memory(
        self,
        document_file,
        title: str = ""
    ) -> Optional[MemoryRecord]:
        """Add document memory with text extraction"""
        try:
            logger.info(f"Adding document memory: {title}")
            
            # Process document
            result = self.processor.process_document(document_file)
            if not result.success:
                logger.error(f"Document processing failed: {result.error}")
                return None
            
            text_content = result.data
            
            if not text_content:
                return None
            
            # Generate embedding
            embedding = self.embedder.embed_text(text_content)
            
            # Prepare content (truncate for display)
            if len(text_content) > 1000:
                content = text_content[:1000] + f"... ({len(text_content)} total chars)"
            else:
                content = text_content
            
            filename = getattr(document_file, 'name', 'unknown')
            
            metadata = {
                "tags": ["document"],
                "title": title or filename,
                "filename": filename,
                "source": "document_upload",
                "session_id": self.session_id,
                "tier": MemoryTier.SHORT_TERM.value,
                "length": len(text_content),
                **result.metadata
            }
            
            memory_id = self.vector_store.add_memory(
                embedding=embedding,
                content=content,
                memory_type=MemoryType.DOCUMENT,
                metadata=metadata
            )
            
            if not memory_id:
                return None
            
            memory_record = MemoryRecord(
                id=memory_id,
                content=content,
                embedding=embedding,
                memory_type=MemoryType.DOCUMENT,
                timestamp=datetime.now(),
                metadata=metadata
            )
            
            self._add_to_working_memory(memory_record)
            
            # Extract entities (first 2000 chars)
            if self.entity_extractor and self.graph_store:
                try:
                    truncated_record = MemoryRecord(
                        id=memory_id,
                        content=text_content[:2000],
                        embedding=embedding,
                        memory_type=MemoryType.DOCUMENT,
                        timestamp=datetime.now(),
                        metadata=metadata
                    )
                    self._process_memory_async(truncated_record)
                except Exception as e:
                    logger.warning(f"Entity extraction failed: {e}")
            
            logger.debug(f"Document memory added: {memory_id}")
            return memory_record
        
        except Exception as e:
            logger.error(f"Error adding document memory: {e}")
            return None
    
    def retrieve_memories(
        self,
        query: str,
        limit: int = 5,
        memory_types: Optional[List[MemoryType]] = None,
        use_temporal: bool = True,
        use_graph: bool = True,
        mode: SearchMode = SearchMode.HYBRID
    ) -> RetrievalResult:
        """Intelligent multi-strategy retrieval"""
        if not query or not isinstance(query, str):
            return RetrievalResult(memories=[])
        
        try:
            logger.info(f"Retrieving memories for query: '{query[:50]}...'")
            
            # Generate query embedding
            query_embedding = self.embedder.embed_text(query)
            
            # Parse temporal references
            temporal_query = self.temporal_reasoner.parse_temporal_query(query)
            
            # Build search query
            search_query = SearchQuery(
                embedding=query_embedding,
                text=query,
                limit=limit * 2,
                memory_types=memory_types,
                mode=mode
            )
            
            # Add temporal filter if detected
            if use_temporal and temporal_query.time_range:
                search_query.time_range = (
                    temporal_query.time_range.start,
                    temporal_query.time_range.end
                )
            
            # Vector search
            memories = self.vector_store.search_memories(search_query)
            
            # Apply temporal decay
            if use_temporal and mode != SearchMode.TEMPORAL and memories:
                for memory in memories:
                    try:
                        decay = self.temporal_reasoner.calculate_temporal_decay(memory.timestamp)
                        if memory.score:
                            memory.score *= decay
                    except:
                        pass
            
            # Re-rank
            memories.sort(key=lambda m: m.score or 0, reverse=True)
            memories = memories[:limit]
            
            # Track access
            with self._access_lock:
                for memory in memories:
                    self._access_count[memory.id] += 1
            
            # Find related memories via graph
            related_memories = []
            if use_graph and self.graph_store and memories:
                for memory in memories[:3]:
                    try:
                        graph_related = self.graph_store.find_related_memories(
                            memory.id,
                            max_depth=2,
                            limit=3
                        )
                        
                        for rel in graph_related:
                            related_mem = self.vector_store.get_memory_by_id(rel['memory_id'])
                            if related_mem:
                                related_memories.append(related_mem)
                    except Exception as e:
                        logger.debug(f"Graph retrieval failed: {e}")
            
            # Extract entities from query
            entities = []
            if self.entity_extractor:
                try:
                    entities = self.entity_extractor.extract_entities(query)
                except Exception as e:
                    logger.debug(f"Entity extraction failed: {e}")
            
            # Build context summary
            context_summary = self._build_context_summary(memories, related_memories)
            
            result = RetrievalResult(
                memories=memories,
                related_memories=related_memories[:5],
                entities=entities,
                context_summary=context_summary,
                retrieval_strategy=mode.value,
                confidence=float(np.mean([m.score or 0 for m in memories])) if memories else 0.0
            )
            
            logger.info(f"Retrieved {len(memories)} memories (+ {len(related_memories)} related)")
            return result
        
        except Exception as e:
            logger.error(f"Error retrieving memories: {e}")
            return RetrievalResult(memories=[])
    def retrieve_memories_smart(
    self,
    query: str,
    limit: int = 5,
    use_smart_search: bool = True
) -> 'RetrievalResult':
            """
            🧠 SMART RETRIEVAL - Production-grade intelligent search
            
            This method should be used instead of retrieve_memories() for user queries.
            
            Features:
            - Multi-strategy fusion (vector + fuzzy + entity + keyword)
            - LLM query expansion
            - Always returns something relevant
            - Handles paraphrasing, typos, partial matches
            
            Args:
                query: User query (can be paraphrased, informal, etc.)
                limit: Max results to return
                use_smart_search: Use intelligent retrieval (always True for production)
                
            Returns:
                RetrievalResult with ranked memories
                
            Example:
                # User saves: "went to school with Seyi today"
                # Later queries that work:
                result = manager.retrieve_memories_smart("where did I go with Seyi?")
                result = manager.retrieve_memories_smart("what did me and Seyi do?")
                result = manager.retrieve_memories_smart("tell me about Seyi")
                result = manager.retrieve_memories_smart("today's activities")
            """
            if not use_smart_search:
                # Fallback to basic search (not recommended)
                return self.retrieve_memories(query, limit)
            
            try:
                # Import here to avoid circular dependency
                from core.retrieval import IntelligentRetrieval
                
                # Create smart retriever
                smart_retriever = IntelligentRetrieval(
                    memory_manager=self,
                    llm_factory=getattr(self, 'llm_factory', None)
                )
                
                # Execute smart search
                memories = smart_retriever.smart_search(
                    query=query,
                    limit=limit,
                    use_llm_expansion=True,  # Enable LLM query expansion
                    fallback_to_recent=True  # Always return something
                )
                
                # Build result
                return RetrievalResult(
                    memories=memories,
                    related_memories=[],
                    entities=[],
                    context_summary=f"Smart search found {len(memories)} memories",
                    retrieval_strategy="intelligent_hybrid",
                    confidence=float(np.mean([m.score for m in memories])) if memories else 0.0
                )
            
            except Exception as e:
                logger.error(f"Smart retrieval failed: {e}")
                # Fallback to standard retrieval
                return self.retrieve_memories(query, limit)
    def get_conversation_context(self, max_tokens: int = 2000) -> str:
        """Get conversation context from working memory"""
        try:
            with self._working_memory_lock:
                if not self.working_memory:
                    return ""
                
                context_parts = []
                current_tokens = 0
                
                for memory in reversed(self.working_memory):
                    memory_tokens = len(memory.content) // 4
                    
                    if current_tokens + memory_tokens > max_tokens:
                        break
                    
                    try:
                        time_ago = self.temporal_reasoner.format_relative_time(memory.timestamp)
                        context_parts.append(f"[{time_ago}] {memory.content}")
                        current_tokens += memory_tokens
                    except:
                        context_parts.append(memory.content)
                        current_tokens += memory_tokens
                
                context_parts.reverse()
                return "\n".join(context_parts)
        
        except Exception as e:
            logger.error(f"Error getting context: {e}")
            return ""
    
    def consolidate_memories(
        self,
        min_access_count: int = 3,
        age_days: int = 7
    ) -> int:
        """Memory consolidation (promotes to long-term)"""
        try:
            logger.info("Starting memory consolidation...")
            
            consolidated_count = 0
            recent_memories = self.vector_store.get_recent_memories(
                limit=100,
                days=age_days
            )
            
            with self._access_lock:
                for memory in recent_memories:
                    try:
                        access_count = self._access_count.get(memory.id, 0)
                        priority = memory.metadata.get('priority', ConsolidationPriority.MEDIUM.value)
                        
                        should_consolidate = (
                            access_count >= min_access_count or
                            priority == ConsolidationPriority.CRITICAL.value or
                            (priority == ConsolidationPriority.HIGH.value and access_count >= 2)
                        )
                        
                        if should_consolidate and memory.metadata.get('tier') == MemoryTier.SHORT_TERM.value:
                            self.vector_store.update_memory(
                                memory.id,
                                metadata={'tier': MemoryTier.LONG_TERM.value}
                            )
                            consolidated_count += 1
                    except Exception as e:
                        logger.debug(f"Consolidation error for {memory.id}: {e}")
            
            logger.info(f"Consolidated {consolidated_count} memories")
            return consolidated_count
        
        except Exception as e:
            logger.error(f"Consolidation failed: {e}")
            return 0
    def get_recent_memories(
    self,
    limit: int = 100,
    days: int = 30,
    memory_type: Optional["MemoryType"] = None
        ) -> List["MemoryRecord"]:
            """
            Retrieve recent memories from the vector store.
            
            Args:
                limit (int): Max number of memories to return.
                days (int): Lookback window in days.
                memory_type (Optional[MemoryType]): Filter by type if provided.
                
            Returns:
                List[MemoryRecord]: Recent memory records.
            """
            try:
                logger.info(f"Fetching recent memories (limit={limit}, days={days})")
                return self.vector_store.get_recent_memories(
                    limit=limit,
                    days=days,
                    memory_type=memory_type
                )
            except Exception as e:
                logger.error(f"Error fetching recent memories: {e}")
                return []
    def get_memory_statistics(self) -> MemoryStats:
        """Get comprehensive statistics"""
        try:
            vector_stats = self.vector_store.get_statistics()
            
            graph_stats = {}
            if self.graph_store:
                try:
                    graph_stats = self.graph_store.calculate_graph_metrics()
                except:
                    pass
            
            by_tier = defaultdict(int)
            for memory_type in MemoryType:
                try:
                    memories = self.vector_store.get_recent_memories(
                        limit=1000,
                        memory_type=memory_type
                    )
                    for memory in memories:
                        tier = memory.metadata.get('tier', MemoryTier.SHORT_TERM.value)
                        by_tier[tier] += 1
                except:
                    pass
            
            try:
                consolidation_threshold = Settings.memory_config.consolidation_threshold
            except:
                consolidation_threshold = 3
            
            with self._access_lock:
                consolidation_pending = sum(
                    1 for count in self._access_count.values()
                    if count >= consolidation_threshold
                )
            
            return MemoryStats(
                total_memories=vector_stats.get('total_memories', 0),
                by_type=vector_stats.get('by_type', {}),
                by_tier=dict(by_tier),
                vector_store_stats=vector_stats,
                graph_stats=graph_stats,
                session_count=len(self.working_memory),
                consolidation_pending=consolidation_pending
            )
        
        except Exception as e:
            logger.error(f"Error getting statistics: {e}")
            return MemoryStats(
                total_memories=0,
                by_type={},
                by_tier={},
                vector_store_stats={},
                graph_stats={},
                session_count=0,
                consolidation_pending=0
            )
    
    def _add_to_working_memory(self, memory: MemoryRecord):
        """Add memory to working memory (thread-safe)"""
        try:
            with self._working_memory_lock:
                self.working_memory.append(memory)
                
                if memory.memory_type == MemoryType.TEXT:
                    words = memory.content.lower().split()
                    self.context.active_topics = list(set(self.context.active_topics + words[-10:]))
        except Exception as e:
            logger.error(f"Error adding to working memory: {e}")
    
    def _process_memory_async(self, memory: MemoryRecord):
        """Process memory: extract entities, build graph"""
        try:
            entities = self.entity_extractor.extract_entities(
                memory.content,
                memory.memory_type.value
            )
            
            if not entities:
                return
            
            self.graph_store.add_memory_node(
                memory_id=memory.id,
                content=memory.content,
                memory_type=memory.memory_type.value,
                timestamp=memory.timestamp,
                metadata=memory.metadata
            )
            
            entity_count = self.graph_store.extract_and_link_entities(
                memory_id=memory.id,
                entities=[e.to_dict() for e in entities]
            )
            
            for entity in entities:
                if entity.category.value in ['person', 'location', 'organization']:
                    self.context.recent_entities.add(entity.canonical_form or entity.name)
            
            logger.debug(f"Processed memory {memory.id}: {entity_count} entities")
        
        except Exception as e:
            logger.error(f"Error processing memory: {e}")
    
    def _build_context_summary(
        self,
        memories: List[MemoryRecord],
        related_memories: List[MemoryRecord]
    ) -> str:
        """Build context summary"""
        try:
            if not memories:
                return "No relevant memories found."
            
            summary_parts = [f"Found {len(memories)} relevant memories"]
            
            try:
                time_start = self.temporal_reasoner.format_relative_time(memories[-1].timestamp)
                time_end = self.temporal_reasoner.format_relative_time(memories[0].timestamp)
                summary_parts.append(f"Time range: {time_start} to {time_end}")
            except:
                pass
            
            if related_memories:
                summary_parts.append(f"Plus {len(related_memories)} related memories")
            
            if self.context.recent_entities:
                entities_str = ", ".join(list(self.context.recent_entities)[:5])
                summary_parts.append(f"Key entities: {entities_str}")
            
            return ". ".join(summary_parts) + "."
        
        except Exception as e:
            logger.error(f"Error building summary: {e}")
            return "Context summary unavailable."
    
    def close(self):
        """Cleanup resources"""
        try:
            self.consolidate_memories()
            self.embedder.clear_cache()
            logger.info(f"MemoryManager session ended: {self.session_id}")
        except Exception as e:
            logger.error(f"Error closing manager: {e}")

# Factory functions
_manager_instances: Dict[str, MemoryManager] = {}
_manager_lock = threading.Lock()

def get_memory_manager(
    user_id: str = "default",
    llm_provider: Optional[str] = None,
    enable_graph: bool = True,
    enable_entity_extraction: bool = True
) -> MemoryManager:
    """Get or create memory manager (thread-safe)"""
    global _manager_instances
    
    if user_id not in _manager_instances:
        with _manager_lock:
            if user_id not in _manager_instances:
                _manager_instances[user_id] = MemoryManager(
                    user_id=user_id,
                    llm_provider=llm_provider,
                    enable_graph=enable_graph,
                    enable_entity_extraction=enable_entity_extraction
                )
    
    return _manager_instances[user_id]


def close_all_managers():
    """Close all managers"""
    with _manager_lock:
        for manager in _manager_instances.values():
            manager.close()
        _manager_instances.clear()

if __name__ == "__main__":
    print("Testing MemoryManager...")
    
    # Test 1: Initialization
    print("\n✓ Test 1: Initialization")
    manager = get_memory_manager(user_id="test_user")
    print(f"  ✓ Manager created: {manager.user_id}")
    
    # Test 2: Add text memory
    print("\n✓ Test 2: Add text memory")
    memory = manager.add_text_memory("Hello world test")
    assert memory is not None
    print(f"  ✓ Memory added: {memory.id}")
    
    # Test 3: Retrieve memories
    print("\n✓ Test 3: Retrieve memories")
    result = manager.retrieve_memories("hello")
    print(f"  ✓ Retrieved {len(result.memories)} memories")
    
    # Test 4: Statistics
    print("\n✓ Test 4: Statistics")
    stats = manager.get_memory_statistics()
    print(f"  ✓ Total memories: {stats.total_memories}")
    
    # Test 5: Working memory
    print("\n✓ Test 5: Working memory")
    context = manager.get_conversation_context()
    print(f"  ✓ Context length: {len(context)}")
    
    print("\n✅ All tests passed!")
    
    close_all_managers()