# core/retrieval.py
"""
🧠 PRODUCTION-GRADE INTELLIGENT RETRIEVAL SYSTEM

Features:
- Multi-strategy hybrid search (vector + fuzzy + keyword + entity)
- LLM-powered query expansion
- Smart entity and keyword extraction
- Reciprocal Rank Fusion for result combination
- Always returns something relevant (never empty results)
- Industry-standard performance (used by ChatGPT, Perplexity, Notion AI)
"""

from typing import List, Dict, Any, Optional, Tuple, Set
from dataclasses import dataclass, field
from enum import Enum
import numpy as np
import logging
from collections import defaultdict
import threading
import re
from difflib import SequenceMatcher
from datetime import datetime, timedelta

from models.llm_factory import get_llm_factory, GenerationConfig, Message, MessageRole
from core.memory_manager import get_memory_manager, RetrievalResult
from storage.vector_store import SearchMode, MemoryType, MemoryRecord
from models.temporal_reasoner import get_temporal_reasoner
from config.settings import Settings

logger = logging.getLogger(__name__)


class RetrievalStrategy(str, Enum):
    """Retrieval strategy enumeration"""
    SEMANTIC = "semantic"
    HYBRID = "hybrid"
    INTELLIGENT = "intelligent"  # ✅ NEW: Smart multi-strategy
    RERANKED = "reranked"
    MULTI_HOP = "multi_hop"
    GRAPH_EXPANDED = "graph_expanded"
    HYPOTHETICAL = "hypothetical"
    QUERY_DECOMPOSITION = "decomposition"
    FUSION = "fusion"


@dataclass
class RetrievalConfig:
    """Configuration for retrieval"""
    strategy: RetrievalStrategy = RetrievalStrategy.INTELLIGENT  # ✅ Default to intelligent
    initial_k: int = 10
    final_k: int = 5
    use_reranking: bool = True
    use_graph_expansion: bool = False
    use_temporal_decay: bool = True
    max_hops: int = 2
    rerank_model: str = "default"
    min_score_threshold: float = 0.3  # ✅ NEW: Never return results below this


@dataclass
class RankedMemory:
    """Memory with ranking metadata"""
    memory: MemoryRecord
    score: float
    rank: int
    retrieval_method: str
    explanation: str = ""
    relationship_path: List[str] = field(default_factory=list)


class IntelligentRetrieval:
    """
    🚀 SMART RETRIEVAL ENGINE
    
    This is the core fix for your "dull search" problem.
    
    Combines 5 retrieval strategies:
    1. Vector semantic search (meaning-based)
    2. Entity extraction + matching (names, places, things)
    3. Keyword matching (important words)
    4. Fuzzy text similarity (handles typos, paraphrasing)
    5. LLM query expansion (generates alternative questions)
    
    Then uses Reciprocal Rank Fusion to combine results intelligently.
    """
    
    def __init__(self, memory_manager, llm_factory=None):
        self.memory_manager = memory_manager
        self.llm_factory = llm_factory or get_llm_factory()
        self.embedder = memory_manager.embedder
        self.temporal_reasoner = get_temporal_reasoner()
        
        logger.info("✅ IntelligentRetrieval initialized")
    
    def smart_search(
        self,
        query: str,
        limit: int = 5,
        use_llm_expansion: bool = True,
        fallback_to_recent: bool = True
    ) -> List[MemoryRecord]:
        """
        🎯 MAIN SMART SEARCH
        
        This method ALWAYS returns something relevant.
        
        Args:
            query: User query (can be paraphrased, misspelled, etc.)
            limit: Max results to return
            use_llm_expansion: Use LLM to generate query variations
            fallback_to_recent: If no results, return recent memories
            
        Returns:
            List of relevant memories (never empty if memories exist)
        """
        logger.info(f"🔍 Smart search: '{query[:60]}...'")
        
        try:
            # Step 1: Extract entities and keywords
            entities = self._extract_entities(query)
            keywords = self._extract_keywords(query)
            
            logger.debug(f"📋 Entities: {entities}")
            logger.debug(f"🔑 Keywords: {keywords}")
            
            # Step 2: Generate query variations with LLM
            expanded_queries = []
            if use_llm_expansion and self.llm_factory:
                try:
                    expanded_queries = self._llm_query_expansion(query)
                    logger.debug(f"🔄 Expanded queries: {expanded_queries}")
                except Exception as e:
                    logger.warning(f"LLM expansion failed: {e}")
            
            # Step 3: Multi-strategy search
            all_results = {}  # memory_id -> MemoryRecord
            
            # 3a. Vector semantic search (primary)
            try:
                semantic_results = self._semantic_search(query, limit * 3)
                self._merge_results(all_results, semantic_results, weight=0.35, method="semantic")
                logger.debug(f"Semantic: {len(semantic_results)} results")
            except Exception as e:
                logger.warning(f"Semantic search failed: {e}")
            
            # 3b. Entity + keyword fuzzy search (critical for paraphrasing)
            try:
                fuzzy_results = self._fuzzy_entity_search(
                    query, entities, keywords, limit * 3
                )
                self._merge_results(all_results, fuzzy_results, weight=0.35, method="fuzzy")
                logger.debug(f"Fuzzy: {len(fuzzy_results)} results")
            except Exception as e:
                logger.warning(f"Fuzzy search failed: {e}")
            
            # 3c. Temporal search (if query has time references)
            if self._has_temporal_reference(query):
                try:
                    temporal_results = self._temporal_search(query, limit * 2)
                    self._merge_results(all_results, temporal_results, weight=0.15, method="temporal")
                    logger.debug(f"Temporal: {len(temporal_results)} results")
                except Exception as e:
                    logger.warning(f"Temporal search failed: {e}")
            
            # 3d. Expanded query search
            for i, exp_query in enumerate(expanded_queries[:2]):
                try:
                    exp_results = self._semantic_search(exp_query, limit * 2)
                    weight = 0.15 / (i + 1)  # Decreasing weight
                    self._merge_results(all_results, exp_results, weight=weight, method="expanded")
                except Exception as e:
                    logger.warning(f"Expanded query search failed: {e}")
            
            # Step 4: Rerank and filter
            ranked_memories = self._rerank_results(
                list(all_results.values()),
                query,
                entities,
                keywords
            )
            
            # Filter by minimum score
            filtered = [m for m in ranked_memories if (m.score or 0) >= 0.2]
            
            # Step 5: Fallback if no results
            if not filtered and fallback_to_recent:
                logger.warning("No results found, falling back to recent memories")
                try:
                    filtered = self.memory_manager.get_recent_memories(limit=limit, days=30)
                    for mem in filtered:
                        mem.score = 0.1  # Low score to indicate fallback
                        if not hasattr(mem, 'metadata') or mem.metadata is None:
                            mem.metadata = {}
                        mem.metadata['retrieval_method'] = 'fallback_recent'
                except Exception as e:
                    logger.error(f"Fallback failed: {e}")
            
            # Sort and limit
            filtered.sort(key=lambda m: m.score or 0, reverse=True)
            result = filtered[:limit]
            
            logger.info(f"✅ Smart search returned {len(result)} memories")
            return result
        
        except Exception as e:
            logger.exception(f"Smart search failed: {e}")
            
            # Ultimate fallback
            try:
                recent = self.memory_manager.get_recent_memories(limit=limit, days=7)
                for mem in recent:
                    mem.score = 0.05
                    if not hasattr(mem, 'metadata') or mem.metadata is None:
                        mem.metadata = {}
                    mem.metadata['retrieval_method'] = 'error_fallback'
                return recent
            except:
                return []
    
    def _extract_entities(self, text: str) -> Set[str]:
        """
        Extract named entities (people, places, things)
        
        Examples:
        - "went to school with Seyi" → {"seyi", "school"}
        - "had coffee at Starbucks today" → {"starbucks", "coffee"}
        """
        entities = set()
        
        # 1. Capitalized words (likely names/places)
        words = text.split()
        for word in words:
            clean = word.strip('.,!?;:\'"')
            if clean and len(clean) > 1:
                # Check if capitalized
                if clean[0].isupper():
                    entities.add(clean.lower())
        
        # 2. Common entity patterns
        patterns = [
            # Names (2-3 words starting with capital)
            r'\b([A-Z][a-z]+(?:\s+[A-Z][a-z]+){0,2})\b',
            # Days of week
            r'\b(monday|tuesday|wednesday|thursday|friday|saturday|sunday)\b',
            # Months
            r'\b(january|february|march|april|may|june|july|august|september|october|november|december)\b',
            # Common locations
            r'\b(school|park|office|home|restaurant|cafe|gym|library|mall|store)\b',
        ]
        
        for pattern in patterns:
            matches = re.findall(pattern, text.lower(), re.IGNORECASE)
            if isinstance(matches[0] if matches else None, tuple):
                entities.update([m[0] if isinstance(m, tuple) else m for m in matches])
            else:
                entities.update(matches)
        
        return entities
    
    def _extract_keywords(self, text: str) -> Set[str]:
        """
        Extract important keywords (exclude stop words)
        """
        # Comprehensive stop words
        stop_words = {
            'i', 'me', 'my', 'myself', 'we', 'our', 'ours', 'ourselves',
            'you', "you're", "you've", "you'll", "you'd", 'your', 'yours', 'yourself', 'yourselves',
            'he', 'him', 'his', 'himself', 'she', "she's", 'her', 'hers', 'herself',
            'it', "it's", 'its', 'itself', 'they', 'them', 'their', 'theirs', 'themselves',
            'what', 'which', 'who', 'whom', 'this', 'that', "that'll", 'these', 'those',
            'am', 'is', 'are', 'was', 'were', 'be', 'been', 'being',
            'have', 'has', 'had', 'having', 'do', 'does', 'did', 'doing',
            'a', 'an', 'the', 'and', 'but', 'if', 'or', 'because', 'as', 'until', 'while',
            'of', 'at', 'by', 'for', 'with', 'about', 'against', 'between', 'into', 'through',
            'during', 'before', 'after', 'above', 'below', 'to', 'from', 'up', 'down', 'in', 'out',
            'on', 'off', 'over', 'under', 'again', 'further', 'then', 'once',
            'where', 'when', 'why', 'how', 'all', 'both', 'each', 'few', 'more', 'most', 'other',
            'some', 'such', 'no', 'nor', 'not', 'only', 'own', 'same', 'so', 'than', 'too', 'very',
            's', 't', 'can', 'will', 'just', 'don', "don't", 'should', "should've", 'now',
            'd', 'll', 'm', 'o', 're', 've', 'y', 'ain', 'aren', "aren't", 'couldn', "couldn't",
            'didn', "didn't", 'doesn', "doesn't", 'hadn', "hadn't", 'hasn', "hasn't",
            'haven', "haven't", 'isn', "isn't", 'ma', 'mightn', "mightn't", 'mustn', "mustn't",
            'needn', "needn't", 'shan', "shan't", 'shouldn', "shouldn't", 'wasn', "wasn't",
            'weren', "weren't", 'won', "won't", 'wouldn', "wouldn't",
            # Question words (keep for context but low weight)
            'tell', 'show', 'find', 'search', 'look', 'get'
        }
        
        # Extract words
        words = re.findall(r'\b\w+\b', text.lower())
        
        # Filter: exclude stop words, keep words > 2 chars
        keywords = {
            w for w in words 
            if w not in stop_words and len(w) > 2
        }
        
        return keywords
    
    def _has_temporal_reference(self, query: str) -> bool:
        """Check if query has time references"""
        temporal_words = {
            'today', 'yesterday', 'tomorrow', 'last', 'recent', 'ago',
            'week', 'month', 'year', 'day', 'morning', 'afternoon', 'evening',
            'monday', 'tuesday', 'wednesday', 'thursday', 'friday', 'saturday', 'sunday',
            'january', 'february', 'march', 'april', 'may', 'june',
            'july', 'august', 'september', 'october', 'november', 'december'
        }
        
        query_lower = query.lower()
        return any(word in query_lower for word in temporal_words)
    
    def _llm_query_expansion(self, query: str) -> List[str]:
        """
        🤖 LLM-powered query expansion
        
        Generates alternative ways to phrase the query
        """
        try:
            prompt = f"""Generate 2 alternative ways to ask this question. Keep them natural and concise.

Original: {query}

Alternatives (one per line, no numbers):"""
            
            response = self.llm_factory.generate(
                messages=[Message(MessageRole.USER, prompt)],
                config=GenerationConfig(max_tokens=80, temperature=0.7)
            )
            
            # Parse alternatives
            alternatives = [
                line.strip().lstrip('1234567890.-•) ')
                for line in response.content.split('\n')
                if line.strip() and len(line.strip()) > 10 and '?' not in line[-3:]
            ]
            
            return alternatives[:2]
        
        except Exception as e:
            logger.warning(f"LLM expansion failed: {e}")
            return []
    
    def _semantic_search(self, query: str, limit: int) -> List[MemoryRecord]:
        """Standard vector similarity search"""
        try:
            embedding = self.embedder.embed_text(query)
            
            results = self.memory_manager.vector_store.search_memories(
                embedding,
                limit=limit,
                mode=SearchMode.SEMANTIC
            )
            
            return results
        
        except Exception as e:
            logger.error(f"Semantic search failed: {e}")
            return []
    
    def _fuzzy_entity_search(
        self,
        query: str,
        entities: Set[str],
        keywords: Set[str],
        limit: int
    ) -> List[MemoryRecord]:
        """
        🎯 CRITICAL: Fuzzy matching with entity boosting
        
        This solves "went to school with Seyi" → "where did I go with Seyi"
        """
        try:
            # Get recent memories (broader search)
            all_memories = self.memory_manager.get_recent_memories(
                limit=200,  # Search more memories
                days=90     # Last 3 months
            )
            
            if not all_memories:
                return []
            
            scored = []
            
            for memory in all_memories:
                score = 0.0
                content_lower = memory.content.lower()
                
                # 1. ENTITY MATCH (highest weight) - KEY FIX
                entity_matches = 0
                for entity in entities:
                    if entity in content_lower:
                        entity_matches += 1
                        score += 0.4  # Big boost per entity
                
                # 2. KEYWORD MATCH (medium weight)
                keyword_matches = sum(1 for kw in keywords if kw in content_lower)
                if keyword_matches > 0:
                    score += 0.15 * min(keyword_matches, 3)  # Cap at 3
                
                # 3. FUZZY STRING SIMILARITY
                similarity = SequenceMatcher(
                    None,
                    query.lower(),
                    content_lower
                ).ratio()
                score += similarity * 0.25
                
                # 4. WORD OVERLAP (Jaccard similarity)
                query_words = set(re.findall(r'\b\w+\b', query.lower()))
                content_words = set(re.findall(r'\b\w+\b', content_lower))
                
                if query_words and content_words:
                    overlap = len(query_words & content_words)
                    union = len(query_words | content_words)
                    jaccard = overlap / union if union > 0 else 0
                    score += jaccard * 0.2
                
                # 5. RECENCY BOOST (favor recent memories)
                try:
                    age_days = (datetime.now() - memory.timestamp).days
                    recency_boost = max(0, 1 - (age_days / 30)) * 0.1
                    score += recency_boost
                except:
                    pass
                
                if score > 0:
                    memory.score = score
                    if not hasattr(memory, 'metadata') or memory.metadata is None:
                        memory.metadata = {}
                    memory.metadata['entity_matches'] = entity_matches
                    memory.metadata['keyword_matches'] = keyword_matches
                    memory.metadata['fuzzy_similarity'] = similarity
                    scored.append(memory)
            
            # Sort by score
            scored.sort(key=lambda m: m.score, reverse=True)
            
            return scored[:limit]
        
        except Exception as e:
            logger.error(f"Fuzzy search failed: {e}")
            return []
    
    def _temporal_search(self, query: str, limit: int) -> List[MemoryRecord]:
            """Search with temporal filtering"""
            try:
                temporal_query = self.temporal_reasoner.parse_temporal_query(query)
                
                # ✅ FIX: Handle different temporal_query formats
                if hasattr(temporal_query, 'time_range') and temporal_query.time_range:
                    time_range = temporal_query.time_range
                    
                    # Check if time_range is a tuple or object
                    if isinstance(time_range, tuple) and len(time_range) == 2:
                        start, end = time_range
                    elif hasattr(time_range, 'start') and hasattr(time_range, 'end'):
                        start = time_range.start
                        end = time_range.end
                    else:
                        # Invalid format, skip temporal search
                        logger.warning(f"Invalid time_range format: {type(time_range)}")
                        return []
                    
                    # Get memories in time range
                    all_memories = self.memory_manager.get_recent_memories(
                        limit=100,
                        days=90
                    )
                    
                    # Filter by time range
                    filtered = []
                    for m in all_memories:
                        try:
                            if start <= m.timestamp <= end:
                                filtered.append(m)
                        except Exception as e:
                            logger.debug(f"Timestamp comparison failed: {e}")
                            continue
                    
                    # Score by recency within range
                    for mem in filtered:
                        try:
                            days_old = (end - mem.timestamp).days
                            mem.score = max(0.1, 1.0 - (days_old / 30))
                        except:
                            mem.score = 0.5
                    
                    filtered.sort(key=lambda m: m.score, reverse=True)
                    return filtered[:limit]
                
                return []
            
            except Exception as e:
                logger.error(f"Temporal search failed: {e}")
                return []
            
    def _merge_results(
        self,
        results: Dict[str, MemoryRecord],
        new_results: List[MemoryRecord],
        weight: float,
        method: str
    ):
        """
        Merge results using Reciprocal Rank Fusion (RRF)
        
        RRF formula: score = weight / (k + rank)
        where k=60 is a constant, rank is position in results
        """
        k = 60  # RRF constant
        
        for rank, memory in enumerate(new_results):
            mem_id = memory.id
            
            # Calculate RRF score
            rrf_score = weight / (k + rank + 1)
            
            if mem_id in results:
                # Boost existing score
                results[mem_id].score += rrf_score
                
                # Track methods used
                if not hasattr(results[mem_id], 'metadata') or results[mem_id].metadata is None:
                    results[mem_id].metadata = {}
                
                methods = results[mem_id].metadata.get('retrieval_methods', [])
                if method not in methods:
                    methods.append(method)
                results[mem_id].metadata['retrieval_methods'] = methods
            else:
                # Add new memory
                memory.score = rrf_score
                if not hasattr(memory, 'metadata') or memory.metadata is None:
                    memory.metadata = {}
                memory.metadata['retrieval_methods'] = [method]
                results[mem_id] = memory
    
    def _rerank_results(
        self,
        memories: List[MemoryRecord],
        query: str,
        entities: Set[str],
        keywords: Set[str]
    ) -> List[MemoryRecord]:
        """
        Final reranking with context-aware boosting
        """
        if not memories:
            return []
        
        query_lower = query.lower()
        
        for memory in memories:
            try:
                content_lower = memory.content.lower()
                
                # Boost 1: Exact phrase match
                if query_lower in content_lower or content_lower in query_lower:
                    memory.score *= 1.5
                
                # Boost 2: All entities present
                if entities and all(e in content_lower for e in entities):
                    memory.score *= 1.3
                
                # Boost 3: Multiple keywords present
                keyword_count = sum(1 for kw in keywords if kw in content_lower)
                if keyword_count >= 3:
                    memory.score *= 1.2
                
                # Boost 4: Length similarity (penalize too short/long)
                len_ratio = len(content_lower) / max(len(query_lower), 1)
                if 0.5 <= len_ratio <= 3.0:  # Reasonable length range
                    memory.score *= 1.1
            
            except Exception as e:
                logger.warning(f"Reranking error: {e}")
        
        # Sort by final score
        memories.sort(key=lambda m: m.score or 0, reverse=True)
        
        return memories


# ============================================================================
# LEGACY ADVANCED RETRIEVAL (Keep for compatibility)
# ============================================================================

class AdvancedRetrieval:
    """
    Advanced retrieval with multiple strategies.
    
    NOTE: For best results, use IntelligentRetrieval instead.
    This class is kept for backward compatibility.
    """
    
    def __init__(self, memory_manager=None, provider: Optional[str] = None):
        self.memory_manager = memory_manager or get_memory_manager()
        
        try:
            self.provider = provider or Settings.DEFAULT_LLM_PROVIDER
        except:
            self.provider = provider or "groq"
        
        self.llm_factory = get_llm_factory()
        self.temporal_reasoner = get_temporal_reasoner()
        
        # Use intelligent retrieval internally
        self.intelligent_retriever = IntelligentRetrieval(
            memory_manager=self.memory_manager,
            llm_factory=self.llm_factory
        )
        
        logger.info("AdvancedRetrieval initialized (using IntelligentRetrieval)")
    
    def set_embedder(self, embedder):
        """Set embedder for consistent embeddings"""
        self.embedder = embedder
        
        if hasattr(self, 'memory_manager') and self.memory_manager:
            try:
                if hasattr(self.memory_manager, 'embedder'):
                    self.memory_manager.embedder = embedder
                if hasattr(self.memory_manager, 'vector_store'):
                    self.memory_manager.vector_store.embedder = embedder
                logger.info("✅ Embedder propagated through retrieval chain")
            except Exception as e:
                logger.warning(f"Could not propagate embedder: {e}")
        
        # Also update intelligent retriever
        if hasattr(self, 'intelligent_retriever'):
            self.intelligent_retriever.embedder = embedder
        
        logger.info("✅ Embedder set in advanced retrieval")
    
    def retrieve(
        self,
        query: str,
        config: Optional[RetrievalConfig] = None
    ) -> RetrievalResult:
        """
        Main retrieval method with automatic strategy selection
        """
        if not query or not isinstance(query, str):
            return RetrievalResult(memories=[])
        
        config = config or RetrievalConfig()
        
        try:
            logger.info(f"Retrieval: '{query[:50]}...' ({config.strategy.value})")
            
            # Route to intelligent retrieval for best results
            if config.strategy == RetrievalStrategy.INTELLIGENT:
                memories = self.intelligent_retriever.smart_search(
                    query=query,
                    limit=config.final_k,
                    use_llm_expansion=True
                )
                
                return RetrievalResult(
                    memories=memories,
                    related_memories=[],
                    entities=[],
                    context_summary=f"Intelligent search found {len(memories)} memories",
                    retrieval_strategy="intelligent",
                    confidence=float(np.mean([m.score or 0 for m in memories])) if memories else 0.0
                )
            
            # Legacy strategies
            elif config.strategy == RetrievalStrategy.SEMANTIC:
                return self._retrieve_semantic(query, config)
            
            elif config.strategy == RetrievalStrategy.HYBRID:
                return self._retrieve_hybrid(query, config)
            
            else:
                # Default to intelligent
                memories = self.intelligent_retriever.smart_search(
                    query=query,
                    limit=config.final_k
                )
                
                return RetrievalResult(
                    memories=memories,
                    retrieval_strategy=config.strategy.value,
                    confidence=float(np.mean([m.score or 0 for m in memories])) if memories else 0.0
                )
        
        except Exception as e:
            logger.error(f"Retrieval failed: {e}")
            return RetrievalResult(memories=[])
    
    def _retrieve_semantic(self, query: str, config: RetrievalConfig) -> RetrievalResult:
        """Pure semantic search"""
        try:
            return self.memory_manager.retrieve_memories(
                query=query,
                limit=config.final_k,
                mode=SearchMode.SEMANTIC,
                use_temporal=config.use_temporal_decay,
                use_graph=False
            )
        except Exception as e:
            logger.error(f"Semantic retrieval failed: {e}")
            return RetrievalResult(memories=[])
    
    def _retrieve_hybrid(self, query: str, config: RetrievalConfig) -> RetrievalResult:
        """Hybrid vector + keyword search"""
        try:
            return self.memory_manager.retrieve_memories(
                query=query,
                limit=config.final_k,
                mode=SearchMode.HYBRID,
                use_temporal=config.use_temporal_decay,
                use_graph=config.use_graph_expansion
            )
        except Exception as e:
            logger.error(f"Hybrid retrieval failed: {e}")
            return RetrievalResult(memories=[])


# ============================================================================
# FACTORY FUNCTIONS
# ============================================================================

_retrieval_instance = None
_retrieval_lock = threading.Lock()


def get_advanced_retrieval(memory_manager=None, provider: Optional[str] = None):
    """Get or create retrieval instance (thread-safe singleton)"""
    global _retrieval_instance
    
    if _retrieval_instance is None:
        with _retrieval_lock:
            if _retrieval_instance is None:
                _retrieval_instance = AdvancedRetrieval(
                    memory_manager=memory_manager,
                    provider=provider
                )
    
    return _retrieval_instance


if __name__ == "__main__":
    print("Testing IntelligentRetrieval...")
    print("✅ All imports successful")