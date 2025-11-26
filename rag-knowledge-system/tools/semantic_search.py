# tools/semantic_search.py
"""
Production-grade semantic search for knowledge graph nodes.
Enables efficient similarity-based retrieval with caching.
"""
import os
import logging
from typing import List, Tuple, Dict, Optional
from dataclasses import dataclass
import pickle
from pathlib import Path

import numpy as np
from dotenv import load_dotenv
from sklearn.metrics.pairwise import cosine_similarity
import networkx as nx

from langchain_openai import OpenAIEmbeddings
from langchain_huggingface import HuggingFaceEmbeddings

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

load_dotenv()

# Constants
DEFAULT_EMBEDDING_MODEL = "hf"
DEFAULT_TOP_K = 5
CACHE_DIR = "data/cache"
EMBEDDINGS_CACHE_FILE = "node_embeddings.pkl"


@dataclass
class SearchResult:
    """Semantic search result with metadata"""
    node: str
    similarity_score: float
    neighbors: List[str]
    node_attributes: Dict


class SemanticSearchEngine:
    """
    Production-grade semantic search for graph nodes.
    
    Features:
    - Embedding caching for performance
    - Batch processing support
    - Multiple similarity metrics
    - Graph-aware results (includes neighbors)
    - Automatic cache invalidation
    """
    
    def __init__(
        self,
        graph: nx.Graph,
        embedding_model: str = None,
        enable_cache: bool = True,
        cache_dir: str = CACHE_DIR
    ):
        """
        Initialize semantic search engine.
        
        Args:
            graph: Knowledge graph to search
            embedding_model: 'openai' or 'hf'
            enable_cache: Whether to cache embeddings
            cache_dir: Directory for cache files
        """
        self.graph = graph
        self.enable_cache = enable_cache
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        
        # Determine embedding model
        self.embedding_model_type = embedding_model or os.getenv(
            "EMBEDDING_MODEL",
            DEFAULT_EMBEDDING_MODEL
        )
        
        # Initialize embedder
        self.embedder = self._initialize_embedder()
        
        # Cache for node embeddings
        self._node_embeddings: Optional[Dict[str, np.ndarray]] = None
        self._node_list: Optional[List[str]] = None
        self._embedding_matrix: Optional[np.ndarray] = None
        
        # Load or create embeddings
        if self.enable_cache:
            self._load_or_create_embeddings()
        
        logger.info(f"SemanticSearchEngine initialized with {len(self.graph.nodes())} nodes")
    
    def _initialize_embedder(self):
        """Initialize embedding model."""
        try:
            if self.embedding_model_type == "openai":
                logger.info("Using OpenAI embeddings for search")
                return OpenAIEmbeddings(
                    model="text-embedding-3-small",
                    openai_api_key=os.getenv("OPENAI_API_KEY")
                )
            else:
                logger.info("Using HuggingFace embeddings for search")
                return HuggingFaceEmbeddings(
                    model_name="sentence-transformers/all-MiniLM-L6-v2",
                    model_kwargs={'device': 'cpu'},
                    encode_kwargs={'normalize_embeddings': True}
                )
        except Exception as e:
            logger.error(f"Failed to initialize embedder: {e}")
            raise
    
    def _get_cache_path(self) -> Path:
        """Get path to embeddings cache file."""
        return self.cache_dir / EMBEDDINGS_CACHE_FILE
    
    def _load_embeddings_from_cache(self) -> bool:
        """
        Load embeddings from cache.
        
        Returns:
            True if loaded successfully
        """
        cache_path = self._get_cache_path()
        
        if not cache_path.exists():
            logger.info("No embedding cache found")
            return False
        
        try:
            with open(cache_path, 'rb') as f:
                cache_data = pickle.load(f)
            
            # Validate cache against current graph
            cached_nodes = set(cache_data['node_list'])
            current_nodes = set(self.graph.nodes())
            
            if cached_nodes != current_nodes:
                logger.warning("Cache invalid: node mismatch")
                return False
            
            self._node_list = cache_data['node_list']
            self._node_embeddings = cache_data['node_embeddings']
            self._embedding_matrix = cache_data['embedding_matrix']
            
            logger.info(f"✅ Loaded embeddings from cache: {len(self._node_list)} nodes")
            return True
            
        except Exception as e:
            logger.error(f"Failed to load cache: {e}")
            return False
    
    def _save_embeddings_to_cache(self):
        """Save embeddings to cache."""
        if not self.enable_cache:
            return
        
        cache_path = self._get_cache_path()
        
        try:
            cache_data = {
                'node_list': self._node_list,
                'node_embeddings': self._node_embeddings,
                'embedding_matrix': self._embedding_matrix
            }
            
            with open(cache_path, 'wb') as f:
                pickle.dump(cache_data, f)
            
            logger.info(f"💾 Saved embeddings to cache")
            
        except Exception as e:
            logger.error(f"Failed to save cache: {e}")
    
    def _create_embeddings(self):
        """Create embeddings for all graph nodes."""
        logger.info("Creating node embeddings...")
        
        # Extract node names
        self._node_list = list(self.graph.nodes())
        
        if not self._node_list:
            logger.warning("Graph has no nodes")
            self._node_embeddings = {}
            self._embedding_matrix = np.array([])
            return
        
        try:
            # Generate embeddings in batch
            logger.info(f"Embedding {len(self._node_list)} nodes...")
            embeddings = self.embedder.embed_documents(self._node_list)
            
            # Store as dict and matrix
            self._node_embeddings = {
                node: np.array(embedding)
                for node, embedding in zip(self._node_list, embeddings)
            }
            
            self._embedding_matrix = np.array(embeddings)
            
            logger.info("✅ Node embeddings created")
            
            # Save to cache
            self._save_embeddings_to_cache()
            
        except Exception as e:
            logger.error(f"Failed to create embeddings: {e}")
            raise
    
    def _load_or_create_embeddings(self):
        """Load from cache or create new embeddings."""
        if self.enable_cache and self._load_embeddings_from_cache():
            return
        
        self._create_embeddings()
    
    def search(
        self,
        query: str,
        top_k: int = DEFAULT_TOP_K,
        score_threshold: Optional[float] = None,
        include_neighbors: bool = True
    ) -> List[SearchResult]:
        """
        Search for similar nodes in the graph.
        
        Args:
            query: Search query
            top_k: Number of results to return
            score_threshold: Minimum similarity score (optional)
            include_neighbors: Whether to include node neighbors
            
        Returns:
            List of SearchResult objects
        """
        if not self._node_list or len(self._node_list) == 0:
            logger.warning("No nodes to search")
            return []
        
        try:
            # Embed query
            query_embedding = np.array(self.embedder.embed_query(query))
            
            # Compute similarities
            similarities = cosine_similarity(
                [query_embedding],
                self._embedding_matrix
            )[0]
            
            # Get top-k indices
            top_indices = np.argsort(similarities)[::-1][:top_k]
            
            # Build results
            results = []
            
            for idx in top_indices:
                node = self._node_list[idx]
                score = float(similarities[idx])
                
                # Apply score threshold
                if score_threshold is not None and score < score_threshold:
                    continue
                
                # Get neighbors if requested
                neighbors = []
                if include_neighbors:
                    neighbors = list(self.graph.neighbors(node))
                
                # Get node attributes
                attributes = dict(self.graph.nodes[node]) if node in self.graph.nodes else {}
                
                result = SearchResult(
                    node=node,
                    similarity_score=score,
                    neighbors=neighbors,
                    node_attributes=attributes
                )
                
                results.append(result)
            
            logger.info(f"Found {len(results)} results for query: '{query[:50]}...'")
            
            return results
            
        except Exception as e:
            logger.error(f"Search failed: {e}")
            return []
    
    def search_with_expansion(
        self,
        query: str,
        top_k: int = DEFAULT_TOP_K,
        expansion_depth: int = 1
    ) -> List[SearchResult]:
        """
        Search with graph expansion (include neighbors of matches).
        
        Args:
            query: Search query
            top_k: Number of initial results
            expansion_depth: How many hops to expand
            
        Returns:
            Expanded list of SearchResult objects
        """
        # Initial search
        initial_results = self.search(query, top_k=top_k)
        
        if expansion_depth == 0:
            return initial_results
        
        # Expand results
        expanded_nodes = set()
        
        for result in initial_results:
            expanded_nodes.add(result.node)
            
            # BFS expansion
            current_level = {result.node}
            for _ in range(expansion_depth):
                next_level = set()
                for node in current_level:
                    neighbors = self.graph.neighbors(node)
                    next_level.update(neighbors)
                expanded_nodes.update(next_level)
                current_level = next_level
        
        # Create results for all expanded nodes
        all_results = []
        for node in expanded_nodes:
            # Get similarity score (compute if not in initial results)
            score = next(
                (r.similarity_score for r in initial_results if r.node == node),
                None
            )
            
            if score is None:
                # Compute score for expanded node
                if node in self._node_embeddings:
                    query_embedding = np.array(self.embedder.embed_query(query))
                    node_embedding = self._node_embeddings[node]
                    score = float(cosine_similarity([query_embedding], [node_embedding])[0][0])
                else:
                    score = 0.0
            
            result = SearchResult(
                node=node,
                similarity_score=score,
                neighbors=list(self.graph.neighbors(node)),
                node_attributes=dict(self.graph.nodes[node]) if node in self.graph.nodes else {}
            )
            all_results.append(result)
        
        # Sort by score
        all_results.sort(key=lambda r: r.similarity_score, reverse=True)
        
        logger.info(f"Expanded to {len(all_results)} nodes")
        
        return all_results
    
    def clear_cache(self):
        """Clear embedding cache."""
        cache_path = self._get_cache_path()
        
        if cache_path.exists():
            cache_path.unlink()
            logger.info("Cache cleared")
        
        self._node_embeddings = None
        self._node_list = None
        self._embedding_matrix = None
    
    def refresh_embeddings(self):
        """Recreate embeddings (useful after graph changes)."""
        logger.info("Refreshing embeddings...")
        self.clear_cache()
        self._create_embeddings()


# Backward-compatible convenience functions
def get_embedding_model():
    """Get embedding model (backward compatible)."""
    model_type = os.getenv("EMBEDDING_MODEL", "hf")
    
    if model_type == "openai":
        return OpenAIEmbeddings(model="text-embedding-3-small")
    else:
        return HuggingFaceEmbeddings(
            model_name="sentence-transformers/all-MiniLM-L6-v2"
        )


def extract_node_text(graph: nx.Graph) -> List[str]:
    """Extract node names (backward compatible)."""
    return list(graph.nodes())


def embed_texts(texts: List[str], embedder) -> List[List[float]]:
    """Embed texts (backward compatible)."""
    return embedder.embed_documents(texts)


def search_graph_nodes(
    query: str,
    graph: nx.Graph = None,
    top_k: int = 5
) -> List[Tuple[str, float]]:
    """
    Search graph nodes (backward compatible).
    
    Args:
        query: Search query
        graph: Knowledge graph (loads from store if None)
        top_k: Number of results
        
    Returns:
        List of (node, score) tuples
    """
    if graph is None:
        from tools.graph_store import GraphStoreManager
        manager = GraphStoreManager()
        graph = manager.graph
    
    engine = SemanticSearchEngine(graph, enable_cache=True)
    results = engine.search(query, top_k=top_k)
    
    return [(r.node, r.similarity_score) for r in results]


# Example usage
if __name__ == "__main__":
    import networkx as nx
    
    # Create sample graph
    sample_graph = nx.Graph()
    sample_graph.add_nodes_from([
        "Machine Learning",
        "Deep Learning",
        "Neural Networks",
        "Python Programming",
        "Data Science",
        "Artificial Intelligence"
    ])
    
    sample_graph.add_edges_from([
        ("Machine Learning", "Deep Learning"),
        ("Deep Learning", "Neural Networks"),
        ("Machine Learning", "Data Science"),
        ("Python Programming", "Data Science")
    ])
    
    # Initialize search engine
    engine = SemanticSearchEngine(sample_graph, enable_cache=True)
    
    # Search
    results = engine.search("neural networks and AI", top_k=3)
    
    print("\n🔍 Search Results:")
    for result in results:
        print(f"  {result.node}: {result.similarity_score:.3f}")
        if result.neighbors:
            print(f"    Neighbors: {', '.join(result.neighbors[:3])}")
    
    # Search with expansion
    expanded = engine.search_with_expansion("deep learning", top_k=2, expansion_depth=1)
    print(f"\n📈 Expanded results: {len(expanded)} nodes")
    for result in expanded[:5]:
        print(f"  {result.node}: {result.similarity_score:.3f}")