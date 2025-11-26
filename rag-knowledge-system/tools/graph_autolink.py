# tools/graph_autolink.py
"""
Production-grade graph auto-linking with semantic similarity.
Discovers and creates relationships between graph nodes.
Fully backward compatible with existing code.
"""
import os
import logging
from typing import List, Tuple, Dict, Optional
from dataclasses import dataclass
import itertools

import numpy as np
from dotenv import load_dotenv
import networkx as nx
from sklearn.metrics.pairwise import cosine_similarity

from langchain_openai import OpenAIEmbeddings
from langchain_huggingface import HuggingFaceEmbeddings

# Import from your graph_store module
# To:
from tools.graph_store import load_graph, save_graph
# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

load_dotenv()

# Constants
DEFAULT_EMBED_MODEL = "hf"
DEFAULT_SIMILARITY_THRESHOLD = 0.85
MAX_NODES_FOR_LINKING = 1000


@dataclass
class LinkingResult:
    """Result from auto-linking operation"""
    new_links: int
    total_candidates: int
    skipped_existing: int
    avg_similarity: float
    nodes_processed: int


# ============================================================================
# BACKWARD-COMPATIBLE FUNCTIONS (Your original interface)
# ============================================================================

def get_embedding_model():
    """
    Get embedding model (backward compatible).
    Supports: openai, hf
    """
    model_type = os.getenv("EMBEDDING_MODEL", DEFAULT_EMBED_MODEL)
    
    try:
        if model_type == "openai":
            logger.info("Using OpenAI embeddings for auto-linking")
            return OpenAIEmbeddings(
                model="text-embedding-3-small",
                openai_api_key=os.getenv("OPENAI_API_KEY")
            )
        else:
            logger.info("Using HuggingFace embeddings for auto-linking")
            return HuggingFaceEmbeddings(
                model_name="sentence-transformers/all-MiniLM-L6-v2",
                model_kwargs={'device': 'cpu'},
                encode_kwargs={'normalize_embeddings': True}
            )
    except Exception as e:
        logger.error(f"Failed to initialize embedding model: {e}")
        raise


def embed_nodes(graph: nx.Graph) -> Tuple[List[str], List[List[float]]]:
    """
    Create embeddings for all graph nodes (backward compatible).
    
    Args:
        graph: NetworkX graph
        
    Returns:
        Tuple of (node_names, embeddings)
    """
    node_names = list(graph.nodes())
    
    if not node_names:
        logger.warning("Graph has no nodes")
        return [], []
    
    embedder = get_embedding_model()
    
    logger.info(f"Embedding {len(node_names)} nodes...")
    embeddings = embedder.embed_documents(node_names)
    
    return node_names, embeddings


def find_related_pairs(
    names: List[str],
    vectors: List[List[float]],
    threshold: float
) -> List[Tuple[str, str, float]]:
    """
    Find pairs of similar nodes (backward compatible).
    
    Args:
        names: List of node names
        vectors: List of embedding vectors
        threshold: Minimum similarity score
        
    Returns:
        List of (node1, node2, similarity) tuples
    """
    if not names or not vectors:
        return []
    
    related = []
    
    # Convert to numpy for efficiency
    vectors_array = np.array(vectors)
    
    # Compute similarity matrix (more efficient than loop)
    similarity_matrix = cosine_similarity(vectors_array)
    
    # Extract pairs above threshold
    for i, j in itertools.combinations(range(len(names)), 2):
        sim = float(similarity_matrix[i][j])
        
        if sim >= threshold:
            related.append((names[i], names[j], sim))
    
    logger.info(f"Found {len(related)} node pairs above threshold {threshold}")
    
    return related


def add_similarity_links(graph: Optional[nx.Graph] = None) -> int:
    """
    Add similarity-based links to graph (backward compatible).
    
    Args:
        graph: Optional graph (loads from store if None)
        
    Returns:
        Number of links added
    """
    # Load graph if not provided
    if graph is None:
        graph = load_graph()
    
    # Validate graph size
    num_nodes = graph.number_of_nodes()
    if num_nodes == 0:
        logger.warning("Graph has no nodes")
        return 0
    
    if num_nodes > MAX_NODES_FOR_LINKING:
        logger.warning(
            f"Graph too large ({num_nodes} nodes, max {MAX_NODES_FOR_LINKING}). "
            "Consider using GraphAutoLinker class for large graphs."
        )
        return 0
    
    # Get threshold
    threshold = float(os.getenv("NODE_SIM_THRESHOLD", DEFAULT_SIMILARITY_THRESHOLD))
    
    logger.info(f"🔍 Finding related node pairs (threshold = {threshold})...")
    
    try:
        # Embed nodes
        node_names, node_vectors = embed_nodes(graph)
        
        if not node_names:
            logger.warning("No nodes to link")
            return 0
        
        # Find related pairs
        related_pairs = find_related_pairs(node_names, node_vectors, threshold)
        
        if not related_pairs:
            logger.info("⚠️ No new links found.")
            return 0
        
        # Add edges
        added = 0
        for node1, node2, score in related_pairs:
            if not graph.has_edge(node1, node2):
                graph.add_edge(
                    node1,
                    node2,
                    label="related_to",
                    weight=round(score, 2),
                    auto_generated=True
                )
                added += 1
        
        # Save graph
        save_graph(graph)
        
        logger.info(f"✅ Added {added} 'related_to' links based on semantic similarity.")
        
        return added
        
    except Exception as e:
        logger.error(f"Auto-linking failed: {e}")
        return 0


# ============================================================================
# ENHANCED PRODUCTION FUNCTIONS (Optional)
# ============================================================================

def add_similarity_links_with_stats(
    graph: Optional[nx.Graph] = None,
    threshold: Optional[float] = None
) -> LinkingResult:
    """
    Add similarity links with detailed statistics.
    
    Args:
        graph: Optional graph (loads if None)
        threshold: Optional threshold (uses env var if None)
        
    Returns:
        LinkingResult with statistics
    """
    # Load graph if not provided
    if graph is None:
        graph = load_graph()
    
    # Get threshold
    if threshold is None:
        threshold = float(os.getenv("NODE_SIM_THRESHOLD", DEFAULT_SIMILARITY_THRESHOLD))
    
    num_nodes = graph.number_of_nodes()
    
    if num_nodes == 0:
        return LinkingResult(
            new_links=0,
            total_candidates=0,
            skipped_existing=0,
            avg_similarity=0.0,
            nodes_processed=0
        )
    
    try:
        # Embed nodes
        node_names, node_vectors = embed_nodes(graph)
        
        # Find related pairs
        related_pairs = find_related_pairs(node_names, node_vectors, threshold)
        
        # Add edges
        added = 0
        skipped = 0
        
        for node1, node2, score in related_pairs:
            if graph.has_edge(node1, node2):
                skipped += 1
            else:
                graph.add_edge(
                    node1,
                    node2,
                    label="related_to",
                    weight=round(score, 2),
                    auto_generated=True
                )
                added += 1
        
        # Calculate average similarity
        avg_sim = np.mean([score for _, _, score in related_pairs]) if related_pairs else 0.0
        
        # Save graph
        if added > 0:
            save_graph(graph)
        
        result = LinkingResult(
            new_links=added,
            total_candidates=len(related_pairs),
            skipped_existing=skipped,
            avg_similarity=float(avg_sim),
            nodes_processed=num_nodes
        )
        
        logger.info(
            f"✅ Auto-linking complete: {added} new links, "
            f"{skipped} existing, avg similarity {avg_sim:.3f}"
        )
        
        return result
        
    except Exception as e:
        logger.error(f"Auto-linking with stats failed: {e}")
        return LinkingResult(
            new_links=0,
            total_candidates=0,
            skipped_existing=0,
            avg_similarity=0.0,
            nodes_processed=num_nodes
        )


# ============================================================================
# PRODUCTION CLASS (Advanced usage, optional)
# ============================================================================

class GraphAutoLinker:
    """
    Production-grade auto-linker with advanced features.
    Optional - use functions above for backward compatibility.
    """
    
    def __init__(
        self,
        embedding_model: str = None,
        similarity_threshold: float = None,
        enable_cache: bool = True
    ):
        """
        Initialize auto-linker.
        
        Args:
            embedding_model: 'openai' or 'hf'
            similarity_threshold: Minimum similarity (0-1)
            enable_cache: Cache node embeddings
        """
        self.embedding_model_type = embedding_model or os.getenv(
            "EMBEDDING_MODEL",
            DEFAULT_EMBED_MODEL
        )
        
        self.similarity_threshold = similarity_threshold or float(
            os.getenv("NODE_SIM_THRESHOLD", DEFAULT_SIMILARITY_THRESHOLD)
        )
        
        self.enable_cache = enable_cache
        self._embedding_cache: Dict[str, np.ndarray] = {}
        
        logger.info(
            f"GraphAutoLinker initialized: threshold={self.similarity_threshold}, "
            f"model={self.embedding_model_type}"
        )
    
    def auto_link_graph(
        self,
        graph: Optional[nx.Graph] = None
    ) -> LinkingResult:
        """
        Auto-link graph nodes.
        
        Args:
            graph: Graph to link (loads if None)
            
        Returns:
            LinkingResult with statistics
        """
        if graph is None:
            graph = load_graph()
        
        return add_similarity_links_with_stats(graph, self.similarity_threshold)
    
    def clear_cache(self):
        """Clear embedding cache."""
        self._embedding_cache.clear()
        logger.info("Cache cleared")


# ============================================================================
# EXAMPLE USAGE
# ============================================================================

if __name__ == "__main__":
    # Method 1: Using backward-compatible function
    print("\n=== Method 1: Backward-Compatible Function ===")
    added = add_similarity_links()
    print(f"Added {added} links")
    
    # Method 2: With statistics
    print("\n=== Method 2: With Statistics ===")
    result = add_similarity_links_with_stats()
    print(f"New links: {result.new_links}")
    print(f"Total candidates: {result.total_candidates}")
    print(f"Skipped existing: {result.skipped_existing}")
    print(f"Avg similarity: {result.avg_similarity:.3f}")
    print(f"Nodes processed: {result.nodes_processed}")
    
    # Method 3: Using class (advanced)
    print("\n=== Method 3: GraphAutoLinker Class ===")
    linker = GraphAutoLinker(
        embedding_model="hf",
        similarity_threshold=0.8
    )
    result = linker.auto_link_graph()
    print(f"Links added: {result.new_links}")