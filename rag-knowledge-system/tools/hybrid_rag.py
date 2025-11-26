# tools/hybrid_rag.py
"""
Production-grade Hybrid RAG combining vector search and knowledge graph.
Uses semantic search for intelligent triple retrieval.
"""
import os
import logging
from typing import Dict, List, Any, Tuple, Optional

from dotenv import load_dotenv

from langchain_core.prompts import PromptTemplate, ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough, RunnableParallel
from langchain_core.documents import Document

# Import your existing modules

# TO THIS:
from tools.vector_store import load_vector_store
from tools.rag_engine import get_llm, format_docs
from tools.graph_store import GraphStoreManager
from tools.semantic_search import SemanticSearchEngine, search_graph_nodes

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

load_dotenv()

# Constants
DEFAULT_TOP_K_DOCS = 4
DEFAULT_TOP_K_TRIPLES = 5
RELEVANCE_THRESHOLD = 0.3  # Lowered for semantic similarity

# Initialize graph manager (singleton pattern)
_graph_manager = None
_semantic_engine = None

def get_graph_manager() -> GraphStoreManager:
    """Get or create graph manager instance."""
    global _graph_manager
    if _graph_manager is None:
        _graph_manager = GraphStoreManager()
    return _graph_manager


def get_semantic_engine() -> Optional[SemanticSearchEngine]:
    """Get or create semantic search engine."""
    global _semantic_engine
    
    if _semantic_engine is None:
        try:
            manager = get_graph_manager()
            if manager.graph.number_of_nodes() > 0:
                _semantic_engine = SemanticSearchEngine(
                    manager.graph,
                    enable_cache=True
                )
                logger.info("✅ Semantic search engine initialized")
            else:
                logger.warning("Graph is empty, semantic search not available")
                return None
        except Exception as e:
            logger.error(f"Failed to initialize semantic search: {e}")
            return None
    
    return _semantic_engine


# ============================================================================
# UTILITY FUNCTIONS
# ============================================================================

def format_triples(triples: List[Tuple[str, str, str]]) -> str:
    """
    Format triples for display.
    
    Args:
        triples: List of (subject, predicate, object) tuples
        
    Returns:
        Formatted string
    """
    if not triples:
        return "No graph knowledge available."
    
    return "\n".join([f"• {s} --{p}--> {o}" for s, p, o in triples])


def find_related_triples_semantic(
    query: str,
    top_k: int = 10,
    expansion_depth: int = 1
) -> List[Tuple[str, str, str]]:
    """
    Find triples using semantic search (intelligent matching).
    
    Args:
        query: Search query
        top_k: Maximum nodes to find
        expansion_depth: How many hops to expand in graph
        
    Returns:
        List of relevant triples
    """
    try:
        semantic_engine = get_semantic_engine()
        
        if semantic_engine is None:
            logger.warning("Semantic engine not available, falling back to keyword search")
            return find_related_triples_keyword(query, top_k)
        
        # Use semantic search with expansion
        results = semantic_engine.search_with_expansion(
            query,
            top_k=top_k,
            expansion_depth=expansion_depth
        )
        
        if not results:
            return []
        
        # Extract triples from matched nodes
        manager = get_graph_manager()
        graph = manager.graph
        triples = []
        
        for result in results:
            node = result.node
            
            # Get outgoing edges
            for _, target, key, data in graph.edges(node, data=True, keys=True):  # ✅
                predicate = data.get('label', 'related_to')
                triple = (node, predicate, target)
                triples.append(triple)
            
            # Get incoming edges (for context)
            for source, _, key, data in graph.in_edges(node, data=True, keys=True):
                predicate = data.get('label', 'related_to')
                triple = (source, predicate, node)
                triples.append(triple)
        
        # Remove duplicates while preserving order
        unique_triples = []
        seen = set()
        for triple in triples:
            if triple not in seen:
                seen.add(triple)
                unique_triples.append(triple)
        
        logger.info(f"Found {len(unique_triples)} triples using semantic search")
        return unique_triples
        
    except Exception as e:
        logger.error(f"Semantic search failed: {e}")
        return find_related_triples_keyword(query, top_k)


def find_related_triples_keyword(query: str, top_k: int = 10) -> List[Tuple[str, str, str]]:
    """
    Find triples using keyword matching (fallback).
    
    Args:
        query: Search query
        top_k: Maximum triples to return
        
    Returns:
        List of relevant triples
    """
    try:
        manager = get_graph_manager()
        graph = manager.graph
        
        if graph.number_of_nodes() == 0:
            logger.warning("Graph is empty")
            return []
        
        # Extract keywords from query
        keywords = query.lower().split()
        
        scored_triples = []
        
        # Get all triples and score them
        for u, v, key, data in graph.edges(data=True, keys=True):
            predicate = data.get('label', 'related_to')
            triple = (u, predicate, v)
            
            # Score based on keyword matches
            triple_text = f"{u} {predicate} {v}".lower()
            score = sum(1 for keyword in keywords if keyword in triple_text)
            
            if score > 0:
                scored_triples.append((triple, score))
        
        # Sort by score and take top K
        scored_triples.sort(key=lambda x: x[1], reverse=True)
        triples = [triple for triple, score in scored_triples[:top_k]]
        
        logger.info(f"Found {len(triples)} triples using keyword search")
        return triples
        
    except Exception as e:
        logger.error(f"Keyword search failed: {e}")
        return []


def score_triple_relevance(
    triples: List[Tuple[str, str, str]],
    query: str,
    threshold: float = RELEVANCE_THRESHOLD
) -> List[Tuple[str, str, str]]:
    """
    Score triples by relevance to query.
    
    Args:
        triples: List of triples to score
        query: User query
        threshold: Minimum relevance score
        
    Returns:
        Top scored triples
    """
    if not triples:
        return []
    
    logger.info(f"Scoring {len(triples)} triples for relevance...")
    
    # Keyword-based scoring
    keywords = set(query.lower().split())
    scored = []
    
    for subject, predicate, obj in triples:
        triple_text = f"{subject} {predicate} {obj}".lower()
        triple_words = set(triple_text.split())
        
        # Calculate Jaccard similarity
        intersection = keywords.intersection(triple_words)
        union = keywords.union(triple_words)
        score = len(intersection) / len(union) if union else 0.0
        
        if score >= threshold:
            scored.append(((subject, predicate, obj), score))
    
    # Sort by score (highest first)
    scored.sort(key=lambda x: x[1], reverse=True)
    
    # Take top results
    top_triples = [triple for triple, score in scored[:DEFAULT_TOP_K_TRIPLES]]
    
    logger.info(f"✅ Selected {len(top_triples)} relevant triples")
    
    return top_triples


# ============================================================================
# MAIN RAG FUNCTIONS
# ============================================================================

def run_hybrid_rag(
    query: str,
    top_k_docs: int = DEFAULT_TOP_K_DOCS,
    top_k_triples: int = DEFAULT_TOP_K_TRIPLES,
    use_semantic_search: bool = True,
    user_profile: Optional[Dict[str, str]] = None
) -> Dict[str, Any]:
    """
    Run hybrid RAG combining vector and graph retrieval.
    
    Args:
        query: User question
        top_k_docs: Number of documents to retrieve
        top_k_triples: Number of triples to retrieve
        use_semantic_search: Whether to use semantic search for triples
        user_profile: Optional user profile for personalization
        
    Returns:
        Dictionary with answer, sources, and triples
    """
    try:
        logger.info(f"🔍 Hybrid Query: {query}")
        
        # === Step 1: Retrieve Vector Results ===
        try:
            vectorstore = load_vector_store()
            
            # Get documents with scores
            docs_with_scores = vectorstore.similarity_search_with_score(query, k=top_k_docs)
            
            # Take top K documents
            top_docs = [doc for doc, score in docs_with_scores]
            
            logger.info(f"✅ Retrieved {len(top_docs)} documents from vector store")
            
        except Exception as e:
            logger.warning(f"Vector retrieval failed: {e}")
            top_docs = []
        
        # === Step 2: Retrieve Graph Triples ===
        try:
            # Use semantic search if enabled and available
            if use_semantic_search:
                raw_triples = find_related_triples_semantic(
                    query,
                    top_k=top_k_triples * 3,  # Get more for filtering
                    expansion_depth=1
                )
            else:
                raw_triples = find_related_triples_keyword(
                    query,
                    top_k=top_k_triples * 3
                )
            
            if raw_triples:
                # Score triples by relevance
                top_triples = score_triple_relevance(
                    raw_triples,
                    query,
                    threshold=RELEVANCE_THRESHOLD
                )[:top_k_triples]
            else:
                top_triples = []
            
            logger.info(f"✅ Retrieved {len(top_triples)} triples from knowledge graph")
            
        except Exception as e:
            logger.warning(f"Graph retrieval failed: {e}")
            top_triples = []
        
        # === Step 3: Format Contexts ===
        doc_context = format_docs(top_docs) if top_docs else "No documents found."
        triple_context = format_triples(top_triples) if top_triples else "No graph knowledge found."
        
        # === Step 4: Build Prompt ===
        if user_profile:
            # Personalized prompt
            tone = user_profile.get("tone", "neutral")
            fmt = user_profile.get("format", "default")
            
            style = ""
            if tone == "casual":
                style += "Use a friendly, conversational tone. "
            elif tone == "technical":
                style += "Use technical language and precision. "
            elif tone == "simple":
                style += "Explain in simple terms. "
            
            if fmt == "bullets":
                style += "Present information as bullet points. "
            elif fmt == "detailed":
                style += "Provide detailed explanations with examples. "
            elif fmt == "concise":
                style += "Be brief and to the point. "
            
            prompt_template = f"""You are a helpful AI assistant. Answer the question using the provided context.

{style}

KNOWLEDGE GRAPH:
{{triples}}

DOCUMENTS:
{{docs}}

Question: {{question}}

Answer:"""
        else:
            # Default prompt
            prompt_template = """You are a helpful AI assistant. Use the following combined context to answer the question accurately.

If the answer cannot be found in the context, say "I don't have enough information to answer that question."

KNOWLEDGE GRAPH:
{triples}

DOCUMENTS:
{docs}

Question: {question}

Answer:"""
        
        prompt = PromptTemplate.from_template(prompt_template)
        
        # === Step 5: Build and Run Chain ===
        llm = get_llm()
        
        chain = (
            RunnableParallel(
                docs=lambda _: doc_context,
                triples=lambda _: triple_context,
                question=RunnablePassthrough()
            )
            | prompt
            | llm
            | StrOutputParser()
        )
        
        # Generate answer
        answer = chain.invoke(query)
        
        logger.info("✅ Hybrid RAG complete")
        
        # Format sources
        formatted_sources = []
        for doc in top_docs:
            if isinstance(doc, Document):
                metadata = doc.metadata
                formatted_sources.append({
                    "filename": metadata.get("source", "Unknown"),
                    "page": metadata.get("page", "N/A"),
                    "snippet": doc.page_content[:150] + "..."
                })
        
        return {
            "answer": answer,
            "sources": formatted_sources,
            "triples": top_triples,
            "num_sources": len(formatted_sources),
            "num_triples": len(top_triples),
            "search_method": "semantic" if use_semantic_search else "keyword"
        }
    
    except Exception as e:
        logger.error(f"❌ Error in hybrid RAG pipeline: {e}")
        raise


# ============================================================================
# ENHANCED PRODUCTION CLASS
# ============================================================================

class HybridRAGEngine:
    """
    Production-grade Hybrid RAG engine with semantic search.
    """
    
    def __init__(
        self,
        top_k_docs: int = DEFAULT_TOP_K_DOCS,
        top_k_triples: int = DEFAULT_TOP_K_TRIPLES,
        relevance_threshold: float = RELEVANCE_THRESHOLD,
        use_semantic_search: bool = True
    ):
        """
        Initialize Hybrid RAG engine.
        
        Args:
            top_k_docs: Number of documents to retrieve
            top_k_triples: Number of triples to retrieve
            relevance_threshold: Minimum relevance score for triples
            use_semantic_search: Whether to use semantic search
        """
        self.top_k_docs = top_k_docs
        self.top_k_triples = top_k_triples
        self.relevance_threshold = relevance_threshold
        self.use_semantic_search = use_semantic_search
        
        logger.info(
            f"HybridRAGEngine initialized "
            f"(semantic_search={'ON' if use_semantic_search else 'OFF'})"
        )
    
    def query(
        self,
        query: str,
        user_profile: Optional[Dict[str, str]] = None
    ) -> Dict[str, Any]:
        """
        Execute hybrid RAG query.
        
        Args:
            query: User question
            user_profile: Optional user profile
            
        Returns:
            Dictionary with answer and sources
        """
        return run_hybrid_rag(
            query,
            top_k_docs=self.top_k_docs,
            top_k_triples=self.top_k_triples,
            use_semantic_search=self.use_semantic_search,
            user_profile=user_profile
        )


# ============================================================================
# EXAMPLE USAGE
# ============================================================================

if __name__ == "__main__":
    print("\n=== Testing Hybrid RAG with Semantic Search ===\n")
    
    # Method 1: Basic query with semantic search
    print("Method 1: Semantic Search (Default)")
    try:
        result = run_hybrid_rag("What is attention mechanism?", use_semantic_search=True)
        print(f"Answer: {result['answer'][:200]}...")
        print(f"Sources: {result['num_sources']} docs, {result['num_triples']} triples")
        print(f"Search method: {result['search_method']}\n")
    except Exception as e:
        print(f"Error: {e}\n")
    
    # Method 2: Keyword-only search
    print("Method 2: Keyword Search")
    try:
        result = run_hybrid_rag("Explain transformers", use_semantic_search=False)
        print(f"Answer: {result['answer'][:200]}...")
        print(f"Search method: {result['search_method']}\n")
    except Exception as e:
        print(f"Error: {e}\n")
    
    # Method 3: With user profile
    print("Method 3: With User Profile")
    custom_profile = {
        "tone": "technical",
        "format": "bullets"
    }
    
    try:
        result = run_hybrid_rag(
            "What are neural networks?",
            user_profile=custom_profile
        )
        print(f"Answer: {result['answer'][:200]}...")
        print(f"Triples: {result['num_triples']}\n")
    except Exception as e:
        print(f"Error: {e}\n")
    
    # Method 4: Using class
    print("Method 4: HybridRAGEngine Class")
    engine = HybridRAGEngine(
        top_k_docs=5,
        top_k_triples=3,
        use_semantic_search=True
    )
    
    try:
        result = engine.query("Explain deep learning")
        print(f"Answer: {result['answer'][:200]}...")
        print(f"Retrieved: {result['num_sources']} sources, {result['num_triples']} triples")
    except Exception as e:
        print(f"Error: {e}")