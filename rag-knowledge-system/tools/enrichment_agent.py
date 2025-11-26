# tools/enrichment_agent.py
"""
Production-grade knowledge graph enrichment agent.
Suggests new triples from document content using LLM.
Fully backward compatible with existing code.
"""
import re
import logging
from typing import List, Tuple, Optional

from langchain_core.documents import Document
from langchain_core.prompts import PromptTemplate, ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableParallel, RunnablePassthrough

# Import your existing modules
# To:
from tools.rag_engine import get_llm
# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Type alias
Triple = Tuple[str, str, str]

# Constants
DEFAULT_MAX_CHUNKS = 3
MAX_CHUNK_LENGTH = 2000


# ============================================================================
# BACKWARD-COMPATIBLE FUNCTIONS (Your original interface)
# ============================================================================

def parse_triples_from_text(text: str) -> List[Triple]:
    """
    Extract (subject, predicate, object) triples from LLM output (backward compatible).
    
    Args:
        text: Raw LLM output containing triples
        
    Returns:
        List of parsed triples
    """
    if not text or not text.strip():
        return []
    
    # Enhanced regex patterns for robustness
    patterns = [
        # Standard: (subject, predicate, object)
        r'\(\s*([^,()]+?)\s*,\s*([^,()]+?)\s*,\s*([^,()]+?)\s*\)',
        # With quotes: ("subject", "predicate", "object")
        r'\(\s*"([^"]+)"\s*,\s*"([^"]+)"\s*,\s*"([^"]+)"\s*\)',
        # Mixed quotes
        r'\(\s*([^,"()]+?)\s*,\s*"?([^,"()]+?)"?\s*,\s*([^,"()]+?)\s*\)'
    ]
    
    all_matches = []
    for pattern in patterns:
        matches = re.findall(pattern, text)
        all_matches.extend(matches)
    
    # Clean and validate triples
    valid_triples = []
    seen = set()
    
    for match in all_matches:
        # Clean each element
        triple = tuple(element.strip().strip('"\'') for element in match)
        
        # Basic validation
        if len(triple) == 3 and all(element for element in triple):
            subject, predicate, obj = triple
            
            # Skip if too short or too long
            if all(2 <= len(e) <= 100 for e in triple):
                # Normalize for deduplication
                normalized = tuple(e.lower() for e in triple)
                
                if normalized not in seen:
                    seen.add(normalized)
                    # Normalize predicate
                    predicate = predicate.lower().replace(" ", "_")
                    valid_triples.append((subject, predicate, obj))
    
    logger.debug(f"Parsed {len(valid_triples)} valid triples from text")
    
    return valid_triples


def suggest_new_triples(
    chunks: List[Document],
    max_chunks: int = DEFAULT_MAX_CHUNKS
) -> List[Triple]:
    """
    Use LLM to suggest new knowledge triples from document content (backward compatible).
    
    Args:
        chunks: List of documents/chunks
        max_chunks: Limit number of chunks sent to LLM
        
    Returns:
        List of new triples (subject, predicate, object)
    """
    if not chunks:
        logger.warning("No chunks provided")
        return []
    
    try:
        logger.info(f"Suggesting triples from {min(len(chunks), max_chunks)} chunks...")
        
        # Get LLM
        llm = get_llm()
        
        # Prepare context (limit chunks and length)
        selected_chunks = chunks[:max_chunks]
        context_parts = []
        
        for doc in selected_chunks:
            content = doc.page_content
            # Truncate if too long
            if len(content) > MAX_CHUNK_LENGTH:
                content = content[:MAX_CHUNK_LENGTH] + "..."
            context_parts.append(content)
        
        context_text = "\n\n".join(context_parts)
        
        # Enhanced prompt with examples and constraints
        prompt = ChatPromptTemplate.from_messages([
            ("system", """You are a knowledge graph enrichment expert. Extract factual relationships as triples.

Rules:
1. Format: (subject, predicate, object)
2. Use clear, specific predicates (e.g., "born_in", "works_at", "invented")
3. Keep entities concise (names, not full sentences)
4. Predicates must be lowercase with underscores
5. Extract only explicit facts from the document
6. Extract 5-10 high-quality triples

Examples:
(Albert Einstein, born_in, Germany)
(Python, created_by, Guido van Rossum)
(Tesla, founded, 2003)
(Relativity, is_a, Physics Theory)"""),
            ("user", """Extract knowledge triples from this document:

---
{context}
---

Output 5-10 triples in format: (subject, predicate, object)
Each triple on a new line.""")
        ])
        
        # Build chain
        chain = (
            RunnableParallel(context=RunnablePassthrough())
            | prompt
            | llm
            | StrOutputParser()
        )
        
        # Invoke chain
        output_text = chain.invoke(context_text)
        
        # Parse triples
        triples = parse_triples_from_text(output_text)
        
        logger.info(f"✅ LLM suggested {len(triples)} triples")
        
        return triples
    
    except Exception as e:
        logger.error(f"Failed to suggest triples: {e}")
        return []


# ============================================================================
# ENHANCED PRODUCTION FUNCTIONS (Optional)
# ============================================================================

def suggest_triples_with_validation(
    chunks: List[Document],
    max_chunks: int = DEFAULT_MAX_CHUNKS,
    min_quality_score: float = 0.6
) -> List[Triple]:
    """
    Suggest triples with quality validation.
    
    Args:
        chunks: Document chunks
        max_chunks: Maximum chunks to process
        min_quality_score: Minimum quality threshold
        
    Returns:
        High-quality triples
    """
    # Get candidate triples
    triples = suggest_new_triples(chunks, max_chunks)
    
    if not triples:
        return []
    
    # Simple quality scoring based on patterns
    scored_triples = []
    
    for subject, predicate, obj in triples:
        score = 1.0
        
        # Penalize very short elements
        if len(subject) < 3 or len(obj) < 3:
            score *= 0.7
        
        # Reward specific predicates
        good_predicates = [
            'is_a', 'located_in', 'born_in', 'works_at',
            'created_by', 'invented', 'discovered', 'founded'
        ]
        if predicate in good_predicates:
            score *= 1.2
        
        # Penalize vague predicates
        vague_predicates = ['related_to', 'has', 'is']
        if predicate in vague_predicates:
            score *= 0.6
        
        # Cap score at 1.0
        score = min(score, 1.0)
        
        if score >= min_quality_score:
            scored_triples.append((subject, predicate, obj))
    
    logger.info(f"Quality filter: {len(scored_triples)}/{len(triples)} triples passed")
    
    return scored_triples


def enrich_graph_from_chunks(
    chunks: List[Document],
    graph,
    max_chunks: int = DEFAULT_MAX_CHUNKS
) -> int:
    """
    Enrich graph with new triples from chunks.
    
    Args:
        chunks: Document chunks
        graph: NetworkX graph to enrich
        max_chunks: Maximum chunks to process
        
    Returns:
        Number of triples added
    """
    # Suggest triples
    triples = suggest_new_triples(chunks, max_chunks)
    
    if not triples:
        return 0
    
    # Add to graph
    added = 0
    
    for subject, predicate, obj in triples:
        # Check if edge already exists
        if not graph.has_edge(subject, obj):
            graph.add_edge(
                subject,
                obj,
                label=predicate,
                weight=1.0,
                enriched=True
            )
            added += 1
    
    logger.info(f"Added {added} new triples to graph")
    
    return added


# ============================================================================
# PRODUCTION CLASS (Optional)
# ============================================================================

class EnrichmentAgent:
    """
    Production-grade enrichment agent.
    Optional - use suggest_new_triples() for backward compatibility.
    """
    
    def __init__(
        self,
        max_chunks: int = DEFAULT_MAX_CHUNKS,
        max_chunk_length: int = MAX_CHUNK_LENGTH,
        quality_threshold: float = 0.6
    ):
        """
        Initialize enrichment agent.
        
        Args:
            max_chunks: Maximum chunks per enrichment
            max_chunk_length: Maximum length per chunk
            quality_threshold: Minimum quality score
        """
        self.max_chunks = max_chunks
        self.max_chunk_length = max_chunk_length
        self.quality_threshold = quality_threshold
        
        logger.info("EnrichmentAgent initialized")
    
    def suggest_triples(self, chunks: List[Document]) -> List[Triple]:
        """Suggest triples from chunks."""
        return suggest_triples_with_validation(
            chunks,
            max_chunks=self.max_chunks,
            min_quality_score=self.quality_threshold
        )
    
    def enrich_graph(self, chunks: List[Document], graph) -> int:
        """Enrich graph with new triples."""
        return enrich_graph_from_chunks(
            chunks,
            graph,
            max_chunks=self.max_chunks
        )


# ============================================================================
# EXAMPLE USAGE
# ============================================================================

if __name__ == "__main__":
    # Sample documents
    sample_chunks = [
        Document(
            page_content="Albert Einstein was born in Germany in 1879. "
                       "He developed the theory of relativity and won the Nobel Prize in Physics."
        ),
        Document(
            page_content="Python is a high-level programming language created by Guido van Rossum. "
                       "It was first released in 1991."
        )
    ]
    
    # Method 1: Using backward-compatible function
    print("\n=== Method 1: Backward-Compatible Function ===")
    triples = suggest_new_triples(sample_chunks, max_chunks=2)
    print(f"Suggested {len(triples)} triples:")
    for s, p, o in triples:
        print(f"  ({s}, {p}, {o})")
    
    # Method 2: With quality validation
    print("\n=== Method 2: With Quality Validation ===")
    quality_triples = suggest_triples_with_validation(
        sample_chunks,
        max_chunks=2,
        min_quality_score=0.7
    )
    print(f"High-quality triples: {len(quality_triples)}")
    for s, p, o in quality_triples:
        print(f"  ({s}, {p}, {o})")
    
    # Method 3: Using class (advanced)
    print("\n=== Method 3: EnrichmentAgent Class ===")
    agent = EnrichmentAgent(max_chunks=2, quality_threshold=0.6)
    triples = agent.suggest_triples(sample_chunks)
    print(f"Agent suggested {len(triples)} triples")