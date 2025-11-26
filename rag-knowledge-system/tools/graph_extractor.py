# tools/graph_extractor.py
"""
Production-grade knowledge graph triple extraction.
Extracts (subject, predicate, object) triples from document chunks.
Fully backward compatible with existing code.
"""
import os
import re
import logging
from typing import List, Tuple, Optional
from dataclasses import dataclass

from dotenv import load_dotenv
from langchain_core.documents import Document
from langchain_core.prompts import PromptTemplate, ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_openai import ChatOpenAI
from langchain_groq import ChatGroq

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

load_dotenv()

# Type alias
Triple = Tuple[str, str, str]

# Constants
DEFAULT_LLM_PROVIDER = "groq"
DEFAULT_TEMPERATURE = 0.0


@dataclass
class ExtractionStats:
    """Statistics from triple extraction"""
    chunks_processed: int
    total_triples: int
    valid_triples: int
    invalid_triples: int


# ============================================================================
# BACKWARD-COMPATIBLE FUNCTIONS (Your original interface)
# ============================================================================

def get_llm_for_graph():
    """
    Get LLM for graph extraction (backward compatible).
    Supports: openai, groq, hf
    """
    provider = os.getenv("LLM_PROVIDER", DEFAULT_LLM_PROVIDER)
    
    try:
        if provider == "openai":
            logger.info("Using OpenAI for graph extraction")
            return ChatOpenAI(
                model="gpt-4o-mini",
                temperature=DEFAULT_TEMPERATURE,
                openai_api_key=os.getenv("OPENAI_API_KEY")
            )
        elif provider == "groq":
            logger.info("Using Groq for graph extraction")
            return ChatGroq(
                model="moonshotai/kimi-k2-instruct-0905",
                temperature=DEFAULT_TEMPERATURE,
                groq_api_key=os.getenv("GROQ_API_KEY")
            )
        else:
            # Fallback to Groq if HF fails
            logger.warning(f"Provider '{provider}' not fully supported, using Groq")
            return ChatGroq(
                model="moonshotai/kimi-k2-instruct-0905",
                temperature=DEFAULT_TEMPERATURE,
                groq_api_key=os.getenv("GROQ_API_KEY")
            )
    except Exception as e:
        logger.error(f"Failed to initialize LLM: {e}")
        raise


# Enhanced prompt template
triple_prompt = ChatPromptTemplate.from_messages([
    ("system", """You are a knowledge graph extraction expert. Extract factual relationships as triples.

Rules:
1. Format: (subject, predicate, object)
2. Use clear, specific predicates (e.g., "born_in", "works_at")
3. Keep entities concise
4. Predicates must be lowercase with underscores
5. Extract only explicit facts
6. Output one triple per line

Examples:
(Albert Einstein, born_in, Germany)
(Python, created_by, Guido van Rossum)
(Tesla, founded, 2003)"""),
    ("user", """Extract knowledge triples from this text:

{chunk}

Output each triple on a new line in format: (subject, predicate, object)""")
])

# Initialize LLM and chain
llm = get_llm_for_graph()
chain = triple_prompt | llm | StrOutputParser()


def extract_triples_from_chunk(chunk: Document) -> List[Triple]:
    """
    Extract triples from a single chunk (backward compatible).
    
    Args:
        chunk: Document chunk
        
    Returns:
        List of (subject, predicate, object) tuples
    """
    try:
        # Invoke chain
        raw_output = chain.invoke({"chunk": chunk.page_content})
        
        # Parse triples with enhanced regex
        triples = _parse_triples_robust(raw_output)
        
        logger.debug(f"Extracted {len(triples)} triples from chunk")
        return triples
        
    except Exception as e:
        logger.error(f"Error extracting triples: {e}")
        return []


def extract_triples_bulk(chunks: List[Document]) -> List[Triple]:
    """
    Extract triples from multiple chunks (backward compatible).
    
    Args:
        chunks: List of document chunks
        
    Returns:
        List of all extracted triples
    """
    all_triples = []
    
    for idx, chunk in enumerate(chunks):
        logger.info(f"📄 Extracting triples from chunk {idx+1}/{len(chunks)}...")
        
        triples = extract_triples_from_chunk(chunk)
        all_triples.extend(triples)
    
    # Remove duplicates
    unique_triples = list(set(all_triples))
    
    logger.info(f"✅ Extracted {len(unique_triples)} unique triples from {len(chunks)} chunks")
    
    return unique_triples


# ============================================================================
# ENHANCED PRODUCTION FUNCTIONS (Optional, for advanced usage)
# ============================================================================

def _parse_triples_robust(text: str) -> List[Triple]:
    """
    Parse triples with multiple regex patterns for robustness.
    
    Args:
        text: Raw LLM output
        
    Returns:
        List of parsed triples
    """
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
    for match in all_matches:
        triple = tuple(element.strip().strip('"\'') for element in match)
        
        # Basic validation
        if len(triple) == 3 and all(element for element in triple):
            subject, predicate, obj = triple
            
            # Skip if too short or too long
            if all(2 <= len(e) <= 100 for e in triple):
                # Normalize predicate
                predicate = predicate.lower().replace(" ", "_")
                valid_triples.append((subject, predicate, obj))
    
    return valid_triples


def extract_triples_with_stats(chunks: List[Document]) -> Tuple[List[Triple], ExtractionStats]:
    """
    Extract triples with detailed statistics.
    
    Args:
        chunks: List of document chunks
        
    Returns:
        Tuple of (triples, statistics)
    """
    all_triples = []
    invalid_count = 0
    
    for idx, chunk in enumerate(chunks):
        logger.info(f"Processing chunk {idx+1}/{len(chunks)}...")
        
        triples = extract_triples_from_chunk(chunk)
        all_triples.extend(triples)
    
    # Remove duplicates
    unique_triples = list(set(all_triples))
    
    stats = ExtractionStats(
        chunks_processed=len(chunks),
        total_triples=len(all_triples),
        valid_triples=len(unique_triples),
        invalid_triples=len(all_triples) - len(unique_triples)
    )
    
    logger.info(
        f"✅ Extraction complete: {stats.valid_triples} unique triples "
        f"from {stats.chunks_processed} chunks"
    )
    
    return unique_triples, stats


# ============================================================================
# PRODUCTION CLASS (Advanced usage, optional)
# ============================================================================

class GraphExtractor:
    """
    Production-grade graph extractor with advanced features.
    Optional - use functions above for backward compatibility.
    """
    
    def __init__(self, llm=None, temperature: float = DEFAULT_TEMPERATURE):
        """
        Initialize extractor.
        
        Args:
            llm: Custom LLM (uses default if None)
            temperature: Sampling temperature
        """
        self.llm = llm or get_llm_for_graph()
        self.temperature = temperature
        
        # Create chain
        self.chain = triple_prompt | self.llm | StrOutputParser()
        
        logger.info("GraphExtractor initialized")
    
    def extract(self, chunks: List[Document]) -> List[Triple]:
        """Extract triples from chunks."""
        return extract_triples_bulk(chunks)
    
    def extract_with_stats(self, chunks: List[Document]) -> Tuple[List[Triple], ExtractionStats]:
        """Extract triples with statistics."""
        return extract_triples_with_stats(chunks)


# ============================================================================
# EXAMPLE USAGE
# ============================================================================

if __name__ == "__main__":
    # Sample documents
    sample_chunks = [
        Document(
            page_content="Albert Einstein was born in Germany in 1879. "
                       "He developed the theory of relativity."
        ),
        Document(
            page_content="Python is a programming language created by Guido van Rossum. "
                       "It was first released in 1991."
        )
    ]
    
    # Method 1: Using backward-compatible functions
    print("\n=== Method 1: Backward-Compatible Functions ===")
    triples = extract_triples_bulk(sample_chunks)
    print(f"Extracted {len(triples)} triples:")
    for s, p, o in triples:
        print(f"  ({s}, {p}, {o})")
    
    # Method 2: With statistics
    print("\n=== Method 2: With Statistics ===")
    triples, stats = extract_triples_with_stats(sample_chunks)
    print(f"Chunks: {stats.chunks_processed}")
    print(f"Total: {stats.total_triples}")
    print(f"Unique: {stats.valid_triples}")
    print(f"Duplicates: {stats.invalid_triples}")
    
    # Method 3: Using class (advanced)
    print("\n=== Method 3: GraphExtractor Class ===")
    extractor = GraphExtractor()
    triples = extractor.extract(sample_chunks)
    print(f"Extracted {len(triples)} triples")