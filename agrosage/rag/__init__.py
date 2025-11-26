# rag/__init__.py
"""
RAG System Module - DEPRECATED

⚠️ WARNING: This module is deprecated.
Please use llm.rag_system.DualRAGSystem instead.

This wrapper is maintained only for backward compatibility.
"""

import logging
import warnings
from typing import List, Dict, Any, Optional

# Show deprecation warning
warnings.warn(
    "rag.RAGSystem is deprecated. Use llm.rag_system.DualRAGSystem instead.",
    DeprecationWarning,
    stacklevel=2
)

logger = logging.getLogger(__name__)


# ==================== BACKWARD COMPATIBILITY WRAPPER ====================

class RAGSystem:
    """
    DEPRECATED: Use llm.rag_system.DualRAGSystem instead.
    
    This class is a thin wrapper for backward compatibility.
    It will be removed in version 2.0.
    
    Migration Guide:
        OLD: from rag import RAGSystem
        NEW: from llm.rag_system import DualRAGSystem as RAGSystem
    """
    
    def __init__(self):
        """Initialize RAG system (deprecated)"""
        warnings.warn(
            "RAGSystem is deprecated. Use DualRAGSystem from llm.rag_system",
            DeprecationWarning,
            stacklevel=2
        )
        
        try:
            # Import the actual implementation
            from llm.rag_system import DualRAGSystem
            
            # Delegate to real implementation
            self._rag = DualRAGSystem()
            
            logger.warning(
                "Using deprecated RAGSystem wrapper. "
                "Please migrate to DualRAGSystem."
            )
            
        except ImportError as e:
            logger.error(f"Failed to import DualRAGSystem: {e}")
            raise RuntimeError(
                "DualRAGSystem not available. "
                "Please ensure llm/rag_system.py exists."
            ) from e
    
    def retrieve_crop_info(
        self,
        query: str,
        k: int = 3
    ) -> List[Dict[str, Any]]:
        """
        DEPRECATED: Use DualRAGSystem.retrieve_crop_info instead.
        
        Args:
            query: Search query
            k: Number of results
            
        Returns:
            List of document dicts
        """
        # Delegate to real implementation
        docs = self._rag.retrieve_crop_info(query, k=k)
        
        # Convert to expected format (if needed)
        return [
            {
                'text': doc.page_content,
                'metadata': doc.metadata
            }
            for doc in docs
        ]
    
    def retrieve_animal_info(
        self,
        query: str,
        k: int = 3
    ) -> List[Dict[str, Any]]:
        """
        DEPRECATED: Use DualRAGSystem.retrieve_animal_info instead.
        
        Args:
            query: Search query
            k: Number of results
            
        Returns:
            List of document dicts
        """
        docs = self._rag.retrieve_animal_info(query, k=k)
        
        return [
            {
                'text': doc.page_content,
                'metadata': doc.metadata
            }
            for doc in docs
        ]


# ==================== RECOMMENDED IMPORT ====================

def get_rag_system():
    """
    Get the recommended RAG system.
    
    Returns:
        DualRAGSystem instance
        
    Example:
        from rag import get_rag_system
        
        rag = get_rag_system()
        results = rag.retrieve_crop_info("tomato blight")
    """
    from llm.rag_system import DualRAGSystem
    return DualRAGSystem()


# Export for backward compatibility
__all__ = [
    'RAGSystem',  # Deprecated
    'get_rag_system',  # Recommended
]


# ==================== MODULE-LEVEL WARNING ====================

logger.warning(
    "\n" + "=" * 70 + "\n"
    "⚠️  DEPRECATION WARNING\n"
    "=" * 70 + "\n"
    "The 'rag' package is deprecated.\n"
    "\n"
    "OLD: from rag import RAGSystem\n"
    "NEW: from llm.rag_system import DualRAGSystem\n"
    "\n"
    "The old API will be removed in version 2.0.\n"
    "=" * 70
)