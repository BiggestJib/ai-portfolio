import pytest
from tools.rag_engine import run_rag_pipeline

def test_rag_pipeline_basic():
    """Test that RAG pipeline runs and returns expected keys."""
    query = "What is embedding in machine learning?"
    
    try:
        result = run_rag_pipeline(query, k=2)
        
        # Check that the result is a dict
        assert isinstance(result, dict), "Result should be a dictionary"
        
        # Check required keys
        assert "answer" in result, "Missing 'answer' key in result"
        assert "sources" in result, "Missing 'sources' key in result"
        assert "num_sources" in result, "Missing 'num_sources' key in result"
        
        # Validate types
        assert isinstance(result["answer"], str), "Answer should be a string"
        assert isinstance(result["sources"], list), "Sources should be a list"
        assert isinstance(result["num_sources"], int), "num_sources should be an integer"
        
        print("\n✅ Test passed successfully.")
        print("Answer:", result["answer"][:200], "...")
        print("Number of sources:", result["num_sources"])
    
    except Exception as e:
        pytest.fail(f"❌ RAG pipeline failed with error: {e}")
if __name__ == "__main__":
    test_rag_pipeline_basic()
