# tests/test_integration.py
"""
Integration tests to verify all modules work together.
"""
import sys
from pathlib import Path

# Add tools to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from tools import (
    DocumentProcessor,
    VectorStoreManager,
    GraphStoreManager,
    extract_triples_bulk,
    SemanticSearchEngine,
    run_hybrid_rag,
    HybridRAGEngine
)

def test_document_to_graph_pipeline():
    """Test: Documents → Chunks → Triples → Graph"""
    print("\n=== Test 1: Document to Graph Pipeline ===")
    
    # 1. Process documents
    processor = DocumentProcessor()
    chunks, stats = processor.process_folder("data/uploads")
    print(f"✅ Processed {stats.total_chunks} chunks")
    
    # 2. Extract triples
    triples = extract_triples_bulk(chunks[:5])  # Test with first 5
    print(f"✅ Extracted {len(triples)} triples")
    
    # 3. Store in graph
    graph_manager = GraphStoreManager()
    result = graph_manager.merge_triples(triples)
    print(f"✅ Added {result.edges_added} edges to graph")
    
    return result.edges_added > 0


def test_vector_store_integration():
    """Test: Documents → Vector Store"""
    print("\n=== Test 2: Vector Store Integration ===")
    
    processor = DocumentProcessor()
    chunks, _ = processor.process_folder("data/uploads")
    
    vector_manager = VectorStoreManager()
    count = vector_manager.add_documents(chunks[:10])
    print(f"✅ Added {count} documents to vector store")
    
    # Test search
    results = vector_manager.search("attention mechanism", k=3)
    print(f"✅ Search returned {len(results)} results")
    
    return count > 0


def test_semantic_search():
    """Test: Graph → Semantic Search"""
    print("\n=== Test 3: Semantic Search ===")
    
    graph_manager = GraphStoreManager()
    if graph_manager.graph.number_of_nodes() == 0:
        print("⚠️ Graph is empty, skipping semantic search test")
        return True
    
    engine = SemanticSearchEngine(graph_manager.graph)
    results = engine.search("neural networks", top_k=3)
    print(f"✅ Found {len(results)} semantic matches")
    
    return True


def test_hybrid_rag():
    """Test: Hybrid RAG (Vector + Graph)"""
    print("\n=== Test 4: Hybrid RAG ===")
    
    try:
        result = run_hybrid_rag(
            query="What is attention mechanism?",
            top_k_docs=3,
            top_k_triples=3
        )
        print(f"✅ Hybrid RAG returned answer ({len(result['answer'])} chars)")
        print(f"   Sources: {result['num_sources']} docs, {result['num_triples']} triples")
        return True
    except Exception as e:
        print(f"⚠️ Hybrid RAG test failed: {e}")
        return False


def test_hybrid_rag_engine():
    """Test: HybridRAGEngine class"""
    print("\n=== Test 5: HybridRAGEngine Class ===")
    
    try:
        engine = HybridRAGEngine(
            top_k_docs=3,
            top_k_triples=3,
            use_semantic_search=True
        )
        
        result = engine.query("Explain transformers")
        print(f"✅ Engine query successful")
        print(f"   Answer length: {len(result['answer'])} chars")
        return True
    except Exception as e:
        print(f"⚠️ Engine test failed: {e}")
        return False


if __name__ == "__main__":
    print("\n" + "="*60)
    print("🧪 INTEGRATION TESTS")
    print("="*60)
    
    tests = [
        test_document_to_graph_pipeline,
        test_vector_store_integration,
        test_semantic_search,
        test_hybrid_rag,
        test_hybrid_rag_engine
    ]
    
    results = []
    for test in tests:
        try:
            success = test()
            results.append(success)
        except Exception as e:
            print(f"❌ Test failed with exception: {e}")
            results.append(False)
    
    print("\n" + "="*60)
    print(f"📊 RESULTS: {sum(results)}/{len(results)} tests passed")
    print("="*60)