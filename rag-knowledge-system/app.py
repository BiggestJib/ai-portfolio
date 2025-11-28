# app.py
"""
🚀 ULTIMATE RAG KNOWLEDGE SYSTEM WITH KNOWLEDGE GRAPH
Production-grade Streamlit application combining:
- Multi-format document processing (PDF, DOCX, TXT)
- Vector-based semantic search
- Knowledge graph extraction and visualization
- Hybrid RAG (Vector + Graph)
- Semantic graph search
- User profiling and personalization
- Query logging and analytics
"""

import os
import sys
import json
import tempfile
from pathlib import Path
from datetime import datetime
from typing import Dict, List, Any, Optional

import streamlit as st
import pandas as pd
import networkx as nx

# Add tools to path
sys.path.insert(0, str(Path(__file__).parent))

# Import all necessary modules
from tools import (
    # Document Processing
    DocumentProcessor,
    # Vector Store
    VectorStoreManager,
    load_vector_store,
    # Graph Store & Builder
    GraphStoreManager,
    load_graph,
    save_graph,
    merge_triples,
    KnowledgeGraphBuilder,
    # Graph Extraction & Enrichment
    extract_triples_bulk,
    suggest_new_triples,
    # Semantic Search
    SemanticSearchEngine,
    search_graph_nodes,
    # Graph Auto-linking
    add_similarity_links,
    add_similarity_links_with_stats,
    # Visualization
    GraphVisualizer,
    VisualizationConfig,
    # RAG Engines
    run_rag_pipeline,
    multi_doc_chain,
    run_hybrid_rag,
    HybridRAGEngine,
    # User Profile
    UserProfileManager,
    default_profile,
    # Logging
    QueryLogger,
    get_logger,
)

# ============================================================================
# SAFE IMPORTS WITH ERROR HANDLING
# ============================================================================

def safe_import():
    """Safely import all tools with error messages."""
    try:
        from tools.document_processor import DocumentProcessor
        from tools.vector_store import VectorStoreManager, load_vector_store
        from tools.graph_store import GraphStoreManager, load_graph, save_graph
        from tools.graph_builder import KnowledgeGraphBuilder
        from tools.graph_extractor import extract_triples_bulk
        from tools.enrichment_agent import suggest_new_triples
        from tools.semantic_search import SemanticSearchEngine, search_graph_nodes
        from tools.graph_autolink import add_similarity_links, add_similarity_links_with_stats
        from tools.graph_visualizer import GraphVisualizer, VisualizationConfig
        from tools.rag_engine import run_rag_pipeline, multi_doc_chain
        from tools.hybrid_rag import run_hybrid_rag
        from tools.user_profile import UserProfileManager, default_profile
        from tools.logger import QueryLogger, get_logger
        
        return True
    except ImportError as e:
        st.error(f"""
        ❌ **Import Error**: {e}
        
        Please ensure all modules are installed:
        ```bash
        pip install -r requirements.txt
        ```
        """)
        st.stop()
        return False

# Call at start of main()
if not safe_import():
    st.stop()
def get_system_info() -> Dict[str, Any]:
    """Get system information for debugging."""
    import platform
    import sys
    
    return {
        "python_version": sys.version,
        "platform": platform.platform(),
        "streamlit_version": st.__version__,
        "modules_loaded": [
            "DocumentProcessor",
            "VectorStoreManager", 
            "GraphStoreManager",
            "HybridRAGEngine",
            "UserProfileManager"
        ],
        "paths": {
            "upload_dir": str(UPLOAD_DIR),
            "private_dir": str(PRIVATE_UPLOAD_DIR)
        }
    }


# Configure paths
UPLOAD_DIR = "data/uploads"
PRIVATE_UPLOAD_DIR = "data/private_uploads"
Path(UPLOAD_DIR).mkdir(parents=True, exist_ok=True)
Path(PRIVATE_UPLOAD_DIR).mkdir(parents=True, exist_ok=True)

# Page configuration
st.set_page_config(
    page_title="🧠 Ultimate RAG Knowledge System",
    page_icon="🚀",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better UI
st.markdown("""
<style>
    .main-header {
        font-size: 3rem;
        font-weight: 700;
        background: linear-gradient(120deg, #667eea 0%, #764ba2 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        text-align: center;
        padding: 1rem 0;
    }
    .feature-box {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: #fff;
        padding: 1.5rem;
        border-radius: 10px;
        color: white;
        margin: 1rem 0;
    }
    .metric-card {
        background: #f0f2f6;
        padding: 1rem;
        color: #333;
        border-radius: 8px;
        border-left: 4px solid #667eea;
    }
    .success-box {
        background: #d4edda;
        color: #155724;
        border-left: 4px solid #28a745;
        padding: 1rem;
        border-radius: 5px;
        margin: 1rem 0;
    }
    .stButton>button {
        width: 100%;
    }
</style>
""", unsafe_allow_html=True)


# ============================================================================
# SESSION STATE INITIALIZATION
# ============================================================================

def init_session_state():
    """Initialize all session state variables."""
    if "query_history" not in st.session_state:
        st.session_state.query_history = []
    
    if "user_profile" not in st.session_state:
        st.session_state.user_profile = {
            "name": "User",
            "role": "Beginner",
            "tone": "Friendly",
            "format": "default",
            "domain": "General"
        }
    
    if "processed_files" not in st.session_state:
        st.session_state.processed_files = set()
    
    if "graph_stats" not in st.session_state:
        st.session_state.graph_stats = {"nodes": 0, "edges": 0}
    
    if "vector_stats" not in st.session_state:
        st.session_state.vector_stats = {"documents": 0}


# ============================================================================
# HELPER FUNCTIONS
# ============================================================================

@st.cache_resource
def get_document_processor():
    """Get cached document processor."""
    return DocumentProcessor(chunk_size=1000, chunk_overlap=200)

@st.cache_resource
def get_vector_manager():
    """Get cached vector store manager."""
    return VectorStoreManager()

@st.cache_resource
def get_graph_manager():
    """Get cached graph store manager."""
    return GraphStoreManager()
@st.cache_resource
def get_graph_builder():
    """Get cached graph store manager."""
    return KnowledgeGraphBuilder()

@st.cache_resource
def get_query_logger():
    """Get cached query logger."""
    return get_logger()

@st.cache_resource
def get_profile_manager():
    """Get cached profile manager."""
    return UserProfileManager()

@st.cache_data(ttl=3600)  # Cache for 1 hour
def cached_extract_triples(_chunks):
    """Cached version of triple extraction."""
    return extract_triples_bulk(_chunks)

def process_uploaded_files(uploaded_files, is_private=False):
    """
    Process uploaded files and store embeddings.
    
    Args:
        uploaded_files: List of uploaded file objects
        is_private: Whether files are private (user-specific)
    """
    target_dir = PRIVATE_UPLOAD_DIR if is_private else UPLOAD_DIR
    
    # Save files
    saved_files = []
    for file in uploaded_files:
        file_path = Path(target_dir) / file.name
        with open(file_path, "wb") as f:
            f.write(file.getbuffer())
        saved_files.append(file.name)
        st.session_state.processed_files.add(file.name)
    
    # Process documents
    processor = get_document_processor()
    chunks, stats = processor.process_folder(target_dir)
    
    # Store in vector database
    collection_name = "user_private_knowledge" if is_private else "rag_knowledge"
    vector_manager = VectorStoreManager(collection_name=collection_name)
    count = vector_manager.add_documents(chunks)
    
    # Update stats
    st.session_state.vector_stats["documents"] = count
    
    return {
        "files": len(saved_files),
        "chunks": stats.total_chunks,
        "vectorized": count,
        "success": stats.successful_files,
        "failed": stats.failed_files
    }

def clear_vector_database():
    """Clear vector database and processed files."""
    import shutil
    
    try:
        # Delete processed folder
        processed_dir = Path("data/processed")
        if processed_dir.exists():
            shutil.rmtree(processed_dir)
            processed_dir.mkdir(parents=True)
        
        # Clear session state
        st.session_state.vector_stats = {"documents": 0}
        st.session_state.processed_files = set()
        
        return True
    except Exception as e:
        # logger.error(f"Failed to clear vector database: {e}")
        return False

def clear_upload_folders():
    """Clear all uploaded files from upload directories."""
    import shutil
    
    try:
        # Clear public uploads
        if Path(UPLOAD_DIR).exists():
            for file in Path(UPLOAD_DIR).glob("*"):
                if file.is_file():
                    file.unlink()
        
        # Clear private uploads
        if Path(PRIVATE_UPLOAD_DIR).exists():
            for file in Path(PRIVATE_UPLOAD_DIR).glob("*"):
                if file.is_file():
                    file.unlink()
        
        # Clear session state
        st.session_state.processed_files = set()
        
        return True, "Upload folders cleared"
    except Exception as e:
        return False, f"Failed to clear folders: {e}"


def clear_all_data():
    """Nuclear option: Clear everything (vectors, graph, uploads)."""
    import shutil
    
    try:
        # Clear vector database
        processed_dir = Path("data/processed")
        if processed_dir.exists():
            shutil.rmtree(processed_dir)
            processed_dir.mkdir(parents=True)
        
        # Clear graph
        graph_manager = get_graph_manager()
        graph_manager.clear_graph()
        
        # Clear uploads
        for folder in [UPLOAD_DIR, PRIVATE_UPLOAD_DIR]:
            if Path(folder).exists():
                for file in Path(folder).glob("*"):
                    if file.is_file():
                        file.unlink()
        
        # Clear session state
        st.session_state.processed_files = set()
        st.session_state.graph_stats = {"nodes": 0, "edges": 0}
        st.session_state.vector_stats = {"documents": 0}
        st.session_state.query_history = []
        
        return True, "All data cleared"
    except Exception as e:
        return False, f"Failed to clear data: {e}"



def rebuild_graph_from_scratch():
    """Rebuild graph from scratch with current documents."""
    try:
        # Clear existing graph
        graph_manager = get_graph_manager()
        graph_manager.clear_graph()
        
        # Process documents
        processor = get_document_processor()
        chunks, _ = processor.process_folder(UPLOAD_DIR)
        
        if not chunks:
            return {"success": False, "message": "No documents found"}
        
        # Extract triples
        triples = extract_triples_bulk(chunks[:20])
        
        if not triples:
            return {"success": False, "message": "No triples extracted"}
        
        # Build graph
        result = graph_manager.merge_triples(triples)
        graph_manager.save_graph()
        
        # Update stats
        st.session_state.graph_stats = {
            "nodes": result.total_nodes,
            "edges": result.total_edges
        }
        
        return {
            "success": True,
            "nodes": result.total_nodes,
            "edges": result.total_edges
        }
    except Exception as e:
        # logger.error(f"Rebuild failed: {e}")
        return {"success": False, "message": str(e)}
    
def extract_and_build_graph(reprocess=False):
    """
    Extract triples from documents and build knowledge graph.
    
    Args:
        reprocess: Whether to reprocess all documents
    """
    processor = get_document_processor()
    chunks, _ = processor.process_folder(UPLOAD_DIR)
    
    if not chunks:
        return {"success": False, "message": "No documents to process"}
    
    # Extract triples
    with st.spinner("🔮 Extracting knowledge triples..."):
        triples = extract_triples_bulk(chunks[:20])  # Limit for performance
    
    if not triples:
        return {"success": False, "message": "No triples extracted"}
    
    # Build/update graph
    graph_manager = get_graph_manager()
    result = graph_manager.merge_triples(triples)
    graph_manager.save_graph()
    
    # Update stats
    st.session_state.graph_stats = {
        "nodes": result.total_nodes,
        "edges": result.total_edges
    }
    
    return {
        "success": True,
        "nodes_added": result.nodes_added,
        "edges_added": result.edges_added,
        "total_nodes": result.total_nodes,
        "total_edges": result.total_edges
    }


def run_semantic_search(query: str, top_k: int = 5):
    """Run semantic search on knowledge graph."""
    try:
        graph_manager = get_graph_manager()
        
        if graph_manager.graph.number_of_nodes() == 0:
            return []
        
        results = search_graph_nodes(query, graph=graph_manager.graph, top_k=top_k)
        return results
    except Exception as e:
        st.error(f"Semantic search failed: {e}")
        return []


def auto_link_graph_nodes():
    """Automatically link related graph nodes."""
    try:
        result = add_similarity_links_with_stats()
        
        # Update stats
        st.session_state.graph_stats["edges"] = result.total_candidates
        
        return result
    except Exception as e:
        st.error(f"Auto-linking failed: {e}")
        return None


def export_session_history(format_type="csv"):
    """Export query history to CSV or JSON."""
    history = st.session_state.query_history
    
    if not history:
        return None
    
    # Prepare data
    rows = []
    for entry in history:
        rows.append({
            "timestamp": entry.get("timestamp", ""),
            "question": entry.get("query", ""),
            "answer": entry.get("answer", "")[:500],
            "context_mode": entry.get("context_mode", ""),
            "num_sources": entry.get("num_sources", 0),
            "num_triples": entry.get("num_triples", 0),
            "feedback": entry.get("feedback", "")
        })
    
    df = pd.DataFrame(rows)
    
    if format_type == "csv":
        return df.to_csv(index=False).encode('utf-8')
    else:
        return json.dumps(rows, indent=2).encode('utf-8')


# ============================================================================
# MAIN APP
# ============================================================================

def main():
    """Main application entry point."""
    
    # Initialize session state
    init_session_state()
    
    # Main header
    st.markdown('<h1 class="main-header">🧠 Ultimate RAG Knowledge System</h1>', unsafe_allow_html=True)
    st.markdown("""
    <div style='text-align: center; color: #666; margin-bottom: 2rem;'>
        <strong>Powered by Vector Search + Knowledge Graphs + LLMs</strong><br>
        Process documents • Extract knowledge • Ask intelligent questions • Visualize connections
    </div>
    """, unsafe_allow_html=True)
    
    # ========================================================================
    # SIDEBAR - Configuration & Controls
    # ========================================================================
    
    with st.sidebar:
        st.markdown("## ⚙️ System Configuration")
        
        # RAG Mode Selection
        st.markdown("### 🎯 RAG Mode")
        rag_mode = st.selectbox(
            "Select retrieval strategy",
            [
                "Vector Search Only",
                "Hybrid RAG (Vector + Graph)",
                "Multi-Doc Summarization",
                "Graph-First Search"
            ],
            help="Choose how to retrieve and process information"
        )
        
        # Context Mode
        st.markdown("### 📚 Knowledge Base")
        context_mode = st.radio(
            "Data source",
            ["Public KB", "Private KB", "Hybrid"],
            help="Choose between shared or personal knowledge base"
        )
        
        # Advanced Settings
        with st.expander("🔧 Advanced Settings"):
            top_k_docs = st.slider("Documents to retrieve", 2, 10, 4)
            top_k_triples = st.slider("Graph triples to retrieve", 2, 10, 5)
            
            enable_semantic_search = st.checkbox("Enable semantic graph search", value=True)
            enable_auto_linking = st.checkbox("Auto-link graph nodes", value=False)
        
        st.divider()
        
        # User Profile
        st.markdown("### 👤 User Profile")
        with st.expander("Edit Profile", expanded=False):
            profile_name = st.text_input("Name", value=st.session_state.user_profile["name"])
            profile_role = st.selectbox(
                "Expertise Level",
                ["Beginner", "Intermediate", "Expert"],
                index=["Beginner", "Intermediate", "Expert"].index(
                    st.session_state.user_profile["role"]
                )
            )
            profile_tone = st.selectbox(
                "Response Tone",
                ["Friendly", "Formal", "Technical", "Casual"],
                index=0
            )
            profile_format = st.selectbox(
                "Response Format",
                ["default", "bullets", "detailed", "concise"],
                index=0
            )
            
            if st.button("💾 Save Profile"):
                st.session_state.user_profile = {
                    "name": profile_name,
                    "role": profile_role,
                    "tone": profile_tone,
                    "format": profile_format,
                    "domain": st.session_state.user_profile["domain"]
                }
                st.success("✅ Profile updated!")
        
        st.divider()
        
        # System Stats
        st.markdown("### 📊 System Stats")
        col1, col2 = st.columns(2)
        with col1:
            st.metric("Graph Nodes", st.session_state.graph_stats["nodes"])
            st.metric("Queries", len(st.session_state.query_history))
        with col2:
            st.metric("Graph Edges", st.session_state.graph_stats["edges"])
            st.metric("Files", len(st.session_state.processed_files))
    
    # ========================================================================
    # MAIN TABS
    # ========================================================================
    
    tab1, tab2, tab3, tab4, tab5 = st.tabs([
        "📄 Documents",
        "🔍 Query System",
        "🧠 Knowledge Graph",
        "📈 Analytics",
        "⚡ Advanced"
    ])
    
    # ------------------------------------------------------------------------
    # TAB 1: Document Processing
    # ------------------------------------------------------------------------
    
    with tab1:
        st.markdown("## 📄 Document Processing Pipeline")
        
        col1, col2 = st.columns([2, 1])
        
        with col1:
            st.markdown("### Upload Documents")
            
            # Public documents
            public_files = st.file_uploader(
                "📚 Public Knowledge Base (shared)",
                type=["pdf", "txt", "docx"],
                accept_multiple_files=True,
                key="public_upload",
                help="These documents will be available to all users"
            )
            
            # Private documents
            private_files = st.file_uploader(
                "🔒 Private Knowledge Base (personal)",
                type=["pdf", "txt", "docx"],
                accept_multiple_files=True,
                key="private_upload",
                help="These documents are private to you"
            )
            
            # Process buttons
            col_a, col_b = st.columns(2)
            
            with col_a:
                if st.button("🚀 Process Public Files",  use_container_width=True):
                    if public_files:
                        with st.spinner("Processing..."):
                            result = process_uploaded_files(public_files, is_private=False)
                        
                        st.markdown(f"""
                        <div class='success-box'>
                            <strong>✅ Processing Complete!</strong><br>
                            • Files: {result['files']}<br>
                            • Chunks: {result['chunks']}<br>
                            • Vectorized: {result['vectorized']}<br>
                            • Success: {result['success']}/{result['success'] + result['failed']}
                        </div>
                        """, unsafe_allow_html=True)
                    else:
                        st.warning("⚠️ No files uploaded")
            
            with col_b:
                if st.button("🔒 Process Private Files",  use_container_width=True):
                    if private_files:
                        with st.spinner("Processing..."):
                            result = process_uploaded_files(private_files, is_private=True)
                        
                        st.markdown(f"""
                        <div class='success-box'>
                            <strong>✅ Processing Complete!</strong><br>
                            • Files: {result['files']}<br>
                            • Chunks: {result['chunks']}<br>
                            • Vectorized: {result['vectorized']}
                        </div>
                        """, unsafe_allow_html=True)
                    else:
                        st.warning("⚠️ No files uploaded")
        
        with col2:
            st.markdown("### 📋 Processed Files")
            if st.session_state.processed_files:
                for i, file in enumerate(st.session_state.processed_files, 1):
                    st.markdown(f"{i}. `{file}`")
            else:
                st.info("No files processed yet")
        
        st.divider()
        
        # Graph Extraction
        st.markdown("### 🔮 Knowledge Extraction")
        st.markdown("Extract entities and relationships from your documents")
        
        col1, col2 = st.columns([3, 1])
        
        with col1:
            if st.button("🧪 Extract Knowledge Graph",  use_container_width=True):
                with st.spinner("🔮 Analyzing documents and extracting knowledge..."):
                    result = extract_and_build_graph()
                
                if result["success"]:
                    st.markdown(f"""
                    <div class='success-box'>
                        <strong>✅ Knowledge Extraction Complete!</strong><br>
                        • New Nodes: {result['nodes_added']}<br>
                        • New Edges: {result['edges_added']}<br>
                        • Total Nodes: {result['total_nodes']}<br>
                        • Total Edges: {result['total_edges']}
                    </div>
                    """, unsafe_allow_html=True)
                else:
                    st.warning(f"⚠️ {result['message']}")
        
        with col2:
            if st.button("🔗 Auto-Link",  use_container_width=True):
                with st.spinner("Finding connections..."):
                    result = auto_link_graph_nodes()
                
                if result:
                    st.success(f"✅ Added {result.new_links} links")
    
    # ------------------------------------------------------------------------
    # TAB 2: Query System
    # ------------------------------------------------------------------------
    
    with tab2:
        st.markdown("## 🔍 Intelligent Query System")
        
        # Query input
        query = st.text_area(
            "💬 Ask your question",
            height=100,
            placeholder="What would you like to know? E.g., 'Explain the attention mechanism in transformers'"
        )
        
        col1, col2, col3 = st.columns([2, 1, 1])
        
        with col1:
            ask_button = st.button("🚀 Ask Question", type="primary",  use_container_width=True)
        
        with col2:
            clear_button = st.button("🗑️ Clear",  use_container_width=True)

        with col3:
            if st.session_state.query_history:
                export_button = st.button("💾 Export",  use_container_width=True)

        if clear_button:
            st.session_state.query_history = []
            st.rerun()
        
        if ask_button and query:
            with st.spinner("🤖 Thinking..."):
                start_time = datetime.now()
                
                try:
                    # Select RAG method based on mode
                    if rag_mode == "Hybrid RAG (Vector + Graph)":
                        result = run_hybrid_rag(
                            query,
                            top_k_docs=top_k_docs,
                            top_k_triples=top_k_triples,
                            use_semantic_search=enable_semantic_search,
                            user_profile=st.session_state.user_profile
                        )
                    elif rag_mode == "Multi-Doc Summarization":
                        result = multi_doc_chain(
                            query,
                            k=top_k_docs,
                            user_profile=st.session_state.user_profile
                        )
                    else:
                        result = run_rag_pipeline(
                            query,
                            k=top_k_docs,
                            context_mode=context_mode,
                            user_profile=st.session_state.user_profile
                        )
                    
                    processing_time = (datetime.now() - start_time).total_seconds()
                    
                    # Display answer
                    st.markdown("### 💡 Answer")
                    st.markdown(f"""
                    <div style='background: #f8f9fa; color: #333; padding: 1.5rem; border-radius: 10px; border-left: 4px solid #667eea;'>
                        {result['answer']}
                    </div>
                    """, unsafe_allow_html=True)
                    
                    # Display metrics
                    col1, col2, col3 = st.columns(3)
                    with col1:
                        st.metric("Processing Time", f"{processing_time:.2f}s")
                    with col2:
                        st.metric("Sources", result.get("num_sources", 0))
                    with col3:
                        st.metric("Graph Triples", result.get("num_triples", 0))
                    
                    # Display sources
                    if result.get("sources"):
                        with st.expander("📚 View Sources", expanded=False):
                            for i, source in enumerate(result["sources"], 1):
                                st.markdown(f"""
                                **{i}. {source.get('filename', 'Unknown')}** - Page {source.get('page', 'N/A')}
                                
                                `{source.get('snippet', '')}`
                                """)
                    
                    # Display graph triples if available
                    if result.get("triples"):
                        with st.expander("🧠 Knowledge Graph Triples", expanded=False):
                            for subj, pred, obj in result["triples"]:
                                st.markdown(f"• `{subj}` **→ {pred} →** `{obj}`")
                    
                    # Feedback
                    st.markdown("### 📊 Was this helpful?")
                    col1, col2, col3 = st.columns([1, 1, 4])
                    
                    feedback = None
                    with col1:
                        if st.button("👍 Helpful", key=f"up_{len(st.session_state.query_history)}"):
                            feedback = "positive"
                            st.success("Thanks!")
                    
                    with col2:
                        if st.button("👎 Not Helpful", key=f"down_{len(st.session_state.query_history)}"):
                            feedback = "negative"
                            st.warning("Noted")
                    
                    # Save to history
                    st.session_state.query_history.append({
                        "timestamp": datetime.now().isoformat(),
                        "query": query,
                        "answer": result["answer"],
                        "context_mode": context_mode,
                        "rag_mode": rag_mode,
                        "num_sources": result.get("num_sources", 0),
                        "num_triples": result.get("num_triples", 0),
                        "processing_time": processing_time,
                        "feedback": feedback,
                        "sources": result.get("sources", [])
                    })
                    
                    # Log query
                    logger = get_query_logger()
                    logger.log_query(
                        query=query,
                        answer=result["answer"],
                        sources=result.get("sources", []),
                        processing_time=processing_time,
                        query_type=rag_mode
                    )
                    
                except Exception as e:
                    st.error(f"❌ Error: {str(e)}")
                    
                    # Log error
                    logger = get_query_logger()
                    logger.log_error(query, e)
        
        # Query history
        if st.session_state.query_history:
            st.divider()
            st.markdown("### 📜 Query History")
            
            for i, entry in enumerate(reversed(st.session_state.query_history[-5:]), 1):
                with st.expander(f"Q{i}: {entry['query'][:100]}...", expanded=False):
                    st.markdown(f"**Answer:** {entry['answer'][:300]}...")
                    st.caption(f"Time: {entry['processing_time']:.2f}s | Sources: {entry['num_sources']} | Mode: {entry['rag_mode']}")
    
    # ------------------------------------------------------------------------
    # TAB 3: Knowledge Graph
    # ------------------------------------------------------------------------
    
    with tab3:
        st.markdown("## 🧠 Knowledge Graph Visualization")
        
        try:
            graph_manager = get_graph_manager()
            
            if graph_manager.graph.number_of_nodes() == 0:
                st.info("📊 No knowledge graph available. Process documents first!")
            else:
                # Graph stats
                stats = graph_manager.get_graph_stats()
                
                col1, col2, col3, col4 = st.columns(4)
                with col1:
                    st.metric("Nodes", stats["nodes"])
                with col2:
                    st.metric("Edges", stats["edges"])
                with col3:
                    st.metric("Predicates", stats["predicates"])
                with col4:
                    st.metric("Density", f"{stats['density']:.3f}")
                
                st.divider()
                
                # Visualization
                st.markdown("### 🎨 Interactive Visualization")
                
                col1, col2 = st.columns([3, 1])
                
                with col2:
                    show_labels = st.checkbox("Show Labels", value=True)
                    physics = st.checkbox("Enable Physics", value=True)
                    hierarchical = st.checkbox("Hierarchical Layout", value=False)
                
                with col1:
                    # In TAB 3, wrap visualizer call:
                  try:
                      config = VisualizationConfig(
                          height="700px",
                          width="100%",
                          physics_enabled=physics,
                          hierarchical=hierarchical
                      )
                      
                      visualizer = GraphVisualizer(config)
                      success = visualizer.visualize(graph_manager.graph)
                      
                      if not success:
                          st.warning("Graph visualization failed. Try with fewer nodes.")
                          
                  except Exception as e:
                      st.error(f"Visualization error: {e}")
                      st.info("💡 Tip: Large graphs may fail to render. Try filtering to show only important nodes.")

                st.divider()

                # Semantic search in graph
                st.markdown("### 🔎 Search Knowledge Graph")
                
                search_query = st.text_input("Search for nodes semantically")
                
                if search_query:
                    results = run_semantic_search(search_query, top_k=10)
                    
                    if results:
                        st.markdown("#### Top Matches:")
                        for node, score in results:
                            st.markdown(f"• **{node}** (similarity: {score:.3f})")
                    else:
                        st.info("No matches found")
                
        except Exception as e:
            st.error(f"Graph visualization error: {e}")
    
    # ------------------------------------------------------------------------
    # TAB 4: Analytics
    # ------------------------------------------------------------------------
    
    with tab4:
        st.markdown("## 📈 System Analytics")
        
        # Query analytics
        if st.session_state.query_history:
            st.markdown("### 📊 Query Statistics")
            
            # Prepare data
            df = pd.DataFrame(st.session_state.query_history)
            
            col1, col2, col3 = st.columns(3)
            
            with col1:
                st.metric("Total Queries", len(df))
                st.metric("Avg Processing Time", f"{df['processing_time'].mean():.2f}s")
            
            with col2:
                feedback_counts = df['feedback'].value_counts()
                positive = feedback_counts.get('positive', 0)
                total_feedback = len(df[df['feedback'].notna()])
                success_rate = (positive / total_feedback * 100) if total_feedback > 0 else 0
                st.metric("Success Rate", f"{success_rate:.1f}%")
            
            with col3:
                st.metric("Avg Sources", f"{df['num_sources'].mean():.1f}")
                st.metric("Avg Triples", f"{df['num_triples'].mean():.1f}")
            
            # Charts
            st.divider()
            
            col1, col2 = st.columns(2)
            
            with col1:
                st.markdown("**RAG Mode Usage**")
                mode_counts = df['rag_mode'].value_counts()
                st.bar_chart(mode_counts)
            
            with col2:
                st.markdown("**Context Mode Usage**")
                context_counts = df['context_mode'].value_counts()
                st.bar_chart(context_counts)
            
            # Export
            st.divider()
            st.markdown("### 💾 Export Data")
            
            col1, col2 = st.columns(2)
            
            with col1:
                csv_data = export_session_history("csv")
                if csv_data:
                    st.download_button(
                        "⬇️ Download CSV",
                        csv_data,
                        "query_history.csv",
                        "text/csv",
                         use_container_width=True
                    )
            
            with col2:
                json_data = export_session_history("json")
                if json_data:
                    st.download_button(
                        "⬇️ Download JSON",
                        json_data,
                        "query_history.json",
                        "application/json",
                         use_container_width=True
                    )
        else:
            st.info("📊 No analytics available yet. Start asking questions!")
    
    # ------------------------------------------------------------------------
    # TAB 5: Advanced Features
    # ------------------------------------------------------------------------
    
    with tab5:
        st.markdown("## ⚡ Advanced Features")
        
        # Enrichment agent
        st.markdown("### 🧪 Knowledge Enrichment")
        st.markdown("Automatically suggest new knowledge triples from your documents")
        
        if st.button("🔮 Generate Suggestions",  use_container_width=True):
            with st.spinner("Analyzing documents..."):
                processor = get_document_processor()
                chunks, _ = processor.process_folder(UPLOAD_DIR)
                
                if chunks:
                    suggested_triples = suggest_new_triples(chunks[:10])
                    
                    if suggested_triples:
                        st.success(f"✅ Generated {len(suggested_triples)} suggestions")
                        
                        selected_triples = []
                        for i, (subj, pred, obj) in enumerate(suggested_triples):
                            if st.checkbox(f"`{subj}` → **{pred}** → `{obj}`", key=f"triple_{i}"):
                                selected_triples.append((subj, pred, obj))
                        
                        if st.button("✅ Merge Selected Triples"):
                            if selected_triples:
                                graph_manager = get_graph_manager()
                                result = graph_manager.merge_triples(selected_triples)
                                graph_manager.save_graph()
                                
                                st.success(f"✅ Added {result.edges_added} triples to graph!")
                                
                                # Update stats
                                st.session_state.graph_stats = {
                                    "nodes": result.total_nodes,
                                    "edges": result.total_edges
                                }
                            else:
                                st.warning("⚠️ No triples selected")
                    else:
                        st.info("No suggestions generated")
                else:
                    st.warning("No documents to process")
        
        st.divider()
        
        # System tools
        st.markdown("### 🛠️ System Tools")

        # Use session state for confirmation dialogs
        if 'confirm_rebuild' not in st.session_state:
            st.session_state.confirm_rebuild = False
        if 'confirm_clear_vector' not in st.session_state:
            st.session_state.confirm_clear_vector = False
        if 'confirm_clear_uploads' not in st.session_state:
            st.session_state.confirm_clear_uploads = False
        if 'confirm_clear_all' not in st.session_state:
            st.session_state.confirm_clear_all = False

        col1, col2 = st.columns(2)
        
                # ===== REBUILD GRAPH =====
        with col1:
            st.markdown("#### 🔄 Rebuild Knowledge Graph")
            st.caption("Delete old graph and rebuild from current files")
            if not st.session_state.confirm_rebuild:
                if st.button("🔄 Rebuild Graph", key="rebuild_btn", use_container_width=True):
                    st.session_state.confirm_rebuild = True
                    st.rerun()
            else:
                st.warning("⚠️ Are you sure? This will delete the existing graph!")
                col_yes, col_no = st.columns(2)
                
                with col_yes:
                    if st.button("✅ Yes, Rebuild", key="rebuild_confirm", use_container_width=True):
                        with st.spinner("Rebuilding graph..."):
                            result = rebuild_graph_from_scratch()
                            if result["success"]:
                                st.success(f"✅ Rebuilt! {result['nodes']} nodes, {result['edges']} edges")
                                st.session_state.confirm_rebuild = False
                                st.rerun()
                            else:
                                st.error(f"❌ {result['message']}")
                                st.session_state.confirm_rebuild = False
                
                with col_no:
                    if st.button("❌ Cancel", key="rebuild_cancel", use_container_width=True):
                        st.session_state.confirm_rebuild = False
                        st.rerun()

        # ===== CLEAR VECTOR DB =====
        with col2:
            st.markdown("#### 🗑️ Clear Vector Database")
            st.caption("Delete all vector embeddings")
            
            if not st.session_state.confirm_clear_vector:
                if st.button("🗑️ Clear Vector DB", key="clear_vector_btn", use_container_width=True):
                    st.session_state.confirm_clear_vector = True
                    st.rerun()
            else:
                st.warning("⚠️ Are you sure? This will delete all embeddings!")
                col_yes, col_no = st.columns(2)
                with col_yes:
                    if st.button("✅ Yes, Clear", key="clear_vector_confirm", use_container_width=True):
                        with st.spinner("Clearing vector database..."):
                            success = clear_vector_database()
                            if success:
                                st.success("✅ Vector database cleared!")
                                st.session_state.confirm_clear_vector = False
                                st.rerun()
                            else:
                                st.error("❌ Failed to clear")
                                st.session_state.confirm_clear_vector = False
                
                with col_no:
                    if st.button("❌ Cancel", key="clear_vector_cancel", use_container_width=True):
                        st.session_state.confirm_clear_vector = False
                        st.rerun()

        st.divider()
        col3, col4 = st.columns(2)

        # ===== CLEAR UPLOADS =====
        with col3:
            st.markdown("#### 📁 Clear Upload Folders")
            st.caption("Delete all uploaded files (keeps vectors)")
            if not st.session_state.confirm_clear_uploads:
                if st.button("📁 Clear Uploads", key="clear_uploads_btn", use_container_width=True):
                    st.session_state.confirm_clear_uploads = True
                    st.rerun()
            else:
                st.warning("⚠️ Are you sure? This will delete all uploaded files!")
                col_yes, col_no = st.columns(2)
                
                with col_yes:
                    if st.button("✅ Yes, Clear", key="clear_uploads_confirm", use_container_width=True):
                        with st.spinner("Clearing uploads..."):
                            success, message = clear_upload_folders()
                            if success:
                                st.success(f"✅ {message}")
                                st.session_state.confirm_clear_uploads = False
                                st.rerun()
                            else:
                                st.error(f"❌ {message}")
                                st.session_state.confirm_clear_uploads = False
                
                with col_no:
                    if st.button("❌ Cancel", key="clear_uploads_cancel", use_container_width=True):
                        st.session_state.confirm_clear_uploads = False
                        st.rerun()

        # ===== EXPORT GRAPH =====
        with col4:
            st.markdown("#### 📊 Export Knowledge Graph")
            st.caption("Download graph as JSON file")
            
            try:
                graph_builder = get_graph_builder()
                graph_manager = get_graph_manager()
                if graph_manager.graph.number_of_nodes() > 0:
                    graph_dict = graph_builder.export_to_dict()
                    
                    st.download_button(
                        "📊 Download Graph",
                        json.dumps(graph_dict, indent=2).encode('utf-8'),
                        "knowledge_graph.json",
                        "application/json",
                        use_container_width=True
                    )
                else:
                    st.info("No graph to export")
            except Exception as e:
                st.error(f"Export failed: {e}")

        st.divider()

        # ===== NUCLEAR OPTION =====
        st.markdown("### ⚠️ Danger Zone")

        if not st.session_state.confirm_clear_all:
            if st.button("💥 Clear ALL Data (Vectors + Graph + Files)", key="clear_all_btn", type="secondary", use_container_width=True):
                st.session_state.confirm_clear_all = True
                st.rerun()
        else:
            st.error("🚨 WARNING: This will delete EVERYTHING! (Vectors, Graph, Uploads, History)")
            st.markdown("This action cannot be undone!")
            
            col_yes, col_no = st.columns(2)
            
            with col_yes:
                if st.button("💥 YES, DELETE EVERYTHING", key="clear_all_confirm", type="primary", use_container_width=True):
                    with st.spinner("Clearing all data..."):
                        success, message = clear_all_data()
                        if success:
                            st.success(f"✅ {message}")
                            st.session_state.confirm_clear_all = False
                            st.balloons()
                            st.rerun()
                        else:
                            st.error(f"❌ {message}")
                            st.session_state.confirm_clear_all = False
            with col_no:
                if st.button("❌ No, Keep My Data", key="clear_all_cancel", use_container_width=True):
                    st.session_state.confirm_clear_all = False
                    st.rerun()

        
        # User profile building
        st.markdown("### 🧠 Build User Profile from History")
        
        if len(st.session_state.query_history) >= 3:
            if st.button("🔮 Analyze My Preferences", use_container_width=True):
                with st.spinner("Analyzing your interaction patterns..."):
                    profile_manager = get_profile_manager()
                    profile = profile_manager.build_profile(
                        st.session_state.query_history,
                        user_id="default"
                    )
                    
                    if profile:
                        st.success("✅ Profile built successfully!")
                        
                        col1, col2 = st.columns(2)
                        
                        with col1:
                            st.markdown("**Preferences:**")
                            st.write(f"• Tone: {profile.preferred_tone}")
                            st.write(f"• Format: {profile.preferred_format}")
                            st.write(f"• Context: {profile.preferred_context_mode}")
                        
                        with col2:
                            st.markdown("**Usage:**")
                            st.write(f"• Interactions: {profile.interaction_count}")
                            st.write(f"• Top Files: {', '.join(profile.preferred_files[:3])}")
                        
                        # Apply to current session
                        if st.button("✅ Apply to Current Session"):
                            st.session_state.user_profile.update({
                                "tone": profile.preferred_tone,
                                "format": profile.preferred_format
                            })
                            st.success("Profile applied!")
                    else:
                        st.warning("Could not build profile")
        else:
            st.info(f"📊 Need at least 3 queries to build profile (current: {len(st.session_state.query_history)})")
        
        st.divider()
        
        # System information
        st.markdown("### ℹ️ System Information")
        
        with st.expander("View System Info"):
            from tools import get_system_info
            info = get_system_info()
            st.json(info)
        
        st.divider()
        
        # Debug mode
        st.markdown("### 🐛 Debug Mode")
        
        if st.checkbox("Enable Debug View"):
            st.markdown("**Session State:**")
            st.json({
                "processed_files": list(st.session_state.processed_files),
                "graph_stats": st.session_state.graph_stats,
                "vector_stats": st.session_state.vector_stats,
                "query_count": len(st.session_state.query_history)
            })


# ============================================================================
# FOOTER
# ============================================================================

def render_footer():
    """Render application footer."""
    st.markdown("---")
    st.markdown("""
    <div style='text-align: center; color: #666; padding: 2rem 0;'>
        <strong>🚀 Ultimate RAG Knowledge System</strong><br>
        Built with Streamlit • LangChain • ChromaDB • NetworkX<br>
        <small>Version 1.0.0 | © 2024</small>
    </div>
    """, unsafe_allow_html=True)


# ============================================================================
# RUN APP
# ============================================================================

if __name__ == "__main__":
    try:
        main()
        render_footer()
    except Exception as e:
        st.error(f"Application Error: {e}")
        st.exception(e)