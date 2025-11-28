# app.py
import streamlit as st
from graph.langgraph_builder import build_research_graph
from graph.state import ResearchState
import os
from datetime import datetime
import time
import keras
import tensorflow as tf


# === Page Configuration ===
st.set_page_config(
    page_title="🧠 AI Research Assistant",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded"
)

# === Custom CSS for Professional Look ===
st.markdown("""
    <style>
    .main {
        padding: 2rem;
    }
    .stButton>button {
        width: 100%;
        background-color: #4CAF50;
        color: white;
        font-weight: bold;
        border-radius: 8px;
        padding: 0.75rem;
        font-size: 1.1rem;
    }
    .stButton>button:hover {
        background-color: #45a049;
    }
    .success-box {
        padding: 1rem;
        border-radius: 0.5rem;
        background-color: #d4edda;
        border: 1px solid #c3e6cb;
        color: #155724;
    }
    .agent-card {
        padding: 1rem;
        border-radius: 0.5rem;
        background-color: #f8f9fa;
        color: #343a40;
        border-left: 4px solid #4CAF50;
        margin: 0.5rem 0;
    }
    .metric-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 1.5rem;
        border-radius: 10px;
        color: white;
        text-align: center;
    }
    </style>
""", unsafe_allow_html=True)

# === Sidebar ===
with st.sidebar:
    st.image("https://via.placeholder.com/150x50/4CAF50/FFFFFF?text=AI+Research", use_container_width=True)
    st.markdown("### 🤖 About This Tool")
    st.markdown("""
    This **Multi-Agent Research Assistant** uses:
    - 🔍 **Search Agent**: Finds relevant sources
    - 📝 **Summarizer Agent**: Extracts key insights
    - 🎨 **Presenter Agent**: Formats output beautifully
    - 📄 **Exporter Agent**: Generates PDF reports
    
    **Powered by:**
    - AutoGen (Microsoft)
    - LangGraph (LangChain)
    - Groq AI
    """)
    
    st.markdown("---")
    st.markdown("### ⚙️ Settings")
    
    # Optional: Add settings
    show_agent_logs = st.checkbox("Show Agent Logs", value=True)
    auto_download = st.checkbox("Auto-download PDF", value=False)
    
    st.markdown("---")
    st.markdown("### 📊 Statistics")
    if 'total_queries' not in st.session_state:
        st.session_state.total_queries = 0
    st.metric("Total Queries", st.session_state.total_queries)
    
    st.markdown("---")
    st.caption("Built with ❤️ using Streamlit")

# === Main Content ===
st.title("🧠 AI-Powered Research Assistant")
st.markdown("""
<p style='font-size: 1.2rem; color: #666;'>
    Get comprehensive research summaries in seconds using our multi-agent AI system.
</p>
""", unsafe_allow_html=True)

# === Example Queries ===
st.markdown("### 💡 Example Queries")
col1, col2, col3 = st.columns(3)

with col1:
    if st.button("🤖 Top Open Source LLMs"):
        st.session_state.query = "Top open source LLMs in 2025"

with col2:
    if st.button("🔐 AI Safety Trends"):
        st.session_state.query = "Latest trends in AI safety and alignment"

with col3:
    if st.button("💼 AI in Business"):
        st.session_state.query = "How businesses are using AI in 2025"

# === Input Section ===
st.markdown("### 🔍 Your Research Query")
query = st.text_input(
    "What would you like to research?",
    placeholder="e.g., Latest developments in quantum computing",
    value=st.session_state.get('query', ''),
    label_visibility="collapsed"
)


# Update session state with manual input
if query and query != st.session_state.get('query', ''):
    st.session_state.query = query

# === Action Buttons ===
col_btn1, col_btn2 = st.columns([3, 1])
with col_btn1:
    run_button = st.button("🚀 Start Research", type="primary",  use_container_width=True)
with col_btn2:
    if st.button("🗑️ Clear", use_container_width=True):
        # Clear everything
        st.session_state.query = ""
        if 'query_input' in st.session_state:
            del st.session_state.query_input
        st.rerun()

# === Main Processing ===
if run_button and query.strip():
    st.session_state.total_queries += 1
    
    # Progress indicators
    progress_bar = st.progress(0)
    status_text = st.empty()
    
    start_time = time.time()
    
    try:
        # Step 1: Initialize
        status_text.markdown("🔧 **Initializing agents...**")
        progress_bar.progress(10)
        graph = build_research_graph()
        time.sleep(0.5)  # Brief pause for UX
        
        # Step 2: Prepare state
        status_text.markdown("📋 **Preparing research query...**")
        progress_bar.progress(25)
        initial_state: ResearchState = {
            "query": query,
            "search_results": None,
            "summary": None,
            "formatted_output": None,
            "pdf_path": None,
            "messages": []
        }
        
        # Step 3: Execute pipeline
        status_text.markdown("🔍 **Searching the web...**")
        progress_bar.progress(40)
        
        with st.spinner("Running multi-agent pipeline..."):
            result = graph.invoke(initial_state)
        
        progress_bar.progress(100)
        status_text.empty()
        progress_bar.empty()
        
        elapsed_time = time.time() - start_time
        
        # === Success Message ===
        st.markdown(f"""
        <div class="success-box">
            <h3>✅ Research Completed Successfully!</h3>
            <p>Processed in {elapsed_time:.2f} seconds</p>
        </div>
        """, unsafe_allow_html=True)
        
        # === Results Display ===
        st.markdown("---")
        
        # Metrics Row
        col_m1, col_m2, col_m3, col_m4 = st.columns(4)
        with col_m1:
            st.metric("⏱️ Time", f"{elapsed_time:.1f}s")
        with col_m2:
            st.metric("🔍 Sources", len(result.get("search_results", [])))
        with col_m3:
            st.metric("📝 Summary Length", f"{len(result.get('summary', ''))} chars")
        with col_m4:
            st.metric("🤖 Agents Used", 4)
        
        st.markdown("---")
        
        # === Tabbed Interface for Results ===
        tab1, tab2, tab3, tab4 = st.tabs(["📄 Summary", "🔍 Sources", "🤖 Agent Logs", "📥 Export"])
        
        with tab1:
            st.markdown("### 📄 Research Summary")
            if result.get("formatted_output"):
                st.markdown(result["formatted_output"])
            else:
                st.warning("No summary available")
        
        with tab2:
            st.markdown("### 🔍 Search Results")
            if result.get("search_results"):
                for idx, source in enumerate(result["search_results"], 1):
                    with st.expander(f"📌 Source {idx}: {source.get('title', 'Untitled')}"):
                        st.markdown(f"**Snippet:** {source.get('snippet', 'No snippet')}")
                        st.markdown(f"**URL:** [{source.get('url', '#')}]({source.get('url', '#')})")
            else:
                st.info("No search results available")
        
        with tab3:
            st.markdown("### 🤖 Agent Activity Log")
            if show_agent_logs and result.get("messages"):
                for msg in result["messages"]:
                    agent_emoji = {
                        "search_agent": "🔍",
                        "summarizer_agent": "📝",
                        "presenter_agent": "🎨",
                        "exporter_agent": "📄"
                    }.get(msg['role'], "🤖")
                    
                    st.markdown(f"""
                    <div class="agent-card">
                        <strong>{agent_emoji} {msg['role'].replace('_', ' ').title()}</strong><br>
                        {msg['content']}
                    </div>
                    """, unsafe_allow_html=True)
            else:
                st.info("Agent logs disabled in settings")
        
        with tab4:
            st.markdown("### 📥 Download Options")
            
            col_exp1, col_exp2 = st.columns(2)
            
            with col_exp1:
                st.markdown("#### 📄 PDF Report")
                if result.get("pdf_path") and os.path.exists(result["pdf_path"]):
                    with open(result["pdf_path"], "rb") as f:
                        pdf_data = f.read()
                        st.download_button(
                            label="📥 Download PDF Report",
                            data=pdf_data,
                            file_name=f"research_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.pdf",
                            mime="application/pdf",
                            use_container_width=True
                        )
                    
                    if auto_download:
                        st.success("✅ PDF ready for auto-download")
                else:
                    st.warning("⚠️ PDF not available")
            
            with col_exp2:
                st.markdown("#### 📝 Markdown")
                if result.get("formatted_output"):
                    st.download_button(
                        label="📥 Download as Markdown",
                        data=result["formatted_output"],
                        file_name=f"research_summary_{datetime.now().strftime('%Y%m%d_%H%M%S')}.md",
                        mime="text/markdown",
                        use_container_width=True
                    )
        
        # === Feedback Section ===
        st.markdown("---")
        st.markdown("### 💬 Feedback")
        col_fb1, col_fb2 = st.columns([3, 1])
        with col_fb1:
            feedback = st.text_area(
                "How was this research?",
                placeholder="Your feedback helps us improve...",
                height=100
            )
        with col_fb2:
            rating = st.select_slider(
                "Rating",
                options=["⭐", "⭐⭐", "⭐⭐⭐", "⭐⭐⭐⭐", "⭐⭐⭐⭐⭐"],
                value="⭐⭐⭐⭐"
            )
            if st.button("Submit Feedback", use_container_width=True):
                st.success("Thank you for your feedback!")
    
    except Exception as e:
        progress_bar.empty()
        status_text.empty()
        st.error(f"❌ An error occurred: {str(e)}")
        st.exception(e)
        
        with st.expander("🔍 Troubleshooting Tips"):
            st.markdown("""
            - Check your API keys in `.env` file
            - Ensure all dependencies are installed
            - Verify internet connection
            - Check agent configurations
            """)

elif run_button and not query.strip():
    st.warning("⚠️ Please enter a research query")

else:
    # === Landing State ===
    st.info("👆 Enter your research query above and click **'Start Research'** to begin")
    
    # === Feature Showcase ===
    st.markdown("---")
    st.markdown("### ✨ Key Features")
    
    col_f1, col_f2, col_f3, col_f4 = st.columns(4)
    
    with col_f1:
        st.markdown("""
        <div style='text-align: center; padding: 1rem;'>
            <h2>🔍</h2>
            <h4>Smart Search</h4>
            <p>Finds the most relevant sources</p>
        </div>
        """, unsafe_allow_html=True)
    
    with col_f2:
        st.markdown("""
        <div style='text-align: center; padding: 1rem;'>
            <h2>📝</h2>
            <h4>AI Summary</h4>
            <p>Extracts key insights automatically</p>
        </div>
        """, unsafe_allow_html=True)
    
    with col_f3:
        st.markdown("""
        <div style='text-align: center; padding: 1rem;'>
            <h2>🎨</h2>
            <h4>Beautiful Format</h4>
            <p>Professional presentation</p>
        </div>
        """, unsafe_allow_html=True)
    
    with col_f4:
        st.markdown("""
        <div style='text-align: center; padding: 1rem;'>
            <h2>📥</h2>
            <h4>Easy Export</h4>
            <p>Download as PDF or Markdown</p>
        </div>
        """, unsafe_allow_html=True)

# === Footer ===
st.markdown("---")
st.markdown("""
<div style='text-align: center; color: #666; padding: 2rem 0;'>
    <p>🚀 Powered by AutoGen, LangGraph, and Groq AI</p>
    <p style='font-size: 0.9rem;'>© 2025 AI Research Assistant. All rights reserved.</p>
</div>
""", unsafe_allow_html=True)