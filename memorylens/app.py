"""
🧠 MEMORYLENS - AI That Remembers Your Life
Complete production-grade Streamlit application with all features integrated.

Version: 2.0.0 - Production Ready
"""

import streamlit as st
import sys
import atexit
from pathlib import Path
from datetime import datetime, timedelta
from typing import Optional, List, Dict, Any
import logging
import traceback
import numpy as np 

# ==================== LOGGING SETUP ====================
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler('memorylens.log', mode='a')
    ]
)
logger = logging.getLogger(__name__)

# ==================== IMPORTS ====================
try:
    # Configuration
    from config.settings import Settings, LLMProvider
    from config.llm_config import llm_config
    
    # Core
    from core.memory_manager import (
        get_memory_manager,
        close_all_managers,
        ConsolidationPriority,
        MemoryStats
    )
    from core.embeddings import get_embedder
    from core.processors import get_processor
    from core.retrieval import (
        get_advanced_retrieval,
        RetrievalStrategy,
        RetrievalConfig
    )
    
    # Storage
    from storage.vector_store import SearchMode, MemoryType, get_vector_store
    from storage.graph_store import NodeType, RelationType
    
    # Models
    from models.llm_factory import (
        get_llm_factory,
        Message,
        MessageRole,
        GenerationConfig
    )
    from models.temporal_reasoner import get_temporal_reasoner
    
    # UI
    from ui.styles import get_custom_css, Theme, ColorScheme
    from ui.graph_visualizer import GraphVisualizer, GraphLayout, GraphTheme
    from ui.memory_timeline import MemoryTimelineVisualizer
    
    # Utils
    from utils.helpers import (
        format_memory_for_display,
        smart_truncate,
        format_file_size,
        format_duration,
        create_memory_export,
        get_memory_type_emoji,
        sanitize_text,
        format_number
    )
    from utils.validators import get_validator
    
    logger.info("✅ All imports successful")
    
except ImportError as e:
    logger.error(f"❌ Import error: {e}")
    st.error(f"Failed to import required modules: {e}")
    st.stop()

# ==================== INITIALIZE SETTINGS ====================
try:
    Settings.initialize()
    logger.info(f"✅ Settings initialized - Environment: {Settings.ENVIRONMENT}")
except Exception as e:
    logger.error(f"❌ Settings initialization failed: {e}")
    st.error(f"Failed to initialize settings: {e}")
    st.stop()



# ==================== PAGE CONFIG ====================
st.set_page_config(
    page_title=f"{Settings.APP_NAME} - AI That Remembers",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
    menu_items={
        'Get Help': 'https://github.com/yourusername/memorylens',
        'Report a bug': 'https://github.com/yourusername/memorylens/issues',
        'About': f"{Settings.APP_NAME} v{Settings.APP_VERSION}"
    }
)

#===========================================================================


# ==================== SESSION STATE ====================
def initialize_session_state():
    """Initialize all session state variables"""
    defaults = {
        'user_id': 'default',
        'memory_manager': None,
        'embedder': None,
        'llm_factory': None,
        'temporal_reasoner': None,
        'validator': None,
        'processor': None,
        'retriever': None,
        'chat_history': [],
        'upload_history': [],
        'theme': Theme.DARK,
        'color_scheme': ColorScheme.PURPLE,
        'current_provider': Settings.DEFAULT_LLM_PROVIDER.value,
        'search_mode': SearchMode.SEMANTIC,
        'retrieval_strategy': RetrievalStrategy.INTELLIGENT,  # ✅ Use intelligent by default
        'retrieval_limit': 5,
        'use_temporal_decay': True,
        'use_graph_expansion': False,
        'metrics': {
            'total_memories': 0,
            'total_queries': 0,
            'successful_retrievals': 0,
            'failed_retrievals': 0,
            'avg_retrieval_time': 0.0,
            'avg_relevance_score': 0.0,
            'session_start': datetime.now()
        }
    }
    
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value

initialize_session_state()


# ==================== CACHED COMPONENTS ====================

@st.cache_resource(show_spinner=False)
def get_embedder_cached():
    """Get cached embedder instance"""
    try:
        embedder = get_embedder()
        logger.info("✅ Global embedder initialized")
        return embedder
    except Exception as e:
        logger.exception("❌ Failed to initialize embedder")
        st.error(f"Embedder initialization failed: {e}")
        st.stop()

@st.cache_resource(show_spinner=False)
def get_memory_manager_cached(user_id: str, provider: str):
    """Get cached memory manager"""
    try:
        manager = get_memory_manager(
            user_id=user_id,
            llm_provider=provider,
            enable_graph=Settings.is_feature_enabled("graph_relationships"),
            enable_entity_extraction=Settings.is_feature_enabled("entity_extraction")
        )
        logger.info(f"✅ Memory manager initialized for user_id={user_id}")
        return manager
    except Exception as e:
        logger.exception(f"❌ Memory manager initialization failed")
        return None

@st.cache_resource(show_spinner=False)
def get_llm_factory_cached():
    """Get cached LLM factory"""
    try:
        return get_llm_factory()
    except Exception as e:
        logger.exception("❌ LLM factory initialization failed")
        return None

@st.cache_resource(show_spinner=False)
def get_temporal_reasoner_cached():
    """Get cached temporal reasoner"""
    try:
        return get_temporal_reasoner()
    except Exception as e:
        logger.exception("❌ Temporal reasoner initialization failed")
        return None

@st.cache_resource(show_spinner=False)
def get_validator_cached():
    """Get cached validator"""
    try:
        return get_validator()
    except Exception as e:
        logger.exception("❌ Validator initialization failed")
        return None

@st.cache_resource(show_spinner=False)
def get_processor_cached():
    """Get cached processor"""
    try:
        return get_processor()
    except Exception as e:
        logger.exception("❌ Processor initialization failed")
        return None

# ==================== INITIALIZE COMPONENTS ====================

# 🔥 STEP 1: Initialize global embedder FIRST
if 'embedder' not in st.session_state or st.session_state.embedder is None:
    with st.spinner("Loading embedding model..."):
        st.session_state.embedder = get_embedder_cached()
        logger.info("✅ Global embedder initialized for consistent embeddings")

# Initialize memory manager
if st.session_state.memory_manager is None:
    with st.spinner("Initializing memory system..."):
        st.session_state.memory_manager = get_memory_manager_cached(
            st.session_state.user_id,
            st.session_state.current_provider
        )
        
        # 🔥 STEP 2: Inject global embedder into memory manager
        if st.session_state.memory_manager and st.session_state.embedder:
            try:
                # Try set_embedder method
                if hasattr(st.session_state.memory_manager, 'set_embedder'):
                    st.session_state.memory_manager.set_embedder(st.session_state.embedder)
                    logger.info("✅ Embedder attached via set_embedder()")
                # Fallback: direct assignment
                elif hasattr(st.session_state.memory_manager, 'embedder'):
                    st.session_state.memory_manager.embedder = st.session_state.embedder
                    logger.info("✅ Embedder assigned directly")
                    
                    # Also set in vector store if accessible
                    if hasattr(st.session_state.memory_manager, 'vector_store'):
                        st.session_state.memory_manager.vector_store.embedder = st.session_state.embedder
                        logger.info("✅ Embedder set in vector store")
                else:
                    logger.warning("⚠️ Could not set embedder on memory manager")
            except Exception as e:
                logger.error(f"❌ Failed to inject embedder: {e}")

# Initialize other components
if st.session_state.llm_factory is None:
    st.session_state.llm_factory = get_llm_factory_cached()

if st.session_state.temporal_reasoner is None:
    st.session_state.temporal_reasoner = get_temporal_reasoner_cached()

if st.session_state.validator is None:
    st.session_state.validator = get_validator_cached()

if st.session_state.processor is None:
    st.session_state.processor = get_processor_cached()

# Validate critical components
if st.session_state.memory_manager is None:
    st.error("❌ Memory system failed to initialize. Please check logs and restart.")
    st.stop()

if st.session_state.llm_factory is None:
    st.warning("⚠️ LLM factory not available. Chat features will be limited.")

# ==================== HELPER FUNCTIONS ====================

def validate_input(text: str, min_length: int, max_length: int, field_name: str) -> bool:
    """Validate user input with helpful error messages"""
    if not text or not text.strip():
        st.warning(f"⚠️ {field_name} cannot be empty")
        return False
    
    if len(text.strip()) < min_length:
        st.warning(f"⚠️ {field_name} must be at least {min_length} characters")
        return False
    
    if len(text) > max_length:
        st.warning(f"⚠️ {field_name} cannot exceed {max_length} characters")
        return False
    
    return True

def safe_retrieve_memories(
    query: str,
    limit: int,
    mode: SearchMode,
    strategy: RetrievalStrategy
) -> Optional[Any]:
    """Safely retrieve memories with proper error handling"""
    try:
        logger.info(f"🔍 Retrieving memories: query='{query[:50]}...', mode={mode.value}, strategy={strategy.value}")
        
        # Get or create retriever
        if st.session_state.retriever is None or not hasattr(st.session_state, 'retriever'):
            st.session_state.retriever = get_advanced_retrieval(st.session_state.memory_manager)
            logger.info("✅ Advanced retriever initialized")
        
        retriever = st.session_state.retriever
        
        # 🔥 STEP 3: Inject embedder into retriever
        try:
            if hasattr(retriever, 'set_embedder'):
                retriever.set_embedder(st.session_state.embedder)
                logger.info("✅ Embedder attached to retriever via set_embedder()")
            elif hasattr(retriever, 'embedder'):
                retriever.embedder = st.session_state.embedder
                logger.info("✅ Embedder assigned to retriever directly")
        except Exception as e:
            logger.warning(f"⚠️ Could not set embedder on retriever: {e}")
        
        # Configure retrieval with correct parameters
        config = RetrievalConfig(
            strategy=strategy,
            final_k=limit,
            initial_k=limit * 2,  # Get more candidates
            use_reranking=(strategy == RetrievalStrategy.RERANKED),  # ✅ Fixed parameter name
            use_graph_expansion=(strategy == RetrievalStrategy.GRAPH_EXPANDED),
            use_temporal_decay=st.session_state.use_temporal_decay
        )
        
        # Execute retrieval with timing
        start_time = datetime.now()
        result = retriever.retrieve(query=query, config=config)
        elapsed = (datetime.now() - start_time).total_seconds()
        
        # Update metrics
        st.session_state.metrics['total_queries'] += 1
        if result and hasattr(result, 'memories') and result.memories:
            st.session_state.metrics['successful_retrievals'] += 1
            logger.info(f"✅ Retrieved {len(result.memories)} memories in {elapsed:.2f}s")
        else:
            st.session_state.metrics['failed_retrievals'] += 1
            logger.warning(f"⚠️ No memories retrieved in {elapsed:.2f}s")
        
        # Update average retrieval time
        current_avg = st.session_state.metrics['avg_retrieval_time']
        total_queries = st.session_state.metrics['total_queries']
        st.session_state.metrics['avg_retrieval_time'] = (
            (current_avg * (total_queries - 1) + elapsed) / total_queries
        )
        
        return result
        
    except Exception as e:
        logger.exception(f"❌ Memory retrieval failed for query: {query}")
        st.error(f"Retrieval error: {str(e)}")
        st.session_state.metrics['failed_retrievals'] += 1
        return None

def safe_retrieve_memories_smart(
    query: str,
    limit: int
) -> Optional[Any]:
    """
    ✅ PRODUCTION-GRADE SMART RETRIEVAL
    
    This replaces safe_retrieve_memories() with intelligent search.
    
    Features:
    - Multi-strategy fusion
    - Entity + keyword + fuzzy matching
    - LLM query expansion
    - Always returns something relevant
    """
    try:
        logger.info(f"🔍 Smart retrieval: '{query[:60]}...'")
        
        start_time = datetime.now()
        
        # Use smart retrieval
        result = st.session_state.memory_manager.retrieve_memories_smart(
            query=query,
            limit=limit,
            use_smart_search=True
        )
        
        elapsed = (datetime.now() - start_time).total_seconds()
        
        # Update metrics
        st.session_state.metrics['total_queries'] += 1
        
        if result and hasattr(result, 'memories') and result.memories:
            st.session_state.metrics['successful_retrievals'] += 1
            
            # Track relevance
            avg_score = float(np.mean([m.score or 0 for m in result.memories]))
            current_avg = st.session_state.metrics['avg_relevance_score']
            total = st.session_state.metrics['total_queries']
            st.session_state.metrics['avg_relevance_score'] = (
                (current_avg * (total - 1) + avg_score) / total
            )
            
            logger.info(f"✅ Retrieved {len(result.memories)} memories in {elapsed:.2f}s (avg score: {avg_score:.2f})")
        else:
            st.session_state.metrics['failed_retrievals'] += 1
            logger.warning(f"⚠️ No memories retrieved in {elapsed:.2f}s")
        
        # Update average retrieval time
        current_avg = st.session_state.metrics['avg_retrieval_time']
        total_queries = st.session_state.metrics['total_queries']
        st.session_state.metrics['avg_retrieval_time'] = (
            (current_avg * (total_queries - 1) + elapsed) / total_queries
        )
        
        return result
        
    except Exception as e:
        logger.exception(f"❌ Smart retrieval failed: {e}")
        st.error(f"Retrieval error: {str(e)}")
        st.session_state.metrics['failed_retrievals'] += 1
        return None


def build_context_from_memories(memories: List[Any], max_memories: int = 3) -> str:
    """Build context string from retrieved memories"""
    if not memories:
        return "No previous memories found."
    
    context_parts = ["Here are relevant memories from your past interactions:"]
    
    for i, memory in enumerate(memories[:max_memories], 1):
        try:
            timestamp = memory.timestamp.strftime('%Y-%m-%d %H:%M')
            content = smart_truncate(memory.content, max_length=200)
            score = getattr(memory, 'score', 0.0)
            
            context_parts.append(
                f"\n{i}. [{timestamp}] (relevance: {score:.1%})\n   {content}"
            )
        except Exception as e:
            logger.warning(f"Error formatting memory {i}: {e}")
    
    return "\n".join(context_parts)

def get_conversation_context(chat_history: List[Dict], max_messages: int = 10) -> str:
    """Build conversation context from recent chat history"""
    if not chat_history:
        return ""
    
    recent = chat_history[-max_messages:]
    
    context_parts = ["Recent conversation:"]
    for msg in recent:
        role = msg['role'].upper()
        content = msg['content'][:200]
        context_parts.append(f"{role}: {content}")
    
    return "\n".join(context_parts)

# ==================== SIDEBAR CONFIGURATION ====================
with st.sidebar:
    st.markdown(f"## ⚙️ {Settings.APP_NAME}")
    st.caption(f"Version {Settings.APP_VERSION}")
    
    # Theme selection
    st.markdown("### 🎨 Appearance")
    col1, col2 = st.columns(2)
    
    with col1:
        theme = st.selectbox(
            "Theme",
            [Theme.DARK, Theme.LIGHT],
            format_func=lambda x: "🌙 Dark" if x == Theme.DARK else "☀️ Light",
            key="theme_selector"
        )
        st.session_state.theme = theme
    
    with col2:
        color = st.selectbox(
            "Color",
            list(ColorScheme),
            format_func=lambda x: x.value.title(),
            key="color_selector"
        )
        st.session_state.color_scheme = color
    
    st.divider()
    
    # LLM Provider
    st.markdown("### 🤖 AI Provider")
    
    available_providers = llm_config.get_available_providers()
    
    provider = st.selectbox(
        "LLM Provider",
        available_providers,
        index=available_providers.index(st.session_state.current_provider) 
              if st.session_state.current_provider in available_providers else 0,
        format_func=lambda x: llm_config.get_provider_info(x),
        help="Groq is recommended for free, fast inference",
        key="provider_selector"
    )
    
    if provider != st.session_state.current_provider:
        st.session_state.current_provider = provider
        st.rerun()
    
    st.divider()
    
    # Search configuration
    st.markdown("### 🔍 Search Settings")
    
    search_mode = st.selectbox(
        "Search Mode",
        [SearchMode.SEMANTIC, SearchMode.HYBRID, SearchMode.TEMPORAL],
        format_func=lambda x: {
            SearchMode.SEMANTIC: "🎯 Semantic (Recommended)",
            SearchMode.HYBRID: "⚡ Hybrid (Advanced)",
            SearchMode.TEMPORAL: "⏰ Temporal (Recent)"
        }.get(x, str(x)),
        help="Semantic mode uses vector similarity (most reliable)",
        key="search_mode_selector"
    )
    st.session_state.search_mode = search_mode
    
    retrieval_strategy = st.selectbox(
        "Retrieval Mode",
        [
            RetrievalStrategy.INTELLIGENT,  # ✅ Default
            RetrievalStrategy.SEMANTIC,
            RetrievalStrategy.HYBRID,
        ],
        format_func=lambda x: {
            RetrievalStrategy.INTELLIGENT: "🧠 Intelligent (Best)",
            RetrievalStrategy.SEMANTIC: "🎯 Semantic",
            RetrievalStrategy.HYBRID: "⚡ Hybrid",
        }.get(x, str(x)),
        help="Intelligent mode uses multi-strategy fusion for best results",
        key="retrieval_strategy_selector"
    )
    st.session_state.retrieval_strategy = retrieval_strategy
    
    retrieval_limit = st.slider(
        "Results",
        min_value=3,
        max_value=20,
        value=st.session_state.retrieval_limit,
        help="Number of memories to retrieve",
        key="retrieval_limit_slider"
    )
    st.session_state.retrieval_limit = retrieval_limit
    
    
    use_temporal_decay = st.checkbox(
        "Temporal Decay",
        value=st.session_state.use_temporal_decay,
        help="Boost recent memories"
    )
    st.session_state.use_temporal_decay = use_temporal_decay
    
    use_graph_expansion = st.checkbox(
        "Graph Expansion",
        value=st.session_state.use_graph_expansion,
        help="Find related memories via knowledge graph"
    )
    st.session_state.use_graph_expansion = use_graph_expansion
    
    st.divider()
    
    # Session metrics
    st.markdown("### 📊 Session Stats")
    col1, col2 = st.columns(2)
    
    with col1:
        st.metric(
            "Total Memories",
            st.session_state.metrics['total_memories']
        )
    
    with col2:
        st.metric(
            "Queries",
            st.session_state.metrics['total_queries']
        )
    
    if st.session_state.metrics['total_queries'] > 0:
        success_rate = (
            st.session_state.metrics['successful_retrievals'] / 
            st.session_state.metrics['total_queries'] * 100
        )
        
        st.metric(
            "Retrieval Success",
            f"{success_rate:.1f}%",
            delta=f"{st.session_state.metrics['successful_retrievals']} successful"
        )
        
        if st.session_state.metrics['avg_retrieval_time'] > 0:
            st.metric(
                "Avg Response Time",
                f"{st.session_state.metrics['avg_retrieval_time']:.2f}s"
            )

# Collect config
config = {
    'theme': theme,
    'color': color,
    'provider': provider,
    'search_mode': search_mode,
    'retrieval_strategy': retrieval_strategy,
    'retrieval_limit': retrieval_limit,
}

# ==================== APPLY STYLES ====================
css = get_custom_css(
    theme=config['theme'],
    color_scheme=config['color'],
    enable_animations=True,
    enable_glassmorphism=True
)
st.markdown(css, unsafe_allow_html=True)

# ==================== HEADER ====================
st.markdown(f"""
<div style="text-align: center; margin: 2rem 0;">
    <h1 class="main-header">🧠 {Settings.APP_NAME}</h1>
    <p class="sub-header">{Settings.APP_DESCRIPTION}</p>
</div>
""", unsafe_allow_html=True)

# ==================== MAIN TABS ====================
tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "💬 Chat",
    "➕ Add Memory",
    "🔍 Search",
    "📊 Analytics",
    "🕸️ Knowledge Graph"
])

# ==================== TAB 1: CHAT ====================

# In TAB 1: Chat
# ==================== TAB 1: CHAT ====================
with tab1:
    st.markdown("### 💬 Chat with Your Memories")
    
    # Display chat history
    for msg in st.session_state.chat_history[-50:]:
        with st.chat_message(msg['role']):
            st.markdown(msg['content'])
    
    # Chat input
    if prompt := st.chat_input("Ask me anything about your memories..."):
        # Validate input
        if not validate_input(prompt, 3, 500, "Query"):
            st.stop()
        
        # Add user message
        st.session_state.chat_history.append({
            'role': 'user',
            'content': prompt,
            'timestamp': datetime.now().isoformat()
        })
        
        with st.chat_message("user"):
            st.markdown(prompt)
        
        # Generate assistant response
        with st.chat_message("assistant"):
            with st.spinner("🔍 Searching memories..."):
                # ✅ USE SMART RETRIEVAL
                result = safe_retrieve_memories_smart(
                    query=prompt,
                    limit=config['retrieval_limit']
                )
                
                # Build contexts
                if result and hasattr(result, 'memories') and result.memories:
                    memory_context = build_context_from_memories(result.memories)
                    memory_count = len(result.memories)
                else:
                    memory_context = "No relevant memories found."
                    memory_count = 0
                
                conversation_context = get_conversation_context(st.session_state.chat_history, 10)
                
                # Show retrieval info
                with st.expander(f"📚 Found {memory_count} relevant memories", expanded=False):
                    if result and result.memories:
                        for i, memory in enumerate(result.memories[:5], 1):
                            methods = memory.metadata.get('retrieval_methods', [])
                            methods_str = ", ".join(methods) if methods else "standard"
                            
                            st.markdown(f"""
                            **{i}. {get_memory_type_emoji(memory.memory_type.value)} 
                            {memory.timestamp.strftime('%Y-%m-%d %H:%M')}** 
                            (Score: {getattr(memory, 'score', 0.0):.1%}, Methods: {methods_str})
                            
                            {smart_truncate(memory.content, 150)}
                            """)
                    else:
                        st.info("ℹ️ No memories found")
            
            # Generate response
            if st.session_state.llm_factory:
                with st.spinner("💭 Thinking..."):
                    try:
                        system_prompt = f"""You are {Settings.APP_NAME}, an AI assistant with access to:
1. The user's personal memories (long-term memory)
2. The current conversation (short-term memory)

CONVERSATION HISTORY:
{conversation_context}

RELEVANT MEMORIES:
{memory_context}

Guidelines:
- Use conversation history to understand context and references
- Use memories to provide personalized responses
- Be natural, helpful, and conversational
- Include dates/times when relevant
- Acknowledge when you don't have information"""
                        
                        messages = [
                            Message(MessageRole.SYSTEM, system_prompt),
                            Message(MessageRole.USER, prompt)
                        ]
                        
                        response = st.session_state.llm_factory.generate(
                            messages=messages,
                            provider=config['provider'],
                            config=GenerationConfig(
                                max_tokens=1000,
                                temperature=0.7,
                                top_p=0.9
                            )
                        )
                        
                        assistant_message = response.content
                        st.markdown(assistant_message)
                        
                        # Save to history
                        st.session_state.chat_history.append({
                            'role': 'assistant',
                            'content': assistant_message,
                            'timestamp': datetime.now().isoformat(),
                            'memories_used': memory_count
                        })
                        
                        logger.info("✅ Response generated successfully")
                        
                    except Exception as e:
                        logger.exception("❌ Failed to generate response")
                        error_msg = f"❌ Failed to generate response: {str(e)}"
                        st.error(error_msg)
                        
                        st.session_state.chat_history.append({
                            'role': 'assistant',
                            'content': error_msg,
                            'timestamp': datetime.now().isoformat()
                        })
            else:
                st.error("⚠️ LLM factory not available.")
# ==================== TAB 2: ADD MEMORY ====================
with tab2:
    st.markdown("### ➕ Add New Memory")
    
    memory_type = st.radio(
        "Memory Type",
        ["💬 Text", "🖼️ Image"],
        horizontal=True,
        key="memory_type_selector"
    )
    
    if memory_type == "💬 Text":
        text = st.text_area(
            "Content",
            height=200,
            placeholder="Enter your memory here...",
            key="text_memory_input"
        )
        
        tags = st.text_input(
            "Tags (comma-separated)",
            placeholder="vacation, family, work",
            key="tags_input"
        )
        
        priority = st.selectbox(
            "Priority",
            ["low", "medium", "high", "critical"],
            index=1,
            key="priority_selector"
        )
        
        if st.button("💾 Save Memory", type="primary", use_container_width=True):
            if not validate_input(text, 10, 10000, "Memory content"):
                st.stop()
            
            try:
                with st.spinner("💾 Saving memory..."):
                    tags_list = [t.strip() for t in tags.split(',') if t.strip()]
                    priority_enum = ConsolidationPriority(priority)
                    
                    memory = st.session_state.memory_manager.add_text_memory(
                        text=text,
                        tags=tags_list,
                        priority=priority_enum
                    )
                    
                    if memory:
                        st.session_state.metrics['total_memories'] += 1
                        st.success("✅ Memory saved successfully!")
                        st.balloons()
                        
                        with st.expander("✅ Memory Saved", expanded=True):
                            st.write(f"**ID:** `{memory.id}`")
                            st.write(f"**Content:** {memory.content}")
                            st.write(f"**Tags:** {', '.join(memory.tags) if memory.tags else 'None'}")
                        
                        logger.info(f"✅ Memory saved: {memory.id}")
                    else:
                        st.error("❌ Failed to save memory")
                    
            except Exception as e:
                logger.exception("❌ Failed to save memory")
                st.error(f"Failed to save memory: {str(e)}")
    
    elif memory_type == "🖼️ Image":
        uploaded_file = st.file_uploader(
            "Upload Image",
            type=['jpg', 'jpeg', 'png', 'gif', 'webp']
        )
        
        description = st.text_area(
            "Description (optional)",
            height=100,
            placeholder="Describe what's in the image...",
            key="image_description"
        )
        
        if uploaded_file and st.button("💾 Save Image Memory", type="primary"):
            try:
                with st.spinner("Processing image..."):
                    if st.session_state.processor:
                        result = st.session_state.processor.process_image(uploaded_file)
                        
                        if result.success:
                            memory = st.session_state.memory_manager.add_image_memory(
                                image=result.data,
                                description=description,
                                tags=["uploaded_image"]
                            )
                            
                            if memory:
                                st.session_state.metrics['total_memories'] += 1
                                st.success("✅ Image memory saved!")
                                st.balloons()
                            else:
                                st.error("Failed to save image memory")
                        else:
                            st.error(f"Image processing failed: {result.error}")
                    else:
                        st.error("Processor not available")
                        
            except Exception as e:
                logger.exception("Failed to save image memory")
                st.error(f"Error: {str(e)}")

# ==================== TAB 3: SEARCH ====================
with tab3:
    st.markdown("### 🔍 Search Memories")
    
    query = st.text_input(
        "Search Query",
        placeholder="What are you looking for?",
        key="search_query_input"
    )
    
    col1, col2 = st.columns([3, 1])
    
    with col1:
        if st.button("🔍 Search", type="primary", use_container_width=True):
            if not validate_input(query, 3, 500, "Search query"):
                st.stop()
            
            with st.spinner("🔍 Searching memories..."):
                result = safe_retrieve_memories_smart(
                    query=query,
                    limit=config['retrieval_limit']
                )
                
                if result and result.memories:
                    st.success(f"✅ Found {len(result.memories)} memories")
                    
                    for i, memory in enumerate(result.memories, 1):
                        with st.expander(
                            f"{i}. {get_memory_type_emoji(memory.memory_type.value)} "
                            f"{smart_truncate(memory.content, 60)} "
                            f"({getattr(memory, 'score', 0.0):.1%})",
                            expanded=i <= 3
                        ):
                            col_a, col_b, col_c = st.columns([2, 1, 1])
                            
                            with col_a:
                                st.write(f"**Type:** {memory.memory_type.value.title()}")
                            
                            with col_b:
                                st.write(f"**Date:** {memory.timestamp.strftime('%Y-%m-%d')}")
                            
                            with col_c:
                                st.write(f"**Score:** {getattr(memory, 'score', 0.0):.1%}")
                            
                            st.divider()
                            st.markdown("**Content:**")
                            st.write(memory.content)
                            
                            if memory.metadata:
                                with st.expander("📋 Metadata"):
                                    st.json(memory.metadata)
                            
                            if memory.tags:
                                st.write(f"**Tags:** {', '.join(memory.tags)}")
                else:
                    st.info("ℹ️ No memories found")
    
    with col2:
        if st.button("🗑️ Clear", use_container_width=True):
            st.rerun()

# ==================== TAB 4: ANALYTICS ====================
with tab4:
    st.markdown("### 📊 Analytics Dashboard")
    
    try:
        # Get memory statistics
        stats = st.session_state.memory_manager.get_memory_statistics()
        
        # Top metrics row
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.metric(
                "Total Memories",
                format_number(stats.total_memories),
                delta=f"+{st.session_state.metrics['total_memories']} this session"
            )
        
        with col2:
            st.metric(
                "Sessions",
                stats.session_count
            )
        
        with col3:
            st.metric(
                "Pending",
                stats.consolidation_pending,
                help="Memories waiting for consolidation"
            )
        
        with col4:
            memory_types = getattr(stats, 'by_type', {})
            text_count = memory_types.get('text', 0)
            st.metric(
                "Text Memories",
                text_count
            )
        
        st.divider()
        
        # Recent activity
        st.markdown("### 📅 Recent Activity")
        
        try:
            recent_memories = st.session_state.memory_manager.get_recent_memories(limit=100)
            
            if recent_memories:
                # Convert to dict format for timeline
                memories_dict = [
                    {
                        'id': m.id,
                        'content': m.content,
                        'type': m.memory_type.value,
                        'timestamp': m.timestamp.isoformat(),
                        'metadata': m.metadata or {},
                        'tags': m.tags or []
                    }
                    for m in recent_memories
                ]
                
                # Display timeline
                MemoryTimelineVisualizer.display_timeline_dashboard(memories_dict)
                
                st.divider()
                
                # Memory breakdown
                st.markdown("### 📊 Memory Breakdown")
                
                col1, col2 = st.columns(2)
                
                with col1:
                    # By type
                    type_counts = {}
                    for m in recent_memories:
                        mem_type = m.memory_type.value
                        type_counts[mem_type] = type_counts.get(mem_type, 0) + 1
                    
                    st.markdown("**By Type:**")
                    for mem_type, count in type_counts.items():
                        emoji = get_memory_type_emoji(mem_type)
                        st.write(f"{emoji} {mem_type.title()}: {count}")
                
                with col2:
                    # By recency
                    now = datetime.now()
                    today = sum(1 for m in recent_memories if (now - m.timestamp).days == 0)
                    this_week = sum(1 for m in recent_memories if (now - m.timestamp).days <= 7)
                    this_month = sum(1 for m in recent_memories if (now - m.timestamp).days <= 30)
                    
                    st.markdown("**By Recency:**")
                    st.write(f"📅 Today: {today}")
                    st.write(f"📆 This Week: {this_week}")
                    st.write(f"🗓️ This Month: {this_month}")
                
            else:
                st.info("ℹ️ No memories yet. Start adding memories to see analytics!")
        
        except Exception as e:
            logger.exception("❌ Failed to load recent memories")
            st.error(f"⚠️ Could not load recent activity: {e}")
        
        st.divider()
        
        # Session analytics
        st.markdown("### 🎯 Session Analytics")
        
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.metric(
                "Total Queries",
                st.session_state.metrics['total_queries']
            )
        
        with col2:
            if st.session_state.metrics['total_queries'] > 0:
                success_rate = (
                    st.session_state.metrics['successful_retrievals'] / 
                    st.session_state.metrics['total_queries'] * 100
                )
                st.metric(
                    "Success Rate",
                    f"{success_rate:.1f}%"
                )
        
        with col3:
            if st.session_state.metrics['avg_retrieval_time'] > 0:
                st.metric(
                    "Avg Response",
                    f"{st.session_state.metrics['avg_retrieval_time']:.2f}s"
                )
        
        # Session duration
        session_duration = datetime.now() - st.session_state.metrics['session_start']
        st.write(f"**Session Duration:** {format_duration(session_duration.total_seconds())}")
        
        st.divider()
        
        # Export options
        st.markdown("### 💾 Export Data")
        
        col1, col2 = st.columns(2)
        
        with col1:
            if st.button("📥 Export Chat History", use_container_width=True):
                if st.session_state.chat_history:
                    try:
                        export_data = create_memory_export(
                            st.session_state.chat_history,
                            export_format='json'
                        )
                        st.download_button(
                            label="⬇️ Download JSON",
                            data=export_data,
                            file_name=f"chat_history_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json",
                            mime="application/json",
                            use_container_width=True
                        )
                    except Exception as e:
                        st.error(f"Export failed: {e}")
                else:
                    st.info("No chat history to export")
        
        with col2:
            if st.button("📥 Export Memories", use_container_width=True):
                if recent_memories:
                    try:
                        memories_data = [
                            {
                                'id': m.id,
                                'content': m.content,
                                'type': m.memory_type.value,
                                'timestamp': m.timestamp.isoformat(),
                                'tags': m.tags,
                                'metadata': m.metadata
                            }
                            for m in recent_memories
                        ]
                        
                        export_data = create_memory_export(
                            memories_data,
                            export_format='json'
                        )
                        
                        st.download_button(
                            label="⬇️ Download JSON",
                            data=export_data,
                            file_name=f"memories_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json",
                            mime="application/json",
                            use_container_width=True
                        )
                    except Exception as e:
                        st.error(f"Export failed: {e}")
                else:
                    st.info("No memories to export")
        
        # Consolidation controls
        st.divider()
        st.markdown("### 🧠 Memory Management")
        
        col1, col2 = st.columns(2)
        
        with col1:
            if st.button("🔄 Consolidate Memories", use_container_width=True):
                with st.spinner("🔄 Consolidating memories..."):
                    try:
                        result = st.session_state.memory_manager.consolidate_memories(
                            min_access_count=3
                        )
                        st.success(f"✅ Consolidated {result} memories")
                        logger.info(f"✅ Consolidation completed: {result}")
                    except Exception as e:
                        logger.exception("❌ Consolidation failed")
                        st.error(f"⚠️ Consolidation failed: {e}")
        
        with col2:
            if st.button("🗑️ Clear Session Data", use_container_width=True):
                if st.button("⚠️ Confirm Clear", use_container_width=True):
                    st.session_state.chat_history = []
                    st.session_state.metrics['total_queries'] = 0
                    st.session_state.metrics['successful_retrievals'] = 0
                    st.session_state.metrics['failed_retrievals'] = 0
                    st.success("✅ Session data cleared")
                    st.rerun()
    
    except Exception as e:
        logger.exception("❌ Analytics dashboard error")
        st.error(f"⚠️ Could not load analytics: {e}")
        st.info("Try refreshing the page or check logs for details")

# ==================== TAB 5: KNOWLEDGE GRAPH ====================
with tab5:
    st.markdown("### 🕸️ Knowledge Graph Visualization")
    
    if not Settings.is_feature_enabled("graph_relationships"):
        st.warning("⚠️ Knowledge graph is disabled. Enable it in settings.")
    else:
        try:
            # Get graph store
            if hasattr(st.session_state.memory_manager, 'graph_store'):
                graph_store = st.session_state.memory_manager.graph_store
                
                # Get recent memories for graph
                recent_memories = st.session_state.memory_manager.get_recent_memories(limit=20)
                
                if recent_memories:
                    # Build graph data
                    center_node = st.selectbox(
                        "Select center node",
                        options=[m.id for m in recent_memories],
                        format_func=lambda x: smart_truncate(
                            next((m.content for m in recent_memories if m.id == x), x),
                            50
                        )
                    )
                    
                    depth = st.slider("Graph Depth", 1, 3, 2)
                    
                    # Get subgraph
                    graph_data = graph_store.get_subgraph(
                        center_node=center_node,
                        depth=depth
                    )
                    
                    if graph_data and graph_data.get('nodes'):
                        # Display using corrected API
                        GraphVisualizer.display_interactive_graph(
                            graph_data=graph_data,  # ✅ Fixed: pass as dict
                            height=600,
                            layout=GraphLayout.FORCE,
                            theme=GraphTheme.DARK if config['theme'] == Theme.DARK else GraphTheme.LIGHT
                        )
                        
                        # Stats
                        st.caption(
                            f"📊 Showing {len(graph_data['nodes'])} nodes and "
                            f"{len(graph_data['edges'])} edges"
                        )
                    else:
                        st.info("ℹ️ No graph data available for selected node")
                else:
                    st.info("ℹ️ Add more memories to see the knowledge graph")
            else:
                st.warning("⚠️ Graph store not available")
        
        except Exception as e:
            logger.exception("❌ Failed to display graph")
            st.error(f"⚠️ Could not display knowledge graph: {e}")
            
            # Show detailed error in development
            if Settings.ENVIRONMENT == 'development':
                with st.expander("🐛 Debug Info"):
                    st.code(traceback.format_exc())

# ==================== FOOTER ====================
st.divider()

col1, col2, col3 = st.columns([1, 2, 1])

with col2:
    st.markdown(f"""
    <div style="text-align: center; color: var(--text-tertiary); padding: 1rem 0;">
        <p style="margin: 0; font-size: 0.875rem;">
            {Settings.APP_NAME} v{Settings.APP_VERSION} | 
            Environment: {Settings.ENVIRONMENT} | 
            Provider: {config['provider'].title()}
        </p>
        <p style="margin: 0.5rem 0 0 0; font-size: 0.75rem;">
            Session: {st.session_state.metrics['session_start'].strftime('%Y-%m-%d %H:%M:%S')} | 
            Embedder: {st.session_state.embedder.__class__.__name__ if st.session_state.embedder else 'N/A'}
        </p>
    </div>
    """, unsafe_allow_html=True)

# ==================== CLEANUP ON EXIT ====================

def cleanup():
    """
    Cleanup function called on app shutdown.
    
    Ensures all resources are properly released:
    - Closes database connections
    - Flushes logs
    - Saves session state if needed
    """
    try:
        logger.info("🧹 Starting cleanup...")
        
        # Close all memory managers
        close_all_managers()
        
        # Flush logs
        for handler in logging.getLogger().handlers:
            handler.flush()
        
        logger.info("✅ Cleanup completed successfully")
        
    except Exception as e:
        logger.exception(f"❌ Error during cleanup: {e}")

# Register cleanup function
atexit.register(cleanup)

# ==================== DEBUG INFO (Development Only) ====================
if Settings.ENVIRONMENT == 'development':
    with st.sidebar:
        with st.expander("🐛 Debug Info (Dev Only)", expanded=False):
            st.markdown("### Session State")
            st.json({
                'user_id': st.session_state.user_id,
                'memory_manager_initialized': st.session_state.memory_manager is not None,
                'embedder_initialized': st.session_state.embedder is not None,
                'embedder_type': type(st.session_state.embedder).__name__ if st.session_state.embedder else None,
                'llm_factory_initialized': st.session_state.llm_factory is not None,
                'chat_history_length': len(st.session_state.chat_history),
                'metrics': {
                    k: v.isoformat() if isinstance(v, datetime) else v
                    for k, v in st.session_state.metrics.items()
                }
            })
            
            st.markdown("### Configuration")
            st.json({
                'app_name': Settings.APP_NAME,
                'app_version': Settings.APP_VERSION,
                'environment': Settings.ENVIRONMENT,
                'default_provider': Settings.DEFAULT_LLM_PROVIDER.value,
                'vector_dim': Settings.vector_config.vector_dim,
                'graph_enabled': Settings.is_feature_enabled("graph_relationships")
            })
            
            st.markdown("### Current Config")
            st.json(config)
            
            # Test embedder consistency
            if st.button("🧪 Test Embedder"):
                try:
                    test_embedding = st.session_state.embedder.embed_text("test")
                    st.success(f"✅ Embedder working! Dimension: {len(test_embedding)}")
                except Exception as e:
                    st.error(f"❌ Embedder test failed: {e}")

# ==================== END OF APPLICATION ====================
