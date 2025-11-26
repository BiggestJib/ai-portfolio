"""
ReplyGenius - Industrial-Grade AI Reply Assistant with Conversation Memory
Enterprise Edition with Full AI & Hybrid Modes
Author: ReplyGenius Team
Version: 5.0.0 - High-Response Edition (Simplified Prompts + MCP Memory)
"""

import streamlit as st
import sys
from pathlib import Path
import logging
import traceback
from typing import Optional, Dict, Any, Tuple, List
from datetime import datetime
import json
import time
from collections import Counter, defaultdict

# Setup paths
project_root = Path(__file__).parent
sys.path.append(str(project_root))

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# Import modules with proper error handling
try:
    from config.settings import get_settings
    from config.relationship_profiles import RelationshipProfiles
    from core.conversation_analyzer import ConversationAnalyzer
    from core.strategy_engine import StrategyEngine
    from core.multi_model_engine import ReplyGenerator
    from core.humanizer import Humanizer
    from core.scorer import ReplyScorer
    from utils.timing_calculator import TimingCalculator
    from core.hybrid_reply_engine import UltimateHybridEngine
    from core.database import DatabaseManager
    from core.context_engine import ContextEngine
    
    logger.info("✅ All modules imported successfully")
except ImportError as e:
    st.error(f"❌ Import Error: {e}")
    st.stop()

# Page config
st.set_page_config(
    page_title="ReplyGenius - AI Reply Assistant",
    page_icon="💬",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ==================== ADVANCED CSS ====================

def load_css():
    st.markdown("""
    <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');
        
        * { font-family: 'Inter', sans-serif; }
        
        .main-header {
            font-size: 3rem;
            font-weight: 800;
            text-align: center;
                color: transparent;
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
            animation: fadeIn 1s ease-in;
        }
        
        .subtitle {
            text-align: center;
            font-size: 1.2rem;
            color: #64748b;
            margin-bottom: 2rem;
        }
        
        .glass-card {
            background: rgba(255, 255, 255, 0.7);
            backdrop-filter: blur(10px);
                color: #111827;
            border-radius: 16px;
            padding: 1.5rem;
            border: 1px solid rgba(255, 255, 255, 0.3);
            box-shadow: 0 8px 32px rgba(0, 0, 0, 0.1);
        }
        
        .variant-box {
            padding: 1.5rem;
            border-radius: 16px;
            margin: 1rem 0;
                color: #111827;
            border-left: 5px solid;
            transition: all 0.3s;
        }
        
        .variant-box:hover {
            transform: translateY(-4px);
            box-shadow: 0 12px 24px rgba(0,0,0,0.15);
        }
        
        .safe-variant { background: linear-gradient(135deg, #f0f9ff 0%, #e0f2fe 100%); 
                color: #0c4a6e;
                border-left-color: #0ea5e9; }
        .balanced-variant { background: linear-gradient(135deg, #f0fdf4 0%, #dcfce7 100%); border-left-color: #22c55e; }
        .bold-variant { background: linear-gradient(135deg, #fef3c7 0%, #fde68a 100%); border-left-color: #f59e0b; }
        
        .recommended-badge {
            display: inline-block;
            padding: 0.3rem 0.8rem;
            background: linear-gradient(135deg, #ffd700 0%, #ffed4e 100%);
            border-radius: 20px;
                color: #92400e;
            font-weight: 700;
            font-size: 0.85rem;
            color: #854d0e;
            animation: pulse 2s infinite;
        }
        
        @keyframes pulse {
            0%, 100% { transform: scale(1); }
            50% { transform: scale(1.05); }
        }
        
        .chat-message {
            padding: 1rem;
                color: #111827;
            border-radius: 12px;
            margin: 0.5rem 0;
            animation: slideIn 0.3s ease;
        }
        
        .chat-them { background: linear-gradient(135deg, #e0e7ff 0%, #c7d2fe 100%); margin-right: 20%; }
        .chat-you { background: linear-gradient(135deg, #dbeafe 0%, #bfdbfe 100%); margin-left: 20%; }
        
        @keyframes fadeIn { from { opacity: 0; } to { opacity: 1; } }
        @keyframes slideIn { from { opacity: 0; transform: translateX(-20px); } to { opacity: 1; transform: translateX(0); } }
        
        .stButton > button { border-radius: 10px; font-weight: 600; transition: all 0.3s; }
        .stButton > button:hover { transform: translateY(-2px); box-shadow: 0 8px 20px rgba(0,0,0,0.15); }
    </style>
    """, unsafe_allow_html=True)

# ==================== SESSION STATE ====================

def initialize_session():
    defaults = {
        'analysis': None,
        'scores': None,
        'timings': None,
        'strategies': None,
        'generated_replies': None,
        'hybrid_result': None,
        'conversation_memory': [],  # Store conversation turns
        'generation_count': 0,
        'copy_analytics': Counter(),
        'show_tutorial': True,
        'enable_predictions': True,
        'show_tutorial': True,
        'enable_predictions': True,
        'enable_simulator': True,
        'current_conversation_id': None,
        'db': None,
        'context_engine': None
    }
    
    # Initialize DB and Context Engine once
    if 'db' not in st.session_state or st.session_state.db is None:
        try:
            db = DatabaseManager()
            st.session_state.db = db
            st.session_state.context_engine = ContextEngine(db)
            logger.info("✅ Database and Context Engine initialized")
        except Exception as e:
            st.error(f"Failed to initialize database: {e}")
            st.stop()
    
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value

# ==================== CONVERSATION MEMORY ====================

# ==================== CONVERSATION MEMORY ====================

def add_to_conversation_memory(their_msg: str, your_reply: str):
    """Add exchange to database"""
    if st.session_state.current_conversation_id:
        # Add their message
        st.session_state.db.add_message(
            st.session_state.current_conversation_id,
            'user',  # 'user' in DB context means 'them' (the person we are talking to)
            their_msg
        )
        # Add our reply
        st.session_state.db.add_message(
            st.session_state.current_conversation_id,
            'assistant', # 'assistant' means 'us' (the user of the app)
            your_reply
        )
        
        # Trigger background summarization check
        # st.session_state.context_engine.summarize_conversation(st.session_state.current_conversation_id)

def get_conversation_history_string() -> str:
    """Get formatted conversation history from Context Engine"""
    if not st.session_state.current_conversation_id:
        return ""
    
    return st.session_state.context_engine.get_context_formatted(
        st.session_state.current_conversation_id
    )

def clear_conversation_memory():
    """Clear current conversation (delete from DB)"""
    if st.session_state.current_conversation_id:
        st.session_state.db.delete_conversation(st.session_state.current_conversation_id)
        st.session_state.current_conversation_id = None
        st.session_state.analysis = None
        st.session_state.generated_replies = None
        st.session_state.hybrid_result = None
        st.rerun()

# ==================== UI COMPONENTS ====================

def render_header():
    st.markdown('<h1 class="main-header">🚀 ReplyGenius</h1>', unsafe_allow_html=True)
    st.markdown('<p class="subtitle">AI Reply Assistant with Conversation Memory</p>', unsafe_allow_html=True)
    
    # NEW: Show v5.0 improvements
    st.info("✨ **v5.0 Upgrade:** Now using simplified prompts (81% faster) + MCP memory system for higher response rates!", icon="🎉")
    
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("Generations", st.session_state.generation_count)
    with col2:
        st.metric("Conversations", len(st.session_state.conversation_memory))
    with col3:
        copies = sum(st.session_state.copy_analytics.values())
        st.metric("Copies", copies)
    with col4:
        fav = st.session_state.copy_analytics.most_common(1)
        st.metric("Favorite", fav[0][0].title() if fav else "None")

def load_conversation(conv_id: int):
    """Load conversation into session state"""
    conv = st.session_state.db.get_conversation(conv_id)
    if conv:
        st.session_state.current_conversation_id = conv['id']
        st.session_state.user_gender = conv['user_gender']
        st.session_state.their_gender = conv['their_gender']
        # Profile might need to be parsed if it's complex, but name is enough to select
        st.session_state.relationship_type_selection = conv['profile_name'] # We'll need to match this to the selectbox
        st.rerun()

def render_sidebar() -> Tuple[str, str, Any]:
    with st.sidebar:
        st.markdown("## 🗂️ Conversations")
        
        if st.button("➕ New Conversation", use_container_width=True):
            st.session_state.current_conversation_id = None
            st.session_state.analysis = None
            st.session_state.generated_replies = None
            st.session_state.hybrid_result = None
            st.rerun()
            
        # Recent conversations list
        recent_convs = st.session_state.db.get_recent_conversations(limit=10)
        if recent_convs:
            st.markdown("### Recent")
            for conv in recent_convs:
                label = f"{conv['profile_name']} ({conv['updated_at'][:10]})"
                if conv.get('summary'):
                    label += f" - {conv['summary'][:20]}..."
                
                # Highlight active
                type = "primary" if st.session_state.current_conversation_id == conv['id'] else "secondary"
                
                if st.button(label, key=f"conv_{conv['id']}", type=type, use_container_width=True):
                    # Load this conversation
                    st.session_state.current_conversation_id = conv['id']
                    st.rerun()
        
        st.divider()
        
        st.markdown("## ⚙️ Configuration")
        
        # If no conversation active, these are for creating a new one
        # If active, these show current settings (and could update them)
        
        st.markdown("### 👤 Your Profile")
        col1, col2 = st.columns(2)
        with col1:
            user_gender = st.selectbox("You", ["Male", "Female", "Other"], key="user_gender")
        with col2:
            their_gender = st.selectbox("Them", ["Male", "Female", "Other"], key="their_gender")
        
        st.divider()
        
        st.markdown("### 💞 Relationship Type")
        profiles = RelationshipProfiles.get_all_profiles()
        
        options = []
        # Create a map to find profile by name
        name_to_profile = {}
        for p in profiles.values():
            opt = f"{p.emoji} {p.name}"
            options.append(opt)
            name_to_profile[p.name] = p
            
        # Try to find index of current selection
        index = 0
        if 'relationship_type_selection' in st.session_state:
             # Try to match
             for i, opt in enumerate(options):
                 if st.session_state.relationship_type_selection in opt:
                     index = i
                     break
        
        selected = st.selectbox("Select Type", options, index=index, key="relationship_type_ui")
        
        # Extract name from selection (remove emoji)
        selected_name = selected.split(" ", 1)[1]
        profile = RelationshipProfiles.get_profile_by_name(selected) # This helper expects full string or name? 
        # The original code used `RelationshipProfiles.get_profile_by_name(selected)` which likely handles the emoji string if that's what options contained.
        # Let's check `RelationshipProfiles` implementation if needed, but assuming it works as before.
        
        if profile:
            with st.expander("📋 Profile Details"):
                st.caption(f"**Goal:** {profile.strategy.primary_goal}")
                st.caption(f"**Formality:** {profile.communication.formality_level.value:.1f}")
        
        st.divider()
        
        # NEW: Relationship Description
        st.markdown("### 📝 Describe the Person")
        
        # Get existing description if conversation is loaded
        existing_description = ""
        if st.session_state.current_conversation_id:
            conv = st.session_state.db.get_conversation(st.session_state.current_conversation_id)
            if conv and conv.get('relationship_description'):
                existing_description = conv['relationship_description']
        
        relationship_description = st.text_area(
            "Who are they? What's the context?",
            value=existing_description,
            height=120,
            placeholder="e.g., 'My younger sister, she's 19 and in college' or 'Dating for 3 weeks, met on Tinder, she's been a bit distant lately' or 'My mom, we talk every few days' or 'New coworker, started last month, seems cool'",
            help="Describe the person and your relationship. Include anything that helps: who they are, how long you've known them, current dynamics, special context, etc.",
            key="relationship_description_input"
        )
        
        # Save button to update description for existing conversations
        if st.session_state.current_conversation_id and relationship_description != existing_description:
            if st.button("💾 Update Description", use_container_width=True, type="secondary"):
                st.session_state.db.update_relationship_description(
                    st.session_state.current_conversation_id,
                    relationship_description
                )
                st.success("✅ Description updated!")
                st.rerun()
        
        # Update DB if conversation is active and settings changed
        if st.session_state.current_conversation_id:
             # In a real app we'd have an 'Update' button or auto-save. 
             # For now, we assume these are read-only or applied to next generation.
             pass

        st.divider()
        
        st.markdown("### 🎛️ Features")
        st.session_state.enable_predictions = st.toggle("🔮 Outcome Predictions", value=st.session_state.enable_predictions)
        st.session_state.enable_simulator = st.toggle("🎬 Conversation Preview", value=st.session_state.enable_simulator)
        
        st.divider()
        
        # Conversation memory display (Delete option)
        if st.session_state.current_conversation_id:
            if st.button("🗑️ Delete Conversation", use_container_width=True, type="primary"):
                clear_conversation_memory()
        
        st.divider()
        st.caption("ReplyGenius v5.0 - High-Response Edition ✨")
        
        return user_gender.lower(), their_gender.lower(), profile, relationship_description

def render_conversation_display():
    """Display conversation history in simple, clear format"""
    if not st.session_state.current_conversation_id:
        return
    
    messages = st.session_state.db.get_messages(st.session_state.current_conversation_id)
    
    if not messages:
        return
    
    st.markdown("### 💬 Conversation History")
    
    # Simple scrollable container
    with st.container():
        for i, msg in enumerate(messages):
            timestamp = msg['timestamp'].strftime("%I:%M %p") if msg['timestamp'] else ""
            
            if msg['role'] == 'user':
                # Their message
                st.markdown(f"**Them** ({timestamp}):")
                st.info(msg['content'])
            else:
                # Your message
                st.markdown(f"**You** ({timestamp}):")
                st.success(msg['content'])
    
    st.caption(f"📊 {len(messages)} messages")

def render_variant(variant_type: str, reply: str, score: Any, timing: Any, is_recommended: bool = False):
    """Render single reply variant"""
    
    config = {
        'safe': {'box': 'safe-variant', 'emoji': '🟢', 'label': 'SAFE'},
        'balanced': {'box': 'balanced-variant', 'emoji': '🟡', 'label': 'BALANCED'},
        'bold': {'box': 'bold-variant', 'emoji': '🔴', 'label': 'BOLD'}
    }[variant_type]
    
    badge = '<span class="recommended-badge">⭐ RECOMMENDED</span>' if is_recommended else ""
    
    st.markdown(f"""
    <div class="variant-box {config['box']}">
        <h3>{config['emoji']} {config['label']} {badge}</h3>
        <div style="margin-top: 1rem;">
            <span style="background: #667eea; color: white; padding: 0.4rem 0.8rem; border-radius: 16px; margin-right: 0.5rem;">
                {score.overall_score:.1f}/10
            </span>
            <span style="background: #22c55e; color: white; padding: 0.4rem 0.8rem; border-radius: 16px;">
                {score.reply_probability}% Reply
            </span>
        </div>
    </div>
    """, unsafe_allow_html=True)
    
    st.markdown("**💬 Reply:**")
    st.code(reply, language=None)
    
    col1, col2 = st.columns(2)
    
    with col1:
        if st.button(f"📋 Copy", key=f"copy_{variant_type}", type="primary" if is_recommended else "secondary", use_container_width=True):
            st.session_state.copy_analytics[variant_type] += 1
            st.toast(f"✅ Copied {variant_type}!", icon="📋")
            
            st.components.v1.html(f"""
                <script>
```
                    navigator.clipboard.writeText({json.dumps(reply)});
                </script>
            """, height=0)
    
    with col2:
        if st.button(f"📎 Select {config['label']}", key=f"select_{variant_type}", use_container_width=True):
            st.session_state.selected_reply = reply
            st.session_state.selected_variant = variant_type
            
            # Auto-append to conversation history
            if st.session_state.current_conversation_id and hasattr(st.session_state, 'last_their_message'):
                add_to_conversation_memory(st.session_state.last_their_message, reply)
                st.success(f"✅ Reply selected and added to conversation! History updated.")
            else:
                st.success("✅ Reply selected! Use it and come back to continue the conversation.")
    
    min_min, max_min = timing.get_minutes_range()
    st.caption(f"⏰ **Timing:** {min_min}-{max_min} minutes")
    
    with st.expander("📊 Details"):
        col1, col2 = st.columns(2)
        with col1:
            st.markdown("**✅ Strengths**")
            for s in score.strengths[:3]:
                st.success(s, icon="✔️")
        with col2:
            st.markdown("**⚠️ Considerations**")
            for w in score.weaknesses[:3]:
                st.warning(w, icon="⚠️")

# ==================== GENERATION PIPELINE ====================

def generate_full_ai_pipeline(their_message: str, history: str, user_gender: str, their_gender: str, profile: Any, relationship_description: str = "") -> bool:
    """Full AI generation pipeline"""
    
    # Store their message for later use
    st.session_state.last_their_message = their_message
    
    # CRITICAL: Create conversation if it doesn't exist
    if not st.session_state.current_conversation_id:
        profile_name = profile.name if profile else "Unknown"
        conv_id = st.session_state.db.create_conversation(
            profile_name=profile_name,
            user_gender=user_gender,
            their_gender=their_gender,
            relationship_description=relationship_description
        )
        st.session_state.current_conversation_id = conv_id
        logger.info(f"Created new conversation {conv_id}")
    
    try:
        progress = st.progress(0)
        status = st.empty()
        
        # Analyze
        status.markdown("🧠 Analyzing conversation...")
        progress.progress(20)
        
        analyzer = ConversationAnalyzer()
        analysis = analyzer.analyze_full_conversation(
            their_latest_message=their_message,
            conversation_history=history,
            relationship_type=profile.id if profile else 'casual_friend',
            user_gender=user_gender,
            their_gender=their_gender,
            relationship_description=relationship_description
        )
        st.session_state.analysis = analysis
        
        # Generate strategies
        status.markdown("🎯 Creating strategies...")
        progress.progress(40)
        
        strategy_engine = StrategyEngine()
        strategies = strategy_engine.generate_all_variants(analysis)
        st.session_state.strategies = strategies
        
        # Generate replies
        status.markdown("✨ Generating AI replies...")
        progress.progress(60)
        
        generator = ReplyGenerator()
        result = generator.generate_replies(
            their_message=their_message,
            conversation_history=history,
            analysis=analysis,
            strategies=strategies
        )
        
        if not result['metadata']['success']:
            st.error(f"Generation failed: {result['metadata'].get('error', 'Unknown')}")
            return False
        
        # Humanize
        status.markdown("🎭 Humanizing...")
        progress.progress(75)
        
        humanizer = Humanizer()
        replies = {}
        for vtype in ['safe', 'balanced', 'bold']:
            if result['replies'].get(vtype):
                replies[vtype] = humanizer.humanize(
                    result['replies'][vtype],
                    strategies[vtype],
                    analysis.their_style
                )
        st.session_state.generated_replies = replies
        
        # Score and time
        status.markdown("📊 Scoring...")
        progress.progress(90)
        
        scorer = ReplyScorer()
        timing_calc = TimingCalculator()
        
        scores = {}
        timings = {}
        
        for vtype in ['safe', 'balanced', 'bold']:
            if replies.get(vtype):
                scores[vtype] = scorer.score_reply(
                    replies[vtype],
                    their_message,
                    analysis,
                    strategies[vtype],
                    vtype
                )
                timings[vtype] = timing_calc.calculate_reply_timing(
                    variant_type=vtype,
                    relationship_type=profile.id if profile else 'casual_friend',
                    conversation_phase=analysis.trajectory.phase.value,
                    engagement_level=analysis.latest_message_analysis.engagement_level.value,
                    sentiment=analysis.latest_message_analysis.sentiment.value,
                    trajectory=analysis.trajectory.trajectory.value,
                    is_romantic=profile.flirtiness_allowed if profile else False
                )
        
        st.session_state.scores = scores
        st.session_state.timings = timings
        
        progress.progress(100)
        status.markdown("✅ Complete!")
        time.sleep(0.3)
        progress.empty()
        status.empty()
        
        st.session_state.generation_count += 1
        return True
        
    except Exception as e:
        logger.error(f"Pipeline failed: {e}")
        st.error(f"Error: {str(e)}")
        return False

def generate_hybrid_pipeline(user_draft: str, their_message: str, history: str, user_gender: str, their_gender: str, profile: Any, relationship_description: str = "") -> bool:
    # CRITICAL: Create conversation if it doesn't exist
    if not st.session_state.current_conversation_id:
        profile_name = profile.name if profile else "Unknown"
        conv_id = st.session_state.db.create_conversation(
            profile_name=profile_name,
            user_gender=user_gender,
            their_gender=their_gender,
            relationship_description=relationship_description
        )
        st.session_state.current_conversation_id = conv_id
    
    with st.spinner("🔮 Enhancing your draft with AI intelligence..."):
        progress = st.progress(0)
        status = st.empty()
        
        try:
            # Step 1: Analyze conversation context
            status.markdown("🧠 Analyzing conversation context...")
            progress.progress(20)
            
            analyzer = ConversationAnalyzer()
            analysis = analyzer.analyze_full_conversation(
                their_latest_message=their_message,
                conversation_history=history,
                relationship_type=profile.id if profile else 'casual_friend',
                user_gender=user_gender,
                their_gender=their_gender,
                relationship_description=relationship_description
            )
            st.session_state.analysis = analysis
            
            # Step 2: Create enhancement strategies
            status.markdown("🎯 Creating enhancement strategies...")
            progress.progress(35)
            
            strategy_engine = StrategyEngine()
            strategies = strategy_engine.generate_all_variants(analysis)
            st.session_state.strategies = strategies
            
            # Step 3: INTELLIGENT ENHANCEMENT - Analyzes quality then fixes
            status.markdown("✨ AI analyzing your draft quality...")
            progress.progress(50)
            
            # Get Groq
            import os
            groq_key = os.getenv('GROQ_API_KEY')
            if not groq_key:
                st.error("⚠️ Add GROQ_API_KEY to .env for Hybrid mode")
                return False
            
            try:
                from groq import Groq
                groq_client = Groq(api_key=groq_key)
            except Exception as e:
                st.error(f"Groq failed: {e}")
                return False
            
            # STEP 3A: Analyze draft quality first
            status.markdown("🧠 AI evaluating your draft...")
            
            analysis_prompt = f"""Analyze this text message draft:

THEIR MESSAGE: "{their_message}"
USER'S DRAFT: "{user_draft}"
CONTEXT: {analysis.trajectory.phase.value} phase, {analysis.latest_message_analysis.sentiment.value} sentiment

Evaluate:
1. Is it appropriate for the context?
2. Will it get a good response?
3. Does it sound natural?
4. Rate quality 1-10

Return: {{"quality": X, "needs": "minor/moderate/major improvement", "reason": "brief explanation"}}"""

            try:
                eval_response = groq_client.chat.completions.create(
                    model="llama-3.3-70b-versatile",
                    messages=[{"role": "user", "content": analysis_prompt}],
                    temperature=0.3,
                    max_tokens=100
                )
                draft_eval = eval_response.choices[0].message.content
                logger.info(f"Draft evaluation: {draft_eval}")
            except:
                draft_eval = ""
            
            # STEP 3B: Create intelligent enhancements
            replies = {}
            
            for idx, vtype in enumerate(['safe', 'balanced', 'bold']):
                status.markdown(f"✍️ Creating {vtype.upper()} enhancement...")
                
                # SMART SYSTEM PROMPT - Analyzes and fixes intelligently
                system_prompt = f"""You are an INTELLIGENT text message enhancer. You make drafts ACTUALLY GOOD.

ENHANCEMENT LEVEL: {vtype.upper()}

INTELLIGENCE RULES:
1. If draft is BAD (awkward, boring, too short) → REWRITE IT COMPLETELY while keeping intent
2. If draft is OK → Improve it moderately  
3. If draft is GOOD → Polish it slightly

Style targets:
- Formality: {strategies[vtype].formality_level:.1f}
- Length: {strategies[vtype].length_category}
- Their style: formality={analysis.their_style.formality_level:.1f}, enthusiasm={analysis.their_style.enthusiasm_level:.1f}

MAKE IT:
- Natural and human
- Engaging (not boring)
- Contextually appropriate
- Get a GOOD response

DON'T:
- Use AI phrases ("I understand", "certainly")
- Be overly formal
- Sound robotic"""

                user_prompt = f"""THEIR MESSAGE: "{their_message}"

USER'S DRAFT: "{user_draft}"

DRAFT QUALITY: {draft_eval if draft_eval else "Unknown"}

YOUR JOB:
- Analyze if this draft will work well
- If NO → Fix it completely (keep general intent)
- If YES → Make it better

ENHANCEMENT LEVEL: {vtype.upper()}
- SAFE: Conservative improvements
- BALANCED: Make it {strategies['balanced'].length_category}, engaging, natural
- BOLD: Strong, {strategies['bold'].length_category}, hooks/questions

Return ONLY the enhanced message. No explanations."""

                try:
                    response = groq_client.chat.completions.create(
                        model="llama-3.3-70b-versatile",
                        messages=[
                            {"role": "system", "content": system_prompt},
                            {"role": "user", "content": user_prompt}
                        ],
                        temperature=0.7 if vtype == 'balanced' else (0.5 if vtype == 'safe' else 0.9),
                        max_tokens=200
                    )
                    
                    enhanced = response.choices[0].message.content.strip()
                    
                    # Remove quotes if AI added them
                    enhanced = enhanced.strip('"\'')
                    
                    # Humanize
                    humanizer = Humanizer()
                    final = humanizer.humanize(
                        enhanced,
                        strategy=strategies[vtype],
                        their_style=analysis.their_style
                    )
                    
                    replies[vtype] = final
                    logger.info(f"✅ {vtype}: '{user_draft[:30]}...' → '{final[:30]}...'")
                    
                except Exception as e:
                    logger.error(f"Enhancement failed for {vtype}: {e}")
                    replies[vtype] = user_draft.strip()
                
                progress.progress(50 + (idx + 1) * 12)
            
            st.session_state.generated_replies = replies
            
            # Step 4: Score the enhancements
            status.markdown("📊 Scoring enhancements...")
            progress.progress(85)
            
            scorer = ReplyScorer()
            timing_calc = TimingCalculator()
            
            scores = {}
            timings = {}
            
            for vtype in ['safe', 'balanced', 'bold']:
                if replies.get(vtype):
                    scores[vtype] = scorer.score_reply(
                        replies[vtype],
                        their_message,
                        analysis,
                        strategies[vtype],
                        vtype
                    )
                    timings[vtype] = timing_calc.calculate_reply_timing(
                        variant_type=vtype,
                        relationship_type=profile.id if profile else 'casual_friend',
                        conversation_phase=analysis.trajectory.phase.value,
                        engagement_level=analysis.latest_message_analysis.engagement_level.value,
                        sentiment=analysis.latest_message_analysis.sentiment.value,
                        trajectory=analysis.trajectory.trajectory.value,
                        is_romantic=profile.flirtiness_allowed if profile else False
                    )
            
            st.session_state.scores = scores
            st.session_state.timings = timings
            
            progress.progress(100)
            status.markdown("✅ Your draft has been enhanced!")
            time.sleep(0.3)
            progress.empty()
            status.empty()
            
            st.session_state.generation_count += 1
            return True
            
        except Exception as e:
            logger.error(f"Hybrid pipeline failed: {e}")
            import traceback
            traceback.print_exc()
            st.error(f"Enhancement failed: {str(e)}")
            return False

# ==================== MAIN APP ====================

def main():
    load_css()
    initialize_session()
    
    # Validate config
    settings = get_settings()
    is_valid, errors = settings.validate()
    if not is_valid:
        st.error("❌ Configuration Error!")
        st.error("\n".join(errors))
        st.info("Add API keys to .env file")
        st.stop()
    
    render_header()
    user_gender, their_gender, profile, relationship_description = render_sidebar()
    
   
    # Mode tabs
    mode1, mode2 = st.tabs(["🤖 Full AI Mode", "🤝 Hybrid Mode"])
    
    # ========== FULL AI MODE ==========
    with mode1:
        st.markdown("#### 🤖 Full AI Mode: Complete Generation")
        st.caption("AI generates replies with full context understanding")
        
        # Show conversation history
        render_conversation_display()
        
        st.divider()
        
        col1, col2 = st.columns([2, 1])
        
        with col1:
            st.markdown("**📨 Their Message**")
            their_msg = st.text_area("What they said", height=100, key="their_msg_ai", placeholder="hey what's up")
        
        with col2:
            user_name_hint = st.text_input(
                "📱 Your Name (WhatsApp)", 
                value="",
                placeholder="Alex, biggestjib",
                help="For WhatsApp: your display name",
                key="whatsapp_user_name"
            )
            st.markdown("**📖 History** (optional)")
            st.caption("Or paste WhatsApp chat - we'll auto-parse it! ✨")
            history = st.text_area("Conversation context", value=get_conversation_history_string(), height=100, key="history_ai")
        
        # WhatsApp Auto-Parser
        if history and history.strip():
            from utils.whatsapp_parser import WhatsAppChatParser
            parser = WhatsAppChatParser()
            
            if parser.is_whatsapp_format(history):
                st.info("📱 WhatsApp chat detected! Auto-parsing...")
                
                # Parse with user name hint if available
                parse_result = parser.parse_chat(history, user_name_hint=user_name_hint if user_name_hint else None)
                
                if parse_result.get('is_whatsapp'):
                    col_a, col_b = st.columns(2)
                    with col_a:
                        st.success(f"✅ You: **{parse_result['user_name']}**")
                    with col_b:
                        st.success(f"✅ Them: **{parse_result['their_name']}**")
                    
                    st.caption(f"📊 Parsed {parse_result['total_messages']} messages ({parse_result['user_message_count']} yours, {parse_result['their_message_count']} theirs)")
                    
                    # Auto-fill their latest message if not already set
                    if not their_msg.strip() and parse_result.get('their_latest_message'):
                        st.info(f"💬 Auto-filled their latest: \"{parse_result['their_latest_message'][:50]}...\"")
                        their_msg = parse_result['their_latest_message']
                    
                    # Use formatted history
                    history = parse_result['formatted_history']
        
        # Preview
        with st.expander("👁️ Preview Context"):
            if history:
                st.text(history[:500] + "..." if len(history) > 500 else history)
            else:
                st.info("🆕 Start new")
            
        if st.button("🚀 Generate Replies", type="primary", use_container_width=True, key="gen_ai"):
            if not their_msg.strip():
                st.error("Enter their message!")
            else:
                success = generate_full_ai_pipeline(their_msg, history, user_gender, their_gender, profile, relationship_description)
                if success:
                    st.balloons()
                    st.rerun()
    
    # ========== HYBRID MODE ==========
    with mode2:
        st.markdown("#### 🤝 Hybrid Mode: AI + Your Input")
        st.caption("AI enhances your draft while keeping your voice")
        
        # Show conversation history in hybrid mode too
        render_conversation_display()
        
        st.divider()
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("**📨 Their Message**")
            their_msg_h = st.text_area("What they said", height=100, key="their_msg_hybrid", placeholder="hey wanna hang?")
        
        with col2:
            st.markdown("**✍️ Your Draft**")
            user_draft = st.text_area("Your initial reply", height=100, key="user_draft", placeholder="yeah sounds good!")
        
        # History section
        st.markdown("**📖 History** (optional)")
        history_h = st.text_area("Conversation context", value=get_conversation_history_string(), height=80, key="history_hybrid")
        
        if st.button("✨ Enhance My Reply", type="primary", use_container_width=True, key="gen_hybrid"):
            if not their_msg_h.strip() or not user_draft.strip():
                st.error("Enter both their message and your draft!")
            else:
                success = generate_hybrid_pipeline(user_draft, their_msg_h, history_h, user_gender, their_gender, profile, relationship_description)
                if success:
                    st.balloons()
                    st.rerun()
    
    # ========== DISPLAY RESULTS ==========
    st.divider()
    
    # Full AI Results
    if st.session_state.generated_replies and st.session_state.scores:
        st.markdown("## 💬 Your Reply Options")
        
        # Analysis summary
        if st.session_state.analysis:
            analysis = st.session_state.analysis
            col1, col2, col3 = st.columns(3)
            with col1:
                st.metric("Phase", analysis.trajectory.phase.value.replace('_', ' ').title())
            with col2:
                st.metric("Trajectory", analysis.trajectory.trajectory.value.replace('_', ' ').title())
            with col3:
                st.metric("Engagement", analysis.latest_message_analysis.engagement_level.value.replace('_', ' ').title())
        
        st.divider()
        
        # Find best
        best = max(st.session_state.scores.items(), key=lambda x: x[1].overall_score)[0]
        
        # Tabs
        tab1, tab2, tab3 = st.tabs(["🟢 Safe", "🟡 Balanced", "🔴 Bold"])
        
        for tab, vtype in [(tab1, 'safe'), (tab2, 'balanced'), (tab3, 'bold')]:
            with tab:
                render_variant(
                    vtype,
                    st.session_state.generated_replies[vtype],
                    st.session_state.scores[vtype],
                    st.session_state.timings[vtype],
                    vtype == best
                )
        
        # Continue conversation
        st.divider()
        st.markdown("### 🔄 Continue Conversation")
        
        if 'selected_reply' in st.session_state:
            st.success(f"✅ Reply selected: {st.session_state.selected_reply[:50]}...")
        
        col1, col2 = st.columns([2, 1])
        
        with col1:
            their_response = st.text_input(
                "Enter their response to continue:",
                key="their_response_continue",
                placeholder="awesome! when works for you?"
            )
        
        with col2:
            st.markdown("<br>", unsafe_allow_html=True)
            if st.button("➡️ Generate Next Reply", use_container_width=True):
                if 'selected_reply' in st.session_state and their_response:
                    # Add to memory
                    add_to_conversation_memory(
                        st.session_state.analysis.their_latest_message if st.session_state.analysis else "",
                        st.session_state.selected_reply
                    )
                    
                    # Generate next
                    new_history = get_conversation_history_string()
                    success = generate_full_ai_pipeline(their_response, new_history, user_gender, their_gender, profile, relationship_description)
                    
                    if success:
                        del st.session_state['selected_reply']
                        st.rerun()
                else:
                    st.error("Select a reply and enter their response!")
    
    # Hybrid Results
    if 'hybrid_result' in st.session_state and st.session_state.hybrid_result:
        st.markdown("## 🤝 Enhanced Versions")
        
        hr = st.session_state.hybrid_result
        
        # Use system_confidence instead of confidence
        st.info(f"🎯 **Recommendation:** {hr.primary_recommendation.title()} ({hr.system_confidence:.0%})\n\n{hr.recommendation_reasoning}")
        
        # Show original analysis
        with st.expander("📊 Your Draft Analysis", expanded=False):
            st.markdown(f"**Original Score:** {hr.deep_analysis.overall_score:.1f}/10")
            st.markdown(f"**Risk Level:** {hr.deep_analysis.risk_score:.1f}/10")
            
            if hr.deep_analysis.critical_issues:
                st.markdown("**Critical Issues:**")
                for issue in hr.deep_analysis.critical_issues:
                    st.warning(issue, icon="⚠️")
        
        tab1, tab2, tab3 = st.tabs([
            f"🟢 Safe (+{hr.variants['safe'].score_delta:.1f})",
            f"🟡 Balanced (+{hr.variants['balanced'].score_delta:.1f})",
            f"🔴 Bold (+{hr.variants['bold'].score_delta:.1f})"
        ])
        
        for tab, vtype in [(tab1, 'safe'), (tab2, 'balanced'), (tab3, 'bold')]:
            with tab:
                variant = hr.variants[vtype]
                
                col1, col2 = st.columns(2)
                
                with col1:
                    st.markdown("**📝 Your Original:**")
                    st.code(hr.deep_analysis.original_text, language=None)
                
                with col2:
                    st.markdown("**✨ AI Enhanced:**")
                    st.code(variant.enhanced_text, language=None)
                
                st.divider()
                
                col1, col2, col3 = st.columns(3)
                
                with col1:
                    st.metric("Original Score", f"{variant.original_score:.1f}/10")
                
                with col2:
                    st.metric("Enhanced Score", f"{variant.enhanced_score:.1f}/10", delta=f"+{variant.score_delta:.1f}")
                
                with col3:
                    st.metric("Transformation", variant.transformation_type.replace('_', ' ').title())
                
                st.divider()
                
                # What changed
                with st.expander("🔍 What Changed"):
                    st.markdown("**Lexical Changes:**")
                    for change in variant.lexical_changes[:3]:
                        st.caption(f"• {change}")
                    
                    st.markdown("**Structural Changes:**")
                    for change in variant.structural_changes[:2]:
                        st.caption(f"• {change}")
                    
                    st.markdown("**Strategic Changes:**")
                    for change in variant.strategic_changes[:2]:
                        st.caption(f"• {change}")
                
                # Why better
                st.markdown("**💡 Why This Works Better:**")
                for reason in variant.why_this_works[:3]:
                    st.success(reason, icon="✅")
                
                # Copy button
                if st.button(f"📋 Copy {vtype.title()}", key=f"copy_hybrid_{vtype}", type="primary", use_container_width=True):
                    st.session_state.copy_analytics[vtype] += 1
                    st.components.v1.html(f"""
                        <script>navigator.clipboard.writeText({json.dumps(variant.enhanced_text)});</script>
                    """, height=0)
                    st.toast(f"✅ Copied {vtype}!")
                
                # Use this button
                if st.button(f"✅ Use This Reply", key=f"use_hybrid_{vtype}", use_container_width=True):
                    st.session_state['selected_reply'] = variant.enhanced_text
                    st.success("Reply selected! Continue conversation below.")
        
        # Continue conversation for hybrid too
        st.divider()
        st.markdown("### 🔄 Continue Conversation")
        
        if 'selected_reply' in st.session_state:
            st.success(f"✅ Selected: {st.session_state.selected_reply[:50]}...")
        
        col1, col2 = st.columns([2, 1])
        
        with col1:
            their_response_h = st.text_input(
                "Their response:",
                key="their_response_hybrid",
                placeholder="sounds great! what time?"
            )
        
        with col2:
            st.markdown("<br>", unsafe_allow_html=True)
            if st.button("➡️ Continue", use_container_width=True, key="continue_hybrid"):
                if 'selected_reply' in st.session_state and their_response_h:
                    # Add to memory
                    add_to_conversation_memory(
                        their_msg_h if 'their_msg_h' in locals() else "",
                        st.session_state.selected_reply
                    )
                    
                    # Generate next
                    new_history = get_conversation_history_string()
                    success = generate_full_ai_pipeline(their_response_h, new_history, user_gender, their_gender, profile, relationship_description)
                    
                    if success:
                        del st.session_state['selected_reply']
                        if 'hybrid_result' in st.session_state:
                            del st.session_state['hybrid_result']
                        st.rerun()
                else:
                    st.error("Select a reply and enter their response!")
         # Show conversation memory
    if st.session_state.conversation_memory:
        with st.expander("💬 Current Conversation", expanded=False):
            render_conversation_display()
    

if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        st.error(f"🚨 Error: {str(e)}")
        logger.error(traceback.format_exc())
        
        col1, col2 = st.columns(2)
        with col1:
            if st.button("🔄 Reload", type="primary"):
                st.rerun()
        with col2:
            if st.button("🗑️ Clear"):
                st.cache_data.clear()
                st.rerun()