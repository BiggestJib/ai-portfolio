# app.py
"""
AgroSage AI - Production-Ready Agricultural Assistant

A comprehensive Streamlit application showcasing:
- Multi-provider LLM integration (Groq, Anthropic, OpenAI)
- Computer vision for crop disease detection
- Vision-LLM for animal health assessment
- RAG-powered knowledge retrieval
- Real-time weather integration
- Production-grade error handling
"""

import streamlit as st
from PIL import Image
import sys
import os
import logging
from pathlib import Path
from config.provider_manager import ProviderManager, get_available_providers

from typing import Dict, Any, Optional

# Add project root to path
project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))

# ==================== IMPORTS ====================

# Configuration
from config.settings import settings
from config.llm_providers import LLMProvider, LLMProviderRegistry

# Vision Models
from models.crop_vision import CropDiseaseVision
from models.animal_vision import AnimalHealthVision
from models.vision_factory import VisionModelFactory

# Agents
from agents.crop_agent import CropAgent
from agents.animal_agent import AnimalAgent

# RAG System
from llm.rag_system import DualRAGSystem

# Utilities
from utils.weather_api import WeatherService
from utils.image_utils import ImageProcessor, validate_and_load_image
from utils.helpers import (
    format_confidence,
    format_severity,
    format_urgency,
    create_download_data,
    generate_report_filename
)

# UI Components
from ui.components import (
    display_header,
    display_sidebar,
    display_crop_diagnosis,
    display_animal_diagnosis,
    display_weather_widget,
    display_vision_results,
    display_download_section,
    display_raw_json
)
from ui.styles import get_custom_css

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# ==================== PAGE CONFIGURATION ====================

st.set_page_config(
    page_title=settings.ui.page_title,
    page_icon=settings.ui.page_icon,
    layout=settings.ui.layout,
    initial_sidebar_state="expanded",
    menu_items={
        'Get Help': 'https://github.com/yourusername/agrosage',
        'Report a bug': 'https://github.com/yourusername/agrosage/issues',
        'About': """
        **AgroSage AI** - Agricultural Intelligence Platform
        
        Combines Computer Vision, LLMs, and Agricultural Knowledge
        to provide farmers with instant diagnostic support.
        """
    }
)

# Apply custom CSS
st.markdown(get_custom_css(), unsafe_allow_html=True)


# ==================== SESSION STATE INITIALIZATION ====================

def initialize_session_state():
    """Initialize all session state variables"""
    defaults = {
        'messages': [],
        'diagnosis_result': None,
        'current_category': 'crop',
        'uploaded_image': None,
        'weather_data': None,
        'models_initialized': False,
        'error_count': 0,
        'last_diagnosis_time': None
    }
    
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


# ==================== MODEL INITIALIZATION ====================

@st.cache_resource(show_spinner=False)
def initialize_rag_system() -> Optional[DualRAGSystem]:
    """Initialize RAG system (cached globally)"""
    try:
        logger.info("Initializing RAG system...")
        rag = DualRAGSystem()
        
        # Verify both collections are loaded
        stats = rag.get_stats()
        logger.info(f"RAG initialized: {stats}")
        
        return rag
    except Exception as e:
        logger.error(f"Failed to initialize RAG: {e}", exc_info=True)
        st.error(f"⚠️ Knowledge base initialization failed: {e}")
        return None


@st.cache_resource(show_spinner=False)
def initialize_crop_vision() -> Optional[CropDiseaseVision]:
    """Initialize crop disease vision model"""
    try:
        logger.info("Loading crop disease model...")
        return VisionModelFactory.get_crop_model()
    except Exception as e:
        logger.error(f"Failed to load crop model: {e}", exc_info=True)
        st.error(f"⚠️ Crop vision model failed: {e}")
        return None


@st.cache_resource(show_spinner=False)
def initialize_animal_vision(provider: str) -> Optional[AnimalHealthVision]:
    """Initialize animal health vision model"""
    try:
        logger.info(f"Loading animal vision model with {provider}...")
        
        # Get API key for provider
        api_key = settings.llm.get_api_key(LLMProvider(provider))
        
        if not api_key:
            st.warning(f"⚠️ {provider.upper()} API key not configured")
            return None
        
        return VisionModelFactory.get_animal_model(provider=provider)
    except Exception as e:
        logger.error(f"Failed to load animal model: {e}", exc_info=True)
        st.error(f"⚠️ Animal vision model failed: {e}")
        return None


@st.cache_resource(show_spinner=False)
def initialize_agents(provider: Optional[str] = None, _rag_system=None):
    """
    Initialize crop and animal agents.
    
    Args:
        provider: LLM provider (uses ProviderManager if None)
        _rag_system: RAG system instance
    """
    # Use ProviderManager if no provider specified
    if provider is None:
        provider = ProviderManager.get_current_provider()
    
    try:
        logger.info(f"Initializing agents with {provider}...")
        
        # Validate provider
        if not settings.llm.validate_provider_setup(LLMProvider(provider)):
            st.error(f"❌ {provider.upper()} not properly configured. Check API key.")
            return None, None
        
        # Create agents
        crop_agent = CropAgent(provider=provider, rag_system=_rag_system)
        animal_agent = AnimalAgent(provider=provider, rag_system=_rag_system)
        
        logger.info(f"✅ Agents initialized with {provider}")
        return crop_agent, animal_agent
        
    except Exception as e:
        logger.error(f"Failed to initialize agents: {e}", exc_info=True)
        st.error(f"⚠️ Agent initialization failed: {e}")
        return None, None


@st.cache_resource(show_spinner=False)
def initialize_weather_service() -> WeatherService:
    """Initialize weather service"""
    try:
        return WeatherService()
    except Exception as e:
        logger.error(f"Weather service init failed: {e}")
        return None


def initialize_all_models(provider: Optional[str] = None) -> Dict[str, Any]:
    """
    Initialize all models and services.
    
    Args:
        provider: LLM provider (uses ProviderManager if None)
    
    Returns:
        Dict with all initialized components
    """
    # Use ProviderManager if no provider specified
    if provider is None:
        provider = ProviderManager.get_current_provider()
    
    try:
        with st.spinner(f"🔧 Loading models with {provider.upper()}..."):
            # Initialize RAG
            rag_system = initialize_rag_system()
            if not rag_system:
                st.error("❌ Failed to load knowledge base")
                return None
            
            # Initialize vision models
            crop_vision = initialize_crop_vision()
            animal_vision = initialize_animal_vision(provider)
            
            # Initialize agents with current provider
            crop_agent, animal_agent = initialize_agents(provider, rag_system)
            if not crop_agent or not animal_agent:
                return None
            
            # Initialize weather
            weather_service = initialize_weather_service()
            
            models = {
                'rag': rag_system,
                'crop_vision': crop_vision,
                'animal_vision': animal_vision,
                'crop_agent': crop_agent,
                'animal_agent': animal_agent,
                'weather': weather_service,
                'provider': provider
            }
            
            st.session_state.models_initialized = True
            logger.info(f"✅ All models initialized with {provider}")
            
            return models
            
    except Exception as e:
        logger.error(f"Critical initialization failure: {e}", exc_info=True)
        st.error(f"❌ System initialization failed: {e}")
        return None


# ==================== HELPER FUNCTIONS ====================

def get_weather_data(location: str, weather_service: WeatherService) -> Optional[Dict]:
    """Get weather data with caching"""
    if 'weather_data' in st.session_state and st.session_state.weather_data:
        cached = st.session_state.weather_data
        # Check if same location and fresh
        if cached.get('location') == location:
            return cached
    
    # Fetch new data
    data = weather_service.get_weather(location)
    if data:
        st.session_state.weather_data = data
    return data


def process_crop_image(
    image: Image.Image,
    crop_vision: CropDiseaseVision,
    enhance: bool = False
) -> Optional[Dict]:
    """Process crop image through vision model"""
    try:
        processor = ImageProcessor()
        
        # Preprocess image
        processed = processor.prepare_for_model(
            image,
            target_size=(512, 512),
            enhance=enhance
        )
        
        # Run prediction
        predictions = crop_vision.predict(processed, top_k=3)
        
        if predictions:
            return predictions[0].__dict__  # Convert to dict
        
        return None
        
    except Exception as e:
        logger.error(f"Crop image processing failed: {e}", exc_info=True)
        st.error(f"⚠️ Image processing error: {e}")
        return None


def process_animal_image(
    image: Image.Image,
    animal_vision: AnimalHealthVision,
    animal_type: str,
    context: str = ""
) -> Optional[Dict]:
    """Process animal image through vision-LLM"""
    try:
        result = animal_vision.analyze_image(
            image=image,
            animal_type=animal_type,
            additional_context=context
        )
        
        return result.__dict__ if result else None
        
    except Exception as e:
        logger.error(f"Animal image processing failed: {e}", exc_info=True)
        st.error(f"⚠️ Vision analysis error: {e}")
        return None


# ==================== CROP DIAGNOSIS ====================

def render_crop_diagnosis_tab(models: Dict[str, Any], config: Dict[str, Any]):
    """Render complete crop diagnosis interface"""
    st.markdown("## 🌾 Crop Disease Diagnosis & Treatment")
    
    col1, col2 = st.columns([1, 1])
    
    with col1:
        st.markdown("### 📥 Input Method")
        
        # Input mode selection
        input_mode = st.radio(
            "Choose input method:",
            ["📷 Image Only", "✍️ Text Only", "📷+✍️ Image + Text (Recommended)"],
            help="Combining image and text gives best results",
            horizontal=False
        )
        
        uploaded_image = None
        text_symptoms = ""
        crop_type = ""
        
        # Image upload
        if input_mode in ["📷 Image Only", "📷+✍️ Image + Text (Recommended)"]:
            st.markdown("#### Upload Crop Image")
            uploaded_file = st.file_uploader(
                "Choose image file",
                type=["jpg", "jpeg", "png", "webp"],
                help="Upload clear photo of affected plant/leaves",
                key="crop_image_uploader"
            )
            
            if uploaded_file:
                uploaded_image, error = validate_and_load_image(uploaded_file)
                
                if error:
                    st.error(f"❌ {error}")
                else:
                    st.image(
                        uploaded_image,
                        caption="Uploaded Image",
                        use_container_width=True
                    )
                    
                    # Image metadata
                    processor = ImageProcessor()
                    metadata = processor.get_image_metadata(uploaded_image)
                    
                    with st.expander("📊 Image Details"):
                        col_a, col_b, col_c = st.columns(3)
                        col_a.metric("Size", f"{metadata.width}x{metadata.height}")
                        col_b.metric("Format", metadata.format or "Unknown")
                        col_c.metric("File Size", f"{metadata.size_bytes // 1024} KB")
        
        # Text input
        if input_mode in ["✍️ Text Only", "📷+✍️ Image + Text (Recommended)"]:
            st.markdown("#### Describe Symptoms")
            text_symptoms = st.text_area(
                "Symptoms observed:",
                placeholder="""Example: Yellow spots on lower tomato leaves, brown edges, 
some leaves wilting, started 3 days ago after heavy rain...""",
                height=120,
                key="crop_symptoms_text"
            )
        
        # Additional info
        with st.expander("🌱 Additional Information (Optional)"):
            crop_type = st.text_input(
                "Crop type",
                placeholder="e.g., Tomato, Maize, Rice, Potato",
                key="crop_type_input"
            )
            
            growth_stage = st.selectbox(
                "Growth stage",
                ["Seedling", "Vegetative", "Flowering", "Fruiting", "Mature", "Unknown"],
                index=5
            )
            
            field_conditions = st.text_area(
                "Field conditions (soil, irrigation, fertilizer)",
                placeholder="e.g., Clay soil, drip irrigation, NPK fertilizer applied 2 weeks ago",
                height=80
            )
        
        # Enhancement option
        enhance_image = st.checkbox(
            "🎨 Enhance image quality",
            value=config.get('enhance_images', False),
            help="Apply contrast/sharpness enhancement for better detection"
        )
        
        # Analyze button
        analyze_button = st.button(
            "🔍 Analyze Crop Health",
            type="primary",
             use_container_width=True,
            disabled=not models.get('crop_vision') or not models.get('crop_agent')
        )
    
    with col2:
        st.markdown("### 📊 Diagnosis Results")
        
        if analyze_button:
            # Validation
            if not uploaded_image and not text_symptoms:
                st.warning("⚠️ Please provide either an image or symptom description")
                return
            
            # Show progress
            progress_bar = st.progress(0)
            status_text = st.empty()
            
            try:
                # Step 1: Vision analysis
                disease_info = None
                if uploaded_image and models['crop_vision']:
                    status_text.text("🔬 Analyzing image...")
                    progress_bar.progress(20)
                    
                    disease_info = process_crop_image(
                        uploaded_image,
                        models['crop_vision'],
                        enhance=enhance_image
                    )
                    
                    if disease_info:
                        st.success(f"✅ Detected: **{disease_info.get('disease', 'Unknown')}**")
                        st.write(format_confidence(disease_info.get('confidence', 0)))
                        
                        # Show vision results
                        with st.expander("🔬 Computer Vision Analysis"):
                            col_a, col_b, col_c = st.columns(3)
                            col_a.metric("Disease", disease_info.get('disease', 'N/A'))
                            col_b.metric("Crop", disease_info.get('crop', 'N/A'))
                            col_c.metric(
                                "Severity",
                                format_severity(disease_info.get('severity', 'unknown'))
                            )
                
                progress_bar.progress(40)
                
                # Step 2: Weather data
                weather_data = None
                if config.get('enable_weather') and models['weather']:
                    status_text.text("🌦️ Fetching weather data...")
                    progress_bar.progress(50)
                    
                    weather_data = get_weather_data(
                        config['location'],
                        models['weather']
                    )
                    
                    if weather_data:
                        display_weather_widget(weather_data)
                
                progress_bar.progress(60)
                
                # Step 3: Generate diagnosis
                status_text.text("🤖 Generating comprehensive diagnosis...")
                progress_bar.progress(70)
                
                diagnosis = models['crop_agent'].diagnose(
                    vision_result=str(disease_info) if disease_info else "",
                    text_input=text_symptoms,
                    disease_info=disease_info,
                    user_location=config['location'],
                    weather_data=weather_data,
                    crop_type=crop_type
                )
                
                progress_bar.progress(100)
                status_text.text("✅ Analysis complete!")
                
                # Store in session state
                st.session_state.diagnosis_result = diagnosis
                st.session_state.current_category = 'crop'
                
                # Clear progress indicators
                import time
                time.sleep(0.5)
                progress_bar.empty()
                status_text.empty()
                
            except Exception as e:
                logger.error(f"Crop diagnosis error: {e}", exc_info=True)
                st.error(f"❌ Diagnosis failed: {e}")
                progress_bar.empty()
                status_text.empty()
                return
        
        # Display results
        if (st.session_state.diagnosis_result and 
            st.session_state.current_category == 'crop'):
            
            display_crop_diagnosis(st.session_state.diagnosis_result)
            
            # Download section
            st.markdown("---")
            display_download_section(
                st.session_state.diagnosis_result,
                'crop',
                config['location']
            )
            
            # Raw JSON toggle
            if config.get('show_raw_json', False):
                display_raw_json(st.session_state.diagnosis_result)


# ==================== ANIMAL HEALTH ====================

def render_animal_health_tab(models: Dict[str, Any], config: Dict[str, Any]):
    """Render complete animal health interface"""
    st.markdown("## 🐄 Animal Health Assessment & Veterinary Guidance")
    
    col1, col2 = st.columns([1, 1])
    
    with col1:
        st.markdown("### 📥 Animal Information")
        
        # Animal details
        animal_type = st.selectbox(
            "🐾 Animal Type",
            [
                "Cattle/Cow",
                "Goat",
                "Sheep",
                "Chicken/Poultry",
                "Pig",
                "Duck",
                "Turkey",
                "Rabbit",
                "Other"
            ],
            help="Select the type of animal"
        )
        
        col_a, col_b = st.columns(2)
        
        with col_a:
            age = st.selectbox(
                "Age/Stage",
                [
                    "Newborn (0-1 week)",
                    "Young/Calf/Kid/Chick",
                    "Juvenile",
                    "Adult",
                    "Pregnant",
                    "Lactating",
                    "Elderly"
                ],
                index=3
            )
        
        with col_b:
            duration = st.text_input(
                "⏱️ Symptom Duration",
                placeholder="e.g., 2 days, 1 week",
                help="How long has the animal been showing symptoms?"
            )
        
        # Image upload
        st.markdown("#### 📷 Animal Image (Optional)")
        uploaded_animal_image = None
        animal_image_file = st.file_uploader(
            "Upload image showing animal or affected area",
            type=["jpg", "jpeg", "png", "webp"],
            help="Clear image helps with visual assessment",
            key="animal_image_uploader"
        )
        
        if animal_image_file:
            uploaded_animal_image, error = validate_and_load_image(animal_image_file)
            
            if error:
                st.error(f"❌ {error}")
            else:
                st.image(
                    uploaded_animal_image,
                    caption="Animal Image",
                     use_container_width=True
                )
        
        # Symptoms
        st.markdown("#### 📝 Symptoms Description")
        symptoms = st.text_area(
            "Describe symptoms in detail:",
            placeholder="""Example: Not eating for 2 days, watery diarrhea (green color), 
lying down most of time, eyes look dull, temperature feels hot, 
breathing seems faster than normal...""",
            height=150,
            key="animal_symptoms_text"
        )
        
        # Additional info
        with st.expander("📋 Additional Information"):
            recent_changes = st.text_area(
                "Recent changes (feed, environment, new animals)",
                placeholder="e.g., Changed feed 3 days ago, had new goat arrive last week",
                height=80
            )
            
            vaccination_status = st.radio(
                "Vaccination status",
                ["Up to date", "Not vaccinated", "Unknown"],
                horizontal=True
            )
            
            previous_illnesses = st.text_input(
                "Previous illnesses or treatments",
                placeholder="e.g., Had pneumonia 2 months ago"
            )
        
        # Analyze button
        analyze_animal_button = st.button(
            "🔍 Analyze Animal Health",
            type="primary",
             use_container_width=True,
            disabled=not models.get('animal_agent')
        )
    
    with col2:
        st.markdown("### 📊 Health Assessment")
        
        if analyze_animal_button:
            if not symptoms:
                st.warning("⚠️ Please describe the symptoms")
                return
            
            # Progress tracking
            progress_bar = st.progress(0)
            status_text = st.empty()
            
            try:
                # Step 1: Image analysis
                image_analysis = None
                if uploaded_animal_image and models.get('animal_vision'):
                    status_text.text("📷 Analyzing image...")
                    progress_bar.progress(25)
                    
                    image_analysis = process_animal_image(
                        uploaded_animal_image,
                        models['animal_vision'],
                        animal_type=animal_type,
                        context=symptoms
                    )
                    
                    if image_analysis:
                        st.info("✅ Visual assessment completed")
                        
                        with st.expander("📷 Image Analysis Results"):
                            issues = image_analysis.get('visible_issues', [])
                            if issues:
                                st.markdown("**Visible Issues:**")
                                for issue in issues:
                                    st.write(f"• {issue}")
                            
                            body_cond = image_analysis.get('body_condition', 'unknown')
                            st.write(f"**Body Condition:** {body_cond}")
                            
                            if image_analysis.get('requires_vet'):
                                st.error("⚠️ **Veterinary attention recommended**")
                
                progress_bar.progress(50)
                
                # Step 2: Generate assessment
                status_text.text("🤖 Generating health assessment...")
                progress_bar.progress(70)
                
                # Build comprehensive context
                full_context = symptoms
                if recent_changes:
                    full_context += f"\n\nRecent changes: {recent_changes}"
                if previous_illnesses:
                    full_context += f"\n\nPrevious illnesses: {previous_illnesses}"
                
                diagnosis = models['animal_agent'].diagnose(
                    vision_result=str(image_analysis) if image_analysis else "",
                    text_input=full_context,
                    animal_type=animal_type,
                    symptoms=symptoms,
                    image_analysis=image_analysis,
                    age=age,
                    user_location=config['location'],
                    duration=duration
                )
                
                progress_bar.progress(100)
                status_text.text("✅ Assessment complete!")
                
                # Store results
                st.session_state.diagnosis_result = diagnosis
                st.session_state.current_category = 'animal'
                
                # Clear progress
                import time
                time.sleep(0.5)
                progress_bar.empty()
                status_text.empty()
                
            except Exception as e:
                logger.error(f"Animal diagnosis error: {e}", exc_info=True)
                st.error(f"❌ Assessment failed: {e}")
                progress_bar.empty()
                status_text.empty()
                return
        
        # Display results
        if (st.session_state.diagnosis_result and 
            st.session_state.current_category == 'animal'):
            
            display_animal_diagnosis(st.session_state.diagnosis_result)
            
            # Download section
            st.markdown("---")
            display_download_section(
                st.session_state.diagnosis_result,
                'animal',
                config['location']
            )
            
            # Raw JSON toggle
            if config.get('show_raw_json', False):
                display_raw_json(st.session_state.diagnosis_result)


# ==================== Q&A INTERFACE ====================

def render_qa_tab(models: Dict[str, Any], config: Dict[str, Any]):
    """Render interactive Q&A interface with enhanced example question handling"""
    st.markdown("## 💬 Ask Agricultural Questions")
    
    st.info(
        "💡 **Ask me anything** about farming, crop diseases, animal health, "
        "pest control, soil management, irrigation, or any agricultural topic!"
    )
    
    # Initialize pending question in session state
    if 'pending_question' not in st.session_state:
        st.session_state.pending_question = None
    
    # Category selection
    col1, col2, col3 = st.columns([2, 1, 1])
    
    with col1:
        category = st.radio(
            "Question Category:",
            ["🌾 Crops & Farming", "🐄 Livestock & Animals", "🌍 General Agriculture"],
            horizontal=True,
            help="Select category for better context"
        )
    
    with col2:
        if st.button("🗑️ Clear Chat", help="Clear conversation history"):
            st.session_state.messages = []
            st.session_state.pending_question = None
            st.rerun()
    
    with col3:
        # Export chat button
        if st.session_state.messages and st.button("📥 Export Chat", help="Download conversation"):
            chat_export = "\n\n".join([
                f"{'User' if msg['role'] == 'user' else 'AgroSage'}: {msg['content']}"
                for msg in st.session_state.messages
            ])
            st.download_button(
                "Download",
                data=chat_export,
                file_name=f"agrosage_chat_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt",
                mime="text/plain"
            )
    
    # ==================== HELPER FUNCTION ====================
    
    def process_question(question: str, selected_category: str = None):
        """
        Process a question and generate response.
        
        Args:
            question: User question
            selected_category: Category override (uses global category if None)
        """
        # Use provided category or fall back to selected one
        cat = selected_category if selected_category else category
        
        # Add user message
        st.session_state.messages.append({"role": "user", "content": question})
        
        # Determine agent
        try:
            if "crop" in cat.lower():
                agent = models['crop_agent']
                response = agent.answer_question(
                    question=question,
                    context=f"Location: {config['location']}"
                )
            elif "livestock" in cat.lower() or "animal" in cat.lower():
                agent = models['animal_agent']
                response = agent.answer_question(
                    question=question,
                    animal_type=""
                )
            else:
                agent = models['crop_agent']
                response = agent.answer_question(
                    question=question,
                    context=f"Location: {config['location']}. General agricultural question."
                )
            
            # Add response to history
            st.session_state.messages.append({
                "role": "assistant",
                "content": response
            })
            
        except Exception as e:
            logger.error(f"Q&A error: {e}", exc_info=True)
            error_msg = (
                "⚠️ I encountered an error processing your question. "
                "Please try rephrasing or ask something else."
            )
            st.session_state.messages.append({
                "role": "assistant",
                "content": error_msg
            })
    
    # ==================== PROCESS PENDING QUESTION ====================
    
    # If there's a pending question from example button click, process it
    if st.session_state.pending_question:
        question_data = st.session_state.pending_question
        st.session_state.pending_question = None  # Clear it
        
        # Process the question
        process_question(question_data['question'], question_data['category'])
        st.rerun()  # Rerun to display the new messages
    
    # ==================== DISPLAY CHAT HISTORY ====================
    
    st.markdown("---")
    
    if not st.session_state.messages:
        st.markdown(
            '<div style="text-align: center; padding: 40px; color: #888;">'
            '💬 Start a conversation or click an example question below!'
            '</div>',
            unsafe_allow_html=True
        )
    else:
        for message in st.session_state.messages:
            with st.chat_message(message["role"]):
                st.markdown(message["content"])
    
    # ==================== CHAT INPUT ====================
    
    if prompt := st.chat_input(
        "Ask anything... (e.g., 'How do I prevent tomato blight?')",
        key="qa_chat_input"
    ):
        # Process immediately
        process_question(prompt, category)
        st.rerun()
    
    # ==================== EXAMPLE QUESTIONS ====================
    
    st.markdown("---")
    st.markdown("### 💡 Example Questions")
    st.markdown("*Click any question to get an instant answer*")
    
    example_questions = {
        "Crops": [
            ("🍅 How do I prevent tomato blight?", "🌾 Crops & Farming"),
            ("🌽 What causes yellow leaves in maize?", "🌾 Crops & Farming"),
            ("💊 When is the best time to apply pesticides?", "🌾 Crops & Farming"),
            ("🌱 How to improve soil fertility naturally?", "🌾 Crops & Farming"),
            ("🔬 What are signs of nitrogen deficiency?", "🌾 Crops & Farming"),
        ],
        "Animals": [
            ("🐄 What are signs of mastitis in dairy cows?", "🐄 Livestock & Animals"),
            ("🐐 How to treat diarrhea in goats?", "🐄 Livestock & Animals"),
            ("🐔 What vaccines do chickens need?", "🐄 Livestock & Animals"),
            ("🌾 How to improve livestock feed efficiency?", "🐄 Livestock & Animals"),
            ("⚠️ What causes sudden death in poultry?", "🐄 Livestock & Animals"),
        ],
        "General": [
            ("🔄 What is crop rotation and why is it important?", "🌍 General Agriculture"),
            ("🌦️ How does weather affect disease spread?", "🌍 General Agriculture"),
            ("🌿 Best practices for organic farming?", "🌍 General Agriculture"),
            ("🚜 How to start a small-scale farm?", "🌍 General Agriculture"),
            ("🐛 What is integrated pest management (IPM)?", "🌍 General Agriculture"),
        ]
    }
    
    # Create tabs for each category
    tab1, tab2, tab3 = st.tabs(["🌾 Crops", "🐄 Animals", "🌍 General"])
    
    tabs = [tab1, tab2, tab3]
    categories = ["Crops", "Animals", "General"]
    
    for tab, cat_name in zip(tabs, categories):
        with tab:
            questions = example_questions[cat_name]
            
            # Create 2 columns for better layout
            col1, col2 = st.columns(2)
            
            for idx, (question_text, question_category) in enumerate(questions):
                col = col1 if idx % 2 == 0 else col2
                
                with col:
                    if st.button(
                        question_text,
                        key=f"example_{cat_name}_{idx}",
                        use_container_width=True,
                        type="secondary"
                    ):
                        # Store question to be processed
                        st.session_state.pending_question = {
                            'question': question_text.split(' ', 1)[1],  # Remove emoji
                            'category': question_category
                        }
                        st.rerun()
    
    # ==================== QUICK ACTIONS ====================
    
    with st.expander("⚡ Quick Actions"):
        col1, col2, col3 = st.columns(3)
        
        with col1:
            if st.button("🌡️ Get Weather Advice", use_container_width=True):
                weather_question = f"What farming activities are suitable for current weather in {config['location']}?"
                st.session_state.pending_question = {
                    'question': weather_question,
                    'category': '🌍 General Agriculture'
                }
                st.rerun()
        
        with col2:
            if st.button("📅 Seasonal Tips", use_container_width=True):
                seasonal_question = "What crops should I plant this season and what care do they need?"
                st.session_state.pending_question = {
                    'question': seasonal_question,
                    'category': '🌾 Crops & Farming'
                }
                st.rerun()
        
        with col3:
            if st.button("🐛 Pest Control Advice", use_container_width=True):
                pest_question = "What are effective organic pest control methods for vegetables?"
                st.session_state.pending_question = {
                    'question': pest_question,
                    'category': '🌾 Crops & Farming'
                }
                st.rerun()

# ==================== MAIN APPLICATION ====================

def main():
    """Main application entry point"""
    
    # Initialize session state
    initialize_session_state()
    
    # Display header
    display_header()
    
    # Sidebar configuration
    config = display_sidebar()

    # Show current provider prominently
    current_provider = ProviderManager.get_current_provider()
    st.info(
    f"🤖 **Active AI Provider:** {ProviderManager.get_display_name(current_provider)} | "
    f"📍 **Location:** {config['location']} — to change the location or model, please use the sidebar."
)

    
    # Initialize models
    if not st.session_state.models_initialized:
        models = initialize_all_models(current_provider)
        
        if not models:
            st.error(
                "❌ **Critical Error:** Failed to initialize system. "
                "Please check:\n"
                "- API keys are properly configured\n"
                "- Internet connection is stable\n"
                "- All dependencies are installed"
            )
            st.stop()
        
        # Store in session state
        st.session_state.models = models
    else:
        models = st.session_state.models
    
    # Show success message
    st.success(f"✅ System ready | Provider: **{config['provider'].upper()}**")
    
    # Main tabs
    tab1, tab2, tab3 = st.tabs([
        "🌾 Crop Diagnosis",
        "🐄 Animal Health",
        "💬 Ask Questions"
    ])
    
    # ==================== TAB 1: CROP DIAGNOSIS ====================
    with tab1:
        try:
            render_crop_diagnosis_tab(models, config)
        except Exception as e:
            logger.error(f"Crop tab error: {e}", exc_info=True)
            st.error(f"⚠️ Error in crop diagnosis: {e}")
    
    # ==================== TAB 2: ANIMAL HEALTH ====================
    with tab2:
        try:
            render_animal_health_tab(models, config)
        except Exception as e:
            logger.error(f"Animal tab error: {e}", exc_info=True)
            st.error(f"⚠️ Error in animal health: {e}")
    
    # ==================== TAB 3: Q&A ====================
    with tab3:
        try:
            render_qa_tab(models, config)
        except Exception as e:
            logger.error(f"Q&A tab error: {e}", exc_info=True)
            st.error(f"⚠️ Error in Q&A: {e}")
    
    # ==================== FOOTER ====================
    st.markdown("---")
    
    # System status and information
    with st.expander("ℹ️ System Information"):
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.markdown("**🤖 AI Components**")
            st.write(f"• LLM Provider: {config['provider']}")
            st.write(f"• Crop Vision: {'✅' if models.get('crop_vision') else '❌'}")
            st.write(f"• Animal Vision: {'✅' if models.get('animal_vision') else '❌'}")
        
        with col2:
            st.markdown("**📚 Knowledge Base**")
            if models.get('rag'):
                rag_stats = models['rag'].get_stats()
                st.write(f"• Crop docs: {rag_stats.get('crop_documents', 0)}")
                st.write(f"• Animal docs: {rag_stats.get('animal_documents', 0)}")
                st.write(f"• Total docs: {rag_stats.get('total_documents', 0)}")
        
        with col3:
            st.markdown("**⚙️ Configuration**")
            st.write(f"• Weather: {'✅' if config['enable_weather'] else '❌'}")
            st.write(f"• Location: {config['location']}")
            st.write(f"• Debug Mode: {'✅' if config['show_raw_json'] else '❌'}")
    
    # Performance metrics (if available)
    if st.session_state.get('last_diagnosis_time'):
        with st.expander("📊 Performance Metrics"):
            st.metric(
                "Last Query Time",
                f"{st.session_state.last_diagnosis_time:.2f}s"
            )
    
    # Disclaimer
    st.markdown("---")
    st.warning("""
    ⚠️ **Important Disclaimer:**
    
    This AI assistant provides guidance based on computer vision analysis and agricultural knowledge bases.
    
    **Always consult professionals:**
    - Licensed agronomists for crop disease management
    - Licensed veterinarians for animal health issues
    - Agricultural extension officers for farm management
    
    For emergencies, seek professional help immediately. This tool is for educational and preliminary assessment purposes only.
    """)
    
    # Credits and version
    st.markdown("""
    <div style='text-align: center; color: #888; padding: 20px;'>
        <p><strong>AgroSage AI</strong> v1.0.0</p>
        <p>Built with Streamlit • LangChain • HuggingFace • Multi-LLM Support</p>
        <p>Empowering farmers with AI-driven agricultural intelligence 🌾</p>
    </div>
    """, unsafe_allow_html=True)


# ==================== ERROR HANDLING WRAPPER ====================

def app_with_error_handling():
    """
    Main app wrapped with comprehensive error handling.
    
    This ensures the app doesn't crash completely on errors.
    """
    try:
        main()
    except KeyboardInterrupt:
        st.warning("⚠️ Application interrupted by user")
        logger.info("Application interrupted by user")
    except Exception as e:
        logger.critical(f"Critical application error: {e}", exc_info=True)
        
        st.error("""
        ❌ **Critical Application Error**
        
        The application encountered an unexpected error. This has been logged for investigation.
        """)
        
        with st.expander("🐛 Error Details (for debugging)"):
            st.code(str(e))
            
            import traceback
            st.code(traceback.format_exc())
        
        st.info("""
        **What you can try:**
        1. Refresh the page (F5)
        2. Clear browser cache
        3. Check your internet connection
        4. Verify API keys in sidebar
        5. Contact support if issue persists
        """)


# ==================== ENTRY POINT ====================

if __name__ == "__main__":
    # Set up logging for production
    if settings.app.environment != "development":
        logging.basicConfig(
            level=logging.WARNING,
            format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
            handlers=[
                logging.FileHandler('agrosage.log'),
                logging.StreamHandler()
            ]
        )
    
    # Run application
    app_with_error_handling()