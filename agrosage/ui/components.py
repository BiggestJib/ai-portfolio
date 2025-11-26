# ui/components.py
"""
UI Components for AgroSage Application.

Provides reusable Streamlit components for displaying
diagnoses, results, and interactive elements.
"""

import streamlit as st
import logging
from typing import Dict, Any, Optional, List
from datetime import datetime
from config.provider_manager import ProviderManager, get_available_providers

# Setup logging
logger = logging.getLogger(__name__)


# ==================== HEADER COMPONENTS ====================

def display_header():
    """
    Display application header with branding.
    """
    try:
        from ui.styles import get_custom_css
        st.markdown(get_custom_css(), unsafe_allow_html=True)
    except Exception as e:
        logger.warning(f"Failed to load custom CSS: {e}")
    
    st.markdown(
        '<div class="main-header">🌾 AgroSage AI</div>',
        unsafe_allow_html=True
    )
    st.markdown(
        '<div class="sub-header">AI-Powered Agricultural Assistant for Crops & Livestock</div>',
        unsafe_allow_html=True
    )


# ==================== SIDEBAR COMPONENTS ====================

from typing import Dict, Any
import streamlit as st
from utils.location_service import get_location_service, LocationData

def display_sidebar() -> Dict[str, Any]:
    """
    Display sidebar with configuration options and smart location detection.
    
    Returns:
        Dict with user configuration choices
    """
    with st.sidebar:
        st.header("⚙️ Configuration")
        
        # ==================== LLM PROVIDER ====================
        st.markdown("### 🤖 AI Provider")
        
        from config.provider_manager import ProviderManager, get_available_providers
        
        available_providers = get_available_providers()
        current_provider = ProviderManager.get_current_provider()
        
        if not available_providers:
            st.error("❌ No providers configured! Please set API keys in .env")
            st.stop()
        
        selected_provider = st.selectbox(
            "Select AI Provider",
            available_providers,
            index=available_providers.index(current_provider) if current_provider in available_providers else 0,
            format_func=lambda x: ProviderManager.get_display_name(x),
            help="Choose AI provider. Your .env default is used on startup."
        )
        
        if selected_provider != current_provider:
            if ProviderManager.set_provider(selected_provider):
                st.success(f"✅ Switched to {ProviderManager.get_display_name(selected_provider)}")
                st.cache_resource.clear()
                st.session_state.models_initialized = False
                st.rerun()
            else:
                st.error(f"❌ Failed to switch to {selected_provider}")
        
        with st.expander("🔍 Provider Status"):
            status = ProviderManager.get_provider_status()
            for provider_name, info in status.items():
                icon = "✅" if info['configured'] else "❌"
                current_marker = " **(ACTIVE)**" if info['active'] else ""
                st.write(f"{icon} **{provider_name.upper()}**{current_marker}")
                st.write(f"   API Key: {'Set' if info['api_key_set'] else 'Not Set'}")
        
        if st.button("🔄 Reset to .env Default"):
            ProviderManager.reset_to_default()
            st.cache_resource.clear()
            st.session_state.models_initialized = False
            st.rerun()
        
        st.divider()
        
        # ==================== SMART LOCATION DETECTION ====================
        st.markdown("### 📍 Location")
        
        # Initialize session state
        if 'location_data' not in st.session_state:
            st.session_state.location_data = None
        if 'location_auto_detected' not in st.session_state:
            st.session_state.location_auto_detected = False
        
        # Auto-detect on first load (IP-based - reliable & no permission needed)
        if not st.session_state.location_auto_detected:
            with st.spinner("🌍 Detecting your location..."):
                location_service = get_location_service()
                location = location_service.get_location_from_ip()
                
                if location:
                    st.session_state.location_data = location
                    st.session_state.location_auto_detected = True
                    st.success(f"✅ Detected: {location.to_string()}", icon="🎯")
        
        # Show current location
        if st.session_state.location_data:
            location_data = st.session_state.location_data
            
            # Display current location with metadata
            st.info(
                f"**📍 Current Location**\n\n"
                f"{location_data.to_string()}\n\n"
                f"*Detected via {location_data.source.upper()}*"
            )
            
            # Action buttons
            col1, col2 = st.columns(2)
            
            with col1:
                if st.button("🔄 Re-detect", use_container_width=True, help="Detect location again"):
                    with st.spinner("Re-detecting..."):
                        location_service = get_location_service()
                        # Clear cache to force fresh detection
                        location_service.get_location_from_ip.cache_clear()
                        location = location_service.get_location_from_ip()
                        
                        if location:
                            st.session_state.location_data = location
                            st.success("✅ Location updated!")
                            st.rerun()
                        else:
                            st.error("❌ Re-detection failed")
            
            with col2:
                if st.button("✏️ Edit", use_container_width=True, help="Change location manually"):
                    st.session_state.show_location_editor = True
            
            # Manual editor (shown when Edit clicked)
            if st.session_state.get('show_location_editor', False):
                with st.form("location_form", clear_on_submit=False):
                    st.caption("📝 **Edit Location Manually:**")
                    
                    manual_location = st.text_input(
                        "Location",
                        value=location_data.to_string(),
                        placeholder="City, State, Country",
                        help="Format: City, Country or City, State, Country"
                    )
                    
                    col1, col2 = st.columns(2)
                    
                    with col1:
                        if st.form_submit_button("💾 Save", use_container_width=True, type="primary"):
                            if manual_location.strip():
                                location_service = get_location_service()
                                st.session_state.location_data = location_service.parse_location_string(manual_location)
                                st.session_state.show_location_editor = False
                                st.success("✅ Location saved!")
                                st.rerun()
                            else:
                                st.error("Please enter a valid location")
                    
                    with col2:
                        if st.form_submit_button("❌ Cancel", use_container_width=True):
                            st.session_state.show_location_editor = False
                            st.rerun()
            
            # Show coordinates if available (in advanced settings)
            if location_data.latitude and location_data.longitude:
                with st.expander("🗺️ Location Details"):
                    st.write(f"**Coordinates:** {location_data.latitude:.4f}, {location_data.longitude:.4f}")
                    if location_data.region:
                        st.write(f"**Region:** {location_data.region}")
                    if location_data.timezone:
                        st.write(f"**Timezone:** {location_data.timezone}")
            
            final_location = location_data.to_string()
        
        else:
            # Fallback if auto-detection completely failed
            st.warning("⚠️ Auto-detection unavailable")
            st.caption("Please enter your location manually:")
            
            manual_location = st.text_input(
                "Location",
                value="Lagos, Nigeria",
                placeholder="City, Country",
                help="Used for weather data and localized farming advice"
            )
            
            if st.button("💾 Save Location", use_container_width=True, type="primary"):
                if manual_location.strip():
                    location_service = get_location_service()
                    st.session_state.location_data = location_service.parse_location_string(manual_location)
                    st.session_state.location_auto_detected = True
                    st.success("✅ Location saved!")
                    st.rerun()
            
            final_location = manual_location
        
        st.divider()
        
        # ==================== ADVANCED SETTINGS ====================
        with st.expander("🔧 Advanced Settings"):
            show_raw_json = st.checkbox(
                "Show raw JSON response",
                value=False,
                help="Display raw AI response for debugging"
            )
            enable_weather = st.checkbox(
                "Enable weather integration",
                value=True,
                help="Get weather-based farming advice"
            )
            enhance_images = st.checkbox(
                "Enhance uploaded images",
                value=False,
                help="Apply image enhancement for better detection"
            )
        
        st.divider()
        
        # ==================== INSTRUCTIONS ====================
        st.markdown("### 📖 How to Use")
        st.markdown("""
        **For Crops 🌱:**
        1. Upload clear leaf/plant image
        2. OR describe symptoms in detail
        3. OR both for best accuracy
        4. Get instant diagnosis & treatment
        
        **For Animals 🐄:**
        1. Select animal type
        2. Upload clear image (optional)
        3. Describe symptoms & duration
        4. Get veterinary guidance
        
        **Tips for Best Results:**
        - Use clear, well-lit photos
        - Include multiple affected areas
        - Provide detailed symptom descriptions
        - Mention symptom duration
        """)
        
        st.divider()
        
        # ==================== ABOUT ====================
        st.markdown("### ℹ️ About AgroSage")
        st.info("""
        **AgroSage AI** combines:
        - 🔬 Computer Vision (disease detection)
        - 🧠 Large Language Models (diagnosis)
        - 📚 Agricultural Knowledge Base
        - 🌤️ Real-time Weather Data
        - 📍 Smart Location Detection
        
        **Built with:**
        - Streamlit + Python
        - HuggingFace Transformers
        - LangChain + ChromaDB
        - Multiple AI providers
        """)
        
        st.warning("""
        ⚠️ **Important Disclaimer:**
        
        This AI assistant provides guidance based on visual analysis and knowledge bases. 
        
        **Always consult:**
        - Licensed agronomists for crop issues
        - Licensed veterinarians for animal health
        - Agricultural extension officers
        
        For emergencies, seek professional help immediately.
        """)
        
        # Return configuration
        return {
            'provider': ProviderManager.get_current_provider(),
            'location': final_location,
            'location_data': st.session_state.location_data,
            'show_raw_json': show_raw_json,
            'enable_weather': enable_weather,
            'enhance_images': enhance_images
        }

# ==================== WEATHER COMPONENT ====================

def display_weather_widget(weather_data: Optional[Dict[str, Any]]):
    """
    Display weather information widget.
    
    Args:
        weather_data: Weather data from API
    """
    if not weather_data:
        return
    
    try:
        st.markdown('<div class="weather-widget">', unsafe_allow_html=True)
        
        st.markdown(f"### 🌤️ Current Weather")
        
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.metric(
                "🌡️ Temperature",
                f"{weather_data.get('temp', 'N/A')}°C",
                delta=f"Feels like {weather_data.get('feels_like', 'N/A')}°C"
            )
        
        with col2:
            st.metric(
                "💧 Humidity",
                f"{weather_data.get('humidity', 'N/A')}%"
            )
        
        with col3:
            st.metric(
                "💨 Wind Speed",
                f"{weather_data.get('wind_speed', 'N/A')} m/s"
            )
        
        with col4:
            st.metric(
                "🌥️ Conditions",
                weather_data.get('description', 'N/A').title()
            )
        
        st.markdown('</div>', unsafe_allow_html=True)
        
    except Exception as e:
        logger.error(f"Error displaying weather widget: {e}")
        st.warning("Could not display weather information")


# ==================== VISION RESULTS COMPONENT ====================

def display_vision_results(predictions: List[Any], category: str = "crop"):
    """
    Display computer vision detection results.
    
    Args:
        predictions: List of prediction results
        category: 'crop' or 'animal'
    """
    if not predictions:
        st.info("No visual detection results available")
        return
    
    try:
        st.markdown("### 🔬 Visual Analysis Results")
        
        for i, pred in enumerate(predictions[:3], 1):  # Show top 3
            if category == "crop":
                # Crop disease predictions
                disease = pred.disease if hasattr(pred, 'disease') else pred.get('disease', 'Unknown')
                confidence = pred.confidence if hasattr(pred, 'confidence') else pred.get('confidence', 0)
                severity = pred.severity if hasattr(pred, 'severity') else pred.get('severity', 'Unknown')
                
                from utils.helpers import format_confidence, format_severity
                
                with st.expander(f"#{i} {disease} - {format_confidence(confidence)}", expanded=(i == 1)):
                    col1, col2 = st.columns(2)
                    with col1:
                        st.write(f"**Confidence:** {format_confidence(confidence)}")
                    with col2:
                        st.write(f"**Severity:** {format_severity(severity)}")
            
            else:
                # Animal health predictions
                st.write(f"**{i}.** Analysis result {i}")
                st.json(pred if isinstance(pred, dict) else pred.__dict__)
        
    except Exception as e:
        logger.error(f"Error displaying vision results: {e}")
        st.error("Could not display vision analysis")


# ==================== CROP DIAGNOSIS DISPLAY ====================

def display_crop_diagnosis(result: Dict[str, Any]):
    """
    Display comprehensive crop diagnosis results.
    
    Args:
        result: Diagnosis result from CropAgent
    """
    if not result:
        st.error("❌ No diagnosis result available")
        return
    
    try:
        # Handle parse errors
        if result.get('parse_error') or result.get('error'):
            st.warning("⚠️ Response formatting issue detected")
            
            if result.get('response_text'):
                st.markdown("### Raw Analysis:")
                st.write(result['response_text'])
            
            if result.get('error_message'):
                with st.expander("🐛 Error Details"):
                    st.error(result['error_message'])
            
            return
        
        assessment = result.get('assessment', {})
        
        # Main Assessment Card
        st.markdown('<div class="diagnosis-highlight">', unsafe_allow_html=True)
        st.markdown(f"### 🔍 Diagnosis: {assessment.get('disease_confirmed', 'Unknown')}")
        
        col1, col2, col3 = st.columns(3)
        
        with col1:
            from utils.helpers import format_severity
            severity = assessment.get('severity_level', 'unknown')
            st.markdown(f"**Severity:** {format_severity(severity)}")
        
        with col2:
            is_healthy = assessment.get('is_healthy', False)
            if is_healthy:
                st.success("✅ Plant Healthy")
            else:
                st.error("🦠 Disease Detected")
        
        with col3:
            confidence = assessment.get('confidence_explanation', 'N/A')
            st.markdown(f"**Confidence:** {confidence[:50]}...")
        
        st.markdown('</div>', unsafe_allow_html=True)
        
        # Immediate Actions
        actions = result.get('immediate_actions', [])
        if actions:
            with st.expander("⚡ IMMEDIATE ACTIONS REQUIRED", expanded=True):
                for i, action in enumerate(actions, 1):
                    st.markdown(f"**{i}.** {action}")
        
        # Treatment Options
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("### 🌿 Organic Treatment")
            organic = result.get('organic_treatment', {})
            
            if organic:
                st.markdown("**Methods:**")
                for method in organic.get('methods', []):
                    st.write(f"• {method}")
                
                timing = organic.get('application_timing', organic.get('timing', ''))
                if timing:
                    st.info(f"⏰ **Timing:** {timing}")
                
                with st.expander("📦 Materials Needed"):
                    materials = organic.get('materials_needed', organic.get('materials', []))
                    for material in materials:
                        st.write(f"• {material}")
                
                duration = organic.get('duration', '')
                if duration:
                    st.success(f"⏱️ **Duration:** {duration}")
        
        with col2:
            st.markdown("### 🧪 Chemical Treatment")
            chemical = result.get('chemical_treatment', {})
            
            if chemical:
                st.markdown("**Recommended Products:**")
                products = chemical.get('recommended_products', [])
                for product in products:
                    st.write(f"• {product}")
                
                method = chemical.get('application_method', '')
                if method:
                    st.warning(f"📋 **Method:** {method}")
                
                with st.expander("⚠️ Safety Precautions"):
                    safety = chemical.get('safety_precautions', [])
                    for precaution in safety:
                        st.write(f"• {precaution}")
                
                withdrawal = chemical.get('withdrawal_period', '')
                if withdrawal:
                    st.error(f"🚫 **Withdrawal Period:** {withdrawal}")
        
        # Weather-Specific Advice
        weather_advice = result.get('weather_specific_advice', {})
        if weather_advice:
            with st.expander("🌦️ Weather-Based Application Timing"):
                impact = weather_advice.get('current_conditions_impact', '')
                if impact:
                    st.info(impact)
                
                best_time = weather_advice.get('best_spray_time', '')
                if best_time:
                    st.success(f"✅ **Best Time to Spray:** {best_time}")
                
                precautions = weather_advice.get('precautions', [])
                if precautions:
                    st.markdown("**Weather Precautions:**")
                    for precaution in precautions:
                        st.write(f"• {precaution}")
        
        # Prevention Strategies
        prevention = result.get('prevention_strategies', [])
        if prevention:
            with st.expander("🛡️ Prevention for Future Crops"):
                for strategy in prevention:
                    st.write(f"• {strategy}")
        
        # Monitoring Plan
        monitoring = result.get('monitoring', {})
        if monitoring:
            with st.expander("📊 Monitoring & Follow-up"):
                st.markdown(f"**Check Frequency:** {monitoring.get('check_frequency', 'Daily')}")
                
                col1, col2 = st.columns(2)
                
                with col1:
                    st.markdown("**👀 What to Watch:**")
                    for sign in monitoring.get('what_to_watch', []):
                        st.write(f"• {sign}")
                
                with col2:
                    timeline = monitoring.get('improvement_timeline', 'Unknown')
                    st.success(f"⏱️ **Expected Improvement:** {timeline}")
        
        # Expert Consultation
        expert = result.get('expert_consultation', {})
        if expert:
            needed = expert.get('needed', False)
            urgency = expert.get('urgency', 'not_needed')
            reason = expert.get('reason', '')
            
            if needed or urgency != 'not_needed':
                if urgency == 'immediate':
                    st.error(f"🚨 **URGENT: Consult agronomist IMMEDIATELY** - {reason}")
                elif urgency == 'within_24hrs':
                    st.warning(f"⚠️ **Consult agronomist within 24 hours** - {reason}")
                else:
                    st.info(f"ℹ️ **Consider consulting agronomist** - {reason}")
        
        # Estimated Impact
        impact = result.get('estimated_impact', {})
        if impact:
            with st.expander("📈 Expected Impact & Recovery"):
                col1, col2, col3 = st.columns(3)
                
                with col1:
                    recovery = impact.get('recovery_time', 'Unknown')
                    st.metric("⏱️ Recovery Time", recovery)
                
                with col2:
                    untreated = impact.get('yield_loss_if_untreated', 'Unknown')
                    st.metric("📉 Loss if Untreated", untreated)
                
                with col3:
                    treated = impact.get('yield_loss_if_treated', 'Minimal')
                    st.metric("📊 Loss if Treated", treated)
                
                spread = impact.get('spread_risk', '')
                if spread:
                    st.warning(f"⚠️ **Spread Risk:** {spread}")
        
        # Additional Tips
        tips = result.get('additional_tips', [])
        if tips:
            with st.expander("💡 Additional Farming Tips"):
                for tip in tips:
                    st.write(f"• {tip}")
    
    except Exception as e:
        logger.error(f"Error displaying crop diagnosis: {e}", exc_info=True)
        st.error(f"⚠️ Error displaying diagnosis: {str(e)}")
        
        with st.expander("🐛 Debug Information"):
            st.json(result)


# ==================== ANIMAL DIAGNOSIS DISPLAY ====================

def display_animal_diagnosis(result: Dict[str, Any]):
    """
    Display comprehensive animal health assessment results.
    
    Args:
        result: Diagnosis result from AnimalAgent
    """
    if not result:
        st.error("❌ No assessment result available")
        return
    
    try:
        # Handle parse errors
        if result.get('parse_error') or result.get('error'):
            st.warning("⚠️ Response formatting issue detected")
            
            if result.get('response_text'):
                st.markdown("### Raw Analysis:")
                st.write(result['response_text'])
            
            if result.get('error_message'):
                with st.expander("🐛 Error Details"):
                    st.error(result['error_message'])
            
            return
        
        assessment = result.get('assessment', {})
        
        # Main Assessment Card
        st.markdown('<div class="diagnosis-highlight">', unsafe_allow_html=True)
        st.markdown("### 🔍 Health Assessment")
        
        col1, col2 = st.columns(2)
        
        with col1:
            from utils.helpers import format_severity
            severity = assessment.get('severity', 'unknown')
            st.markdown(f"**Severity:** {format_severity(severity)}")
        
        with col2:
            confidence = assessment.get('confidence', 'N/A')
            st.markdown(f"**Confidence:** {confidence}")
        
        st.markdown("#### Likely Conditions:")
        conditions = assessment.get('likely_conditions', [])
        for condition in conditions:
            prob = condition.get('probability', 'unknown')
            cond_name = condition.get('condition', 'Unknown')
            reasoning = condition.get('reasoning', '')
            
            if prob == 'high':
                st.error(f"🔴 **{cond_name}** (High probability)")
            elif prob == 'medium':
                st.warning(f"🟡 **{cond_name}** (Medium probability)")
            else:
                st.info(f"🔵 **{cond_name}** (Low probability)")
            
            if reasoning:
                st.write(f"   *Reasoning:* {reasoning}")
        
        st.markdown('</div>', unsafe_allow_html=True)
        
        # Immediate First Aid
        first_aid = result.get('immediate_first_aid', [])
        if first_aid:
            with st.expander("⚡ IMMEDIATE FIRST AID REQUIRED", expanded=True):
                for i, action in enumerate(first_aid, 1):
                    st.markdown(f"**{i}.** {action}")
        
        # Home Treatment
        home_treatment = result.get('home_treatment', {})
        if home_treatment:
            mild_treatment = home_treatment.get('if_mild_to_moderate', {})
            
            if mild_treatment:
                with st.expander("🏠 Home Treatment (Mild to Moderate Cases)", expanded=True):
                    description = mild_treatment.get('description', '')
                    if description:
                        st.markdown(description)
                    
                    medications = mild_treatment.get('medications', [])
                    if medications:
                        st.markdown("**💊 Medications:**")
                        for med in medications:
                            st.write(f"• {med}")
                    
                    supportive_care = mild_treatment.get('supportive_care', [])
                    if supportive_care:
                        st.markdown("**🩺 Supportive Care:**")
                        for care in supportive_care:
                            st.write(f"• {care}")
                    
                    duration = mild_treatment.get('duration', '')
                    if duration:
                        st.info(f"⏱️ **Duration:** {duration}")
            
            # Monitoring
            monitoring = home_treatment.get('monitoring', {})
            if monitoring:
                with st.expander("📊 Monitoring Plan"):
                    frequency = monitoring.get('frequency', 'Every 6 hours')
                    st.write(f"**Check Frequency:** {frequency}")
                    
                    col1, col2 = st.columns(2)
                    
                    with col1:
                        st.markdown("**✅ Signs of Improvement:**")
                        for sign in monitoring.get('signs_of_improvement', []):
                            st.write(f"• {sign}")
                    
                    with col2:
                        st.markdown("**⚠️ Warning Signs:**")
                        for sign in monitoring.get('signs_of_worsening', []):
                            st.write(f"• {sign}")
        
        # Veterinary Consultation
        vet_consult = result.get('veterinary_consultation', {})
        if vet_consult:
            urgency = vet_consult.get('urgency', 'unknown')
            
            from utils.helpers import format_urgency
            
            if urgency == 'immediate':
                st.error("🚨 **CALL VETERINARIAN IMMEDIATELY**")
            elif urgency == 'within_6hrs':
                st.error("🔴 **Call veterinarian within 6 hours**")
            elif urgency == 'within_24hrs':
                st.warning("🟠 **Call veterinarian within 24 hours**")
            elif urgency == 'within_week':
                st.info("🟡 **Schedule vet visit within a week**")
            
            with st.expander("📞 When to Call Veterinarian"):
                criteria = vet_consult.get('criteria', [])
                if criteria:
                    st.markdown("**Call Vet If:**")
                    for criterion in criteria:
                        st.write(f"• {criterion}")
                
                what_to_tell = vet_consult.get('what_to_tell_vet', '')
                if what_to_tell:
                    st.info(f"**What to Tell Vet:** {what_to_tell}")
        
        # Isolation & Biosecurity
        biosecurity = result.get('isolation_and_biosecurity', {})
        if biosecurity:
            isolate = biosecurity.get('isolate_animal', False)
            
            if isolate:
                st.error("⚠️ **ISOLATE THIS ANIMAL IMMEDIATELY**")
                instructions = biosecurity.get('isolation_instructions', '')
                if instructions:
                    st.write(instructions)
            
            with st.expander("🦠 Biosecurity & Disease Control"):
                contagion = biosecurity.get('contagion_risk', '')
                if contagion:
                    st.warning(f"**Contagion Risk:** {contagion}")
                
                protection = biosecurity.get('protecting_other_animals', [])
                if protection:
                    st.markdown("**Protecting Other Animals:**")
                    for measure in protection:
                        st.write(f"• {measure}")
        
        # Prevention for Herd
        prevention = result.get('prevention_for_herd', [])
        if prevention:
            with st.expander("🛡️ Prevention for Rest of Herd/Flock"):
                for measure in prevention:
                    st.write(f"• {measure}")
        
        # Prognosis
        prognosis = result.get('prognosis', {})
        if prognosis:
            with st.expander("📈 Prognosis & Recovery"):
                col1, col2 = st.columns(2)
                
                with col1:
                    with_treatment = prognosis.get('with_treatment', 'Unknown')
                    st.success(f"**✅ With Treatment:** {with_treatment}")
                
                with col2:
                    without_treatment = prognosis.get('without_treatment', 'Unknown')
                    st.error(f"**❌ Without Treatment:** {without_treatment}")
                
                recovery_timeline = prognosis.get('recovery_timeline', '')
                if recovery_timeline:
                    st.write(f"**⏱️ Recovery Timeline:** {recovery_timeline}")
                
                long_term = prognosis.get('long_term_effects', '')
                if long_term:
                    st.write(f"**📊 Long-term Effects:** {long_term}")
        
        # Welfare Considerations
        welfare = result.get('welfare_considerations', {})
        if welfare:
            with st.expander("💚 Animal Welfare & Comfort"):
                pain_mgmt = welfare.get('pain_management', '')
                if pain_mgmt:
                    st.write(f"**Pain Management:** {pain_mgmt}")
                
                stress = welfare.get('stress_reduction', '')
                if stress:
                    st.write(f"**Stress Reduction:** {stress}")
                
                humane_endpoint = welfare.get('humane_endpoint', '')
                if humane_endpoint:
                    st.info(f"**Humane Endpoint:** {humane_endpoint}")
        
        # Additional Advice
        additional = result.get('additional_advice', [])
        if additional:
            with st.expander("💡 Additional Care Tips"):
                for tip in additional:
                    st.write(f"• {tip}")
    
    except Exception as e:
        logger.error(f"Error displaying animal diagnosis: {e}", exc_info=True)
        st.error(f"⚠️ Error displaying assessment: {str(e)}")
        
        with st.expander("🐛 Debug Information"):
            st.json(result)


# ==================== UTILITY COMPONENTS ====================

def display_loading_state(message: str = "Processing..."):
    """Display loading spinner with message"""
    with st.spinner(message):
        pass


def display_error_message(error: str, show_debug: bool = False):
    """Display user-friendly error message"""
    st.error(f"❌ {error}")
    
    if show_debug:
        with st.expander("🐛 Technical Details"):
            st.code(error)


def display_download_section(result: Dict[str, Any], category: str, location: str = ""):
    """
    Display download button for diagnosis report.
    
    Args:
        result: Diagnosis result
        category: 'crop' or 'animal'
        location: User location
    """
    try:
        from utils.helpers import create_download_data, generate_report_filename
        
        # Generate report
        additional_info = {'user_location': location} if location else None
        report_text = create_download_data(result, category, additional_info)
        
        # Generate filename
        filename = generate_report_filename(category)
        
        # Download button
        st.download_button(
            label="📥 Download Full Report",
            data=report_text,
            file_name=filename,
            mime="text/plain",
            help="Download complete diagnosis report as text file"
        )
        
    except Exception as e:
        logger.error(f"Error creating download: {e}")
        st.warning("⚠️ Could not generate download report")


def display_raw_json(result: Dict[str, Any]):
    """Display raw JSON response for debugging"""
    with st.expander("🔍 Raw JSON Response (Debug)"):
        st.json(result)


# ==================== TESTING ====================

def test_components():
    """Test component rendering"""
    print("🧪 Testing UI Components...\n")
    print("✅ Components module loaded successfully")
    print("   - display_header()")
    print("   - display_sidebar()")
    print("   - display_weather_widget()")
    print("   - display_vision_results()")
    print("   - display_crop_diagnosis()")
    print("   - display_animal_diagnosis()")
    print("   - display_download_section()")


if __name__ == "__main__":
    test_components()