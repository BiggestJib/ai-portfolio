# utils/location_components.py
"""
Streamlit components for browser-based geolocation.
Fixed version using session state and JavaScript injection.
"""

import streamlit as st
import streamlit.components.v1 as components
from typing import Optional, Dict


def inject_geolocation_script():
    """
    Inject JavaScript that stores location in Streamlit's query params.
    This is a workaround since components.html() doesn't return values directly.
    """
    
    # JavaScript that writes to session storage and triggers rerun
    location_js = """
    <script>
    // Check if we already have location data
    const hasLocation = sessionStorage.getItem('agrosage_has_location');
    
    if (!hasLocation) {
        console.log('Requesting geolocation...');
        
        if (navigator.geolocation) {
            navigator.geolocation.getCurrentPosition(
                function(position) {
                    console.log('Location obtained:', position.coords);
                    
                    // Store in session storage
                    sessionStorage.setItem('agrosage_latitude', position.coords.latitude);
                    sessionStorage.setItem('agrosage_longitude', position.coords.longitude);
                    sessionStorage.setItem('agrosage_has_location', 'true');
                    
                    // Trigger Streamlit rerun by modifying a hidden input
                    const event = new Event('streamlit:componentReady');
                    window.dispatchEvent(event);
                    
                    // Show success message
                    document.getElementById('status').innerHTML = 
                        '✅ Location detected! Refreshing...';
                    
                    // Reload page to update Streamlit
                    setTimeout(() => window.location.reload(), 500);
                },
                function(error) {
                    console.error('Geolocation error:', error);
                    
                    let errorMsg = '';
                    switch(error.code) {
                        case error.PERMISSION_DENIED:
                            errorMsg = '❌ Location access denied by user';
                            sessionStorage.setItem('agrosage_location_error', 'denied');
                            break;
                        case error.POSITION_UNAVAILABLE:
                            errorMsg = '❌ Location information unavailable';
                            sessionStorage.setItem('agrosage_location_error', 'unavailable');
                            break;
                        case error.TIMEOUT:
                            errorMsg = '❌ Location request timed out';
                            sessionStorage.setItem('agrosage_location_error', 'timeout');
                            break;
                    }
                    
                    document.getElementById('status').innerHTML = errorMsg;
                    sessionStorage.setItem('agrosage_has_location', 'failed');
                    
                    setTimeout(() => window.location.reload(), 1500);
                }
            );
        } else {
            document.getElementById('status').innerHTML = 
                '❌ Geolocation not supported by your browser';
            sessionStorage.setItem('agrosage_has_location', 'failed');
        }
    }
    </script>
    
    <div style="padding: 12px; background: #e3f2fd; border-radius: 8px; border-left: 4px solid #2196f3;">
        <div id="status" style="font-size: 14px; color: #1565c0; font-weight: 500;">
            📍 Requesting location access... Please allow when prompted.
        </div>
    </div>
    """
    
    components.html(location_js, height=80)


def get_stored_location() -> Optional[Dict[str, float]]:
    """
    Retrieve location from browser's session storage via JavaScript.
    
    Returns:
        Dict with 'latitude' and 'longitude' or None
    """
    
    # JavaScript to read from session storage and display
    read_js = """
    <script>
    const lat = sessionStorage.getItem('agrosage_latitude');
    const lon = sessionStorage.getItem('agrosage_longitude');
    const hasLocation = sessionStorage.getItem('agrosage_has_location');
    const error = sessionStorage.getItem('agrosage_location_error');
    
    if (hasLocation === 'true' && lat && lon) {
        document.getElementById('coords').innerHTML = 
            `<b>Coordinates:</b> ${parseFloat(lat).toFixed(4)}, ${parseFloat(lon).toFixed(4)}`;
        
        // Send to Python via streamlit (attempt - may not work in all cases)
        if (window.parent && window.parent.postMessage) {
            window.parent.postMessage({
                type: 'agrosage_location',
                latitude: parseFloat(lat),
                longitude: parseFloat(lon)
            }, '*');
        }
    } else if (hasLocation === 'failed') {
        if (error === 'denied') {
            document.getElementById('coords').innerHTML = 
                '⚠️ Location access was denied. Using IP-based detection instead.';
        } else {
            document.getElementById('coords').innerHTML = 
                '⚠️ Could not get browser location. Using IP-based detection.';
        }
    } else {
        document.getElementById('coords').innerHTML = 
            'ℹ️ No location data available yet.';
    }
    
    function clearLocation() {
        sessionStorage.removeItem('agrosage_latitude');
        sessionStorage.removeItem('agrosage_longitude');
        sessionStorage.removeItem('agrosage_has_location');
        sessionStorage.removeItem('agrosage_location_error');
        window.location.reload();
    }
    </script>
    
    <div style="padding: 10px; background: #f5f5f5; border-radius: 5px;">
        <div id="coords" style="font-size: 13px; color: #666;"></div>
        <button onclick="clearLocation()" style="margin-top: 8px; padding: 4px 12px; font-size: 12px; 
                background: #ff5252; color: white; border: none; border-radius: 4px; cursor: pointer;">
            Clear & Re-detect
        </button>
    </div>
    """
    
    components.html(read_js, height=90)
    
    # Try to read from session state (populated by JavaScript via postMessage)
    return st.session_state.get('browser_coords', None)


def clear_browser_location():
    """Clear stored browser location"""
    clear_js = """
    <script>
    sessionStorage.removeItem('agrosage_latitude');
    sessionStorage.removeItem('agrosage_longitude');
    sessionStorage.removeItem('agrosage_has_location');
    sessionStorage.removeItem('agrosage_location_error');
    document.getElementById('status').innerHTML = '✅ Location data cleared';
    setTimeout(() => window.location.reload(), 500);
    </script>
    <div id="status">Clearing location data...</div>
    """
    components.html(clear_js, height=50)


# ============= SIMPLIFIED APPROACH FOR display_sidebar() =============

def display_location_section():
    """
    Simplified location section that works reliably.
    Uses IP-based detection (no browser permission needed).
    """
    from utils.location_service import get_location_service
    
    st.markdown("### 📍 Location")
    
    # Initialize session state
    if 'location_data' not in st.session_state:
        st.session_state.location_data = None
    if 'location_auto_detected' not in st.session_state:
        st.session_state.location_auto_detected = False
    
    # Auto-detect on first load (IP-based - reliable & no permission needed)
    if not st.session_state.location_auto_detected:
        with st.spinner("🌍 Auto-detecting location..."):
            location_service = get_location_service()
            location = location_service.get_location_from_ip()
            
            if location:
                st.session_state.location_data = location
                st.session_state.location_auto_detected = True
                st.success(f"✅ Auto-detected: {location.to_string()}")
    
    # Show current location
    if st.session_state.location_data:
        location_data = st.session_state.location_data
        
        st.info(f"**📍 Current:** {location_data.to_string()}")
        
        # Quick re-detect button
        col1, col2 = st.columns(2)
        with col1:
            if st.button("🔄 Re-detect", use_container_width=True):
                location_service = get_location_service()
                location = location_service.get_location_from_ip()
                if location:
                    st.session_state.location_data = location
                    st.success("✅ Location updated")
                    st.rerun()
        
        with col2:
            if st.button("✏️ Edit", use_container_width=True):
                st.session_state.show_location_editor = True
        
        # Manual editor (shown when Edit clicked)
        if st.session_state.get('show_location_editor', False):
            with st.form("location_form"):
                st.caption("Enter location manually:")
                manual_location = st.text_input(
                    "Location",
                    value=location_data.to_string(),
                    placeholder="City, Country"
                )
                
                col1, col2 = st.columns(2)
                with col1:
                    if st.form_submit_button("💾 Save", use_container_width=True):
                        location_service = get_location_service()
                        st.session_state.location_data = location_service.parse_location_string(manual_location)
                        st.session_state.show_location_editor = False
                        st.success("✅ Location saved")
                        st.rerun()
                
                with col2:
                    if st.form_submit_button("❌ Cancel", use_container_width=True):
                        st.session_state.show_location_editor = False
                        st.rerun()
    
    else:
        # Fallback if auto-detection failed
        st.warning("⚠️ Auto-detection failed")
        manual_location = st.text_input(
            "Enter your location",
            value="Lagos, Nigeria",
            placeholder="City, Country"
        )
        
        if st.button("💾 Save Location"):
            location_service = get_location_service()
            st.session_state.location_data = location_service.parse_location_string(manual_location)
            st.session_state.location_auto_detected = True
            st.rerun()
    
    # Return final location string
    if st.session_state.location_data:
        return st.session_state.location_data.to_string()
    else:
        return "Lagos, Nigeria"  # Fallback