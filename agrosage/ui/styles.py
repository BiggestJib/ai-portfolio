# ui/styles.py
"""
Custom CSS Styles for AgroSage Application.

Provides professional, accessible, and responsive styling
for the Streamlit interface with support for:
- Light/Dark themes
- Mobile responsiveness
- Accessibility (WCAG 2.1 AA)
- Print styles
- Loading states
"""


def get_custom_css() -> str:
    """
    Get comprehensive custom CSS for the application.
    
    Returns:
        CSS string for st.markdown(..., unsafe_allow_html=True)
    """
    return """
    <style>
    /* ==================== ROOT VARIABLES ==================== */
    :root {
        --primary-color: #27ae60;
        --primary-dark: #229954;
        --primary-light: #2ecc71;
        --secondary-color: #3498db;
        --success-color: #28a745;
        --warning-color: #ffc107;
        --danger-color: #dc3545;
        --info-color: #17a2b8;
        --light-bg: #f8f9fa;
        --dark-text: #2c3e50;
        --light-text: #7f8c8d;
        --border-radius: 8px;
        --transition: all 0.3s ease;
    }
    
    /* ==================== TYPOGRAPHY ==================== */
    .main-header {
        font-size: 3rem;
        font-weight: bold;
        text-align: center;
        background: linear-gradient(120deg, var(--primary-light), var(--primary-dark));
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        background-clip: text;
        margin-bottom: 0.5rem;
        padding: 1rem 0;
    }
    
    .sub-header {
        text-align: center;
        color: var(--light-text);
        font-size: 1.2rem;
        margin-bottom: 2rem;
        font-weight: 400;
    }
    
    .section-header {
        font-size: 1.5rem;
        font-weight: 600;
        color: var(--dark-text);
        margin-top: 2rem;
        margin-bottom: 1rem;
        border-bottom: 2px solid var(--primary-color);
        padding-bottom: 0.5rem;
    }
    
    /* ==================== CARDS & CONTAINERS ==================== */
    .metric-card {
        background: linear-gradient(135deg, #f8f9fa 0%, #e9ecef 100%);
        padding: 1.5rem;
        border-radius: var(--border-radius);
        border-left: 5px solid var(--primary-color);
        box-shadow: 0 2px 8px rgba(0,0,0,0.08);
        margin-bottom: 1rem;
        transition: var(--transition);
    }
    
    .metric-card:hover {
        box-shadow: 0 4px 12px rgba(0,0,0,0.12);
        transform: translateY(-2px);
    }
    
    .result-card {
        background: white;
        padding: 2rem;
        border-radius: var(--border-radius);
        box-shadow: 0 2px 8px rgba(0,0,0,0.08);
        margin: 1rem 0;
    }
    
    /* ==================== STATUS BOXES ==================== */
    .success-box {
        background: #d4edda;
        color: #155724;
        padding: 1rem;
        border-radius: var(--border-radius);
        border-left: 5px solid var(--success-color);
        margin: 1rem 0;
    }
    
    .warning-box {
        background: #fff3cd;
        color: #856404;
        padding: 1rem;
        border-radius: var(--border-radius);
        border-left: 5px solid var(--warning-color);
        margin: 1rem 0;
    }
    
    .danger-box {
        background: #f8d7da;
        color: #721c24;
        padding: 1rem;
        border-radius: var(--border-radius);
        border-left: 5px solid var(--danger-color);
        margin: 1rem 0;
    }
    
    .info-box {
        background: #d1ecf1;
        color: #0c5460;
        padding: 1rem;
        border-radius: var(--border-radius);
        border-left: 5px solid var(--info-color);
        margin: 1rem 0;
    }
    
    .emergency-box {
        background: #ffebee;
        color: #c62828;
        padding: 1.5rem;
        border-radius: var(--border-radius);
        border: 3px solid var(--danger-color);
        margin: 1rem 0;
        font-weight: 600;
        animation: pulse-border 2s infinite;
    }
    
    @keyframes pulse-border {
        0%, 100% { border-color: var(--danger-color); }
        50% { border-color: #ff6b6b; }
    }
    
    /* ==================== BUTTONS ==================== */
    .stButton>button {
        width: 100%;
        border-radius: var(--border-radius);
        font-weight: 600;
        padding: 0.75rem 1.5rem;
        transition: var(--transition);
        border: none;
    }
    
    .stButton>button:hover {
        transform: translateY(-2px);
        box-shadow: 0 4px 12px rgba(0,0,0,0.15);
    }
    
    .stButton>button:active {
        transform: translateY(0);
    }
    
    .stButton>button:focus {
        outline: 3px solid var(--primary-color);
        outline-offset: 2px;
    }
    
    /* Primary button style */
    .stButton>button[kind="primary"] {
        background: linear-gradient(135deg, var(--primary-light), var(--primary-dark));
        color: white;
    }
    
    /* ==================== FILE UPLOADER ==================== */
    .uploadedFile {
        border: 2px dashed var(--primary-color);
        border-radius: var(--border-radius);
        padding: 1rem;
        background: rgba(46, 204, 113, 0.05);
    }
    
    .stFileUploader>div>div {
        border-radius: var(--border-radius);
    }
    
    /* ==================== EXPANDER ==================== */
    .streamlit-expanderHeader {
        background-color: var(--light-bg);
        border-radius: var(--border-radius);
        font-weight: 600;
        padding: 1rem;
        transition: var(--transition);
    }
    
    .streamlit-expanderHeader:hover {
        background-color: #e9ecef;
    }
    
    /* ==================== TABS ==================== */
    .stTabs [data-baseweb="tab-list"] {
        gap: 1rem;
        background: var(--light-bg);
        padding: 0.5rem;
        border-radius: var(--border-radius);
    }
    
    .stTabs [data-baseweb="tab"] {
        font-size: 1.1rem;
        font-weight: 600;
        padding: 1rem 2rem;
        border-radius: var(--border-radius);
        transition: var(--transition);
    }
    
    .stTabs [data-baseweb="tab"]:hover {
        background-color: rgba(46, 204, 113, 0.1);
    }
    
    .stTabs [data-baseweb="tab"][aria-selected="true"] {
        background-color: var(--primary-color);
        color: white;
    }
    
    /* ==================== INPUT FIELDS ==================== */
    .stTextInput>div>div>input,
    .stTextArea>div>div>textarea {
        border-radius: var(--border-radius);
        border: 2px solid #e9ecef;
        transition: var(--transition);
    }
    
    .stTextInput>div>div>input:focus,
    .stTextArea>div>div>textarea:focus {
        border-color: var(--primary-color);
        box-shadow: 0 0 0 3px rgba(46, 204, 113, 0.1);
    }
    
    /* ==================== SELECT BOX ==================== */
    .stSelectbox>div>div {
        border-radius: var(--border-radius);
    }
    
    /* ==================== PROGRESS BAR ==================== */
    .stProgress>div>div>div>div {
        background: linear-gradient(90deg, var(--primary-light), var(--primary-dark));
    }
    
    /* ==================== SPINNER ==================== */
    .stSpinner>div {
        border-top-color: var(--primary-color);
    }
    
    /* ==================== LOADING STATE ==================== */
    .loading {
        animation: pulse 2s ease-in-out infinite;
    }
    
    @keyframes pulse {
        0%, 100% { opacity: 1; }
        50% { opacity: 0.5; }
    }
    
    /* ==================== BADGES ==================== */
    .badge {
        display: inline-block;
        padding: 0.35em 0.65em;
        font-size: 0.85em;
        font-weight: 700;
        line-height: 1;
        text-align: center;
        white-space: nowrap;
        vertical-align: baseline;
        border-radius: 0.375rem;
    }
    
    .badge-success {
        background-color: var(--success-color);
        color: white;
    }
    
    .badge-warning {
        background-color: var(--warning-color);
        color: #212529;
    }
    
    .badge-danger {
        background-color: var(--danger-color);
        color: white;
    }
    
    /* ==================== DIVIDER ==================== */
    hr {
        margin: 2rem 0;
        border: none;
        border-top: 2px solid #e9ecef;
    }
    
    /* ==================== RESPONSIVE DESIGN ==================== */
    @media (max-width: 768px) {
        .main-header {
            font-size: 2rem;
        }
        
        .sub-header {
            font-size: 1rem;
        }
        
        .stTabs [data-baseweb="tab"] {
            padding: 0.5rem 1rem;
            font-size: 0.9rem;
        }
        
        .metric-card {
            padding: 1rem;
        }
        
        .stButton>button {
            padding: 0.5rem 1rem;
        }
    }
    
    @media (max-width: 480px) {
        .main-header {
            font-size: 1.5rem;
        }
        
        .stTabs [data-baseweb="tab-list"] {
            gap: 0.5rem;
        }
    }
    
    /* ==================== DARK MODE ==================== */
    @media (prefers-color-scheme: dark) {
        :root {
            --light-bg: #1e1e1e;
            --dark-text: #e0e0e0;
            --light-text: #b0b0b0;
        }
        
        .metric-card {
            background: linear-gradient(135deg, #2b2b2b 0%, #1a1a1a 100%);
            box-shadow: 0 2px 8px rgba(255,255,255,0.05);
        }
        
        .result-card {
            background: #2b2b2b;
            box-shadow: 0 2px 8px rgba(255,255,255,0.05);
        }
        
        .streamlit-expanderHeader {
            background-color: #2b2b2b;
        }
        
        .stTabs [data-baseweb="tab-list"] {
            background: #2b2b2b;
        }
    }
    
    /* ==================== PRINT STYLES ==================== */
    @media print {
        .stButton,
        .stFileUploader,
        .stDownloadButton {
            display: none !important;
        }
        
        .main-header {
            color: black !important;
            -webkit-text-fill-color: black !important;
        }
        
        .metric-card,
        .result-card {
            box-shadow: none;
            border: 1px solid #ccc;
        }
        
        @page {
            margin: 2cm;
        }
    }
    
    /* ==================== ACCESSIBILITY ==================== */
    /* Focus visible for keyboard navigation */
    *:focus-visible {
        outline: 3px solid var(--primary-color);
        outline-offset: 2px;
    }
    
    /* Skip to content link */
    .skip-to-content {
        position: absolute;
        top: -40px;
        left: 0;
        background: var(--primary-color);
        color: white;
        padding: 8px;
        text-decoration: none;
        z-index: 100;
    }
    
    .skip-to-content:focus {
        top: 0;
    }
    
    /* High contrast mode support */
    @media (prefers-contrast: high) {
        .metric-card,
        .result-card {
            border: 2px solid currentColor;
        }
        
        .stButton>button {
            border: 2px solid currentColor;
        }
    }
    
    /* Reduced motion for accessibility */
    @media (prefers-reduced-motion: reduce) {
        * {
            animation-duration: 0.01ms !important;
            animation-iteration-count: 1 !important;
            transition-duration: 0.01ms !important;
        }
    }
    
    /* ==================== STREAMLIT SPECIFIC ==================== */
    /* Hide Streamlit branding */
    #MainMenu {
        visibility: hidden;
    }
    
    footer {
        visibility: hidden;
    }
    
    /* Hide deploy button */
    .stDeployButton {
        display: none;
    }
    
    /* Adjust padding */
    .block-container {
        padding-top: 2rem;
        padding-bottom: 2rem;
    }
    
    /* ==================== CUSTOM COMPONENTS ==================== */
    /* Weather widget */
    .weather-widget {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        padding: 1.5rem;
        border-radius: var(--border-radius);
        box-shadow: 0 4px 12px rgba(0,0,0,0.15);
    }
    
    /* Diagnosis result highlight */
    .diagnosis-highlight {
        background: linear-gradient(135deg, rgba(46, 204, 113, 0.1), rgba(39, 174, 96, 0.05));
        border-left: 5px solid var(--primary-color);
        padding: 1.5rem;
        border-radius: var(--border-radius);
        margin: 1rem 0;
    }
    
    /* Timeline */
    .timeline-item {
        border-left: 3px solid var(--primary-color);
        padding-left: 1.5rem;
        margin-bottom: 1.5rem;
        position: relative;
    }
    
    .timeline-item::before {
        content: "";
        position: absolute;
        left: -8px;
        top: 0;
        width: 13px;
        height: 13px;
        border-radius: 50%;
        background: var(--primary-color);
        border: 3px solid white;
    }
    
    /* Stats row */
    .stats-row {
        display: flex;
        gap: 1rem;
        flex-wrap: wrap;
        margin: 1rem 0;
    }
    
    .stat-item {
        flex: 1;
        min-width: 200px;
        text-align: center;
        padding: 1rem;
        background: var(--light-bg);
        border-radius: var(--border-radius);
    }
    
    .stat-value {
        font-size: 2rem;
        font-weight: bold;
        color: var(--primary-color);
    }
    
    .stat-label {
        color: var(--light-text);
        font-size: 0.9rem;
        margin-top: 0.5rem;
    }
    
    </style>
    """


def get_component_styles() -> dict:
    """
    Get CSS classes for specific components.
    
    Returns:
        Dictionary of component class names
    """
    return {
        'success': 'success-box',
        'warning': 'warning-box',
        'danger': 'danger-box',
        'info': 'info-box',
        'emergency': 'emergency-box',
        'metric': 'metric-card',
        'result': 'result-card',
        'weather': 'weather-widget',
        'diagnosis': 'diagnosis-highlight',
        'timeline': 'timeline-item',
        'badge_success': 'badge badge-success',
        'badge_warning': 'badge badge-warning',
        'badge_danger': 'badge badge-danger',
    }


def get_emoji_set() -> dict:
    """
    Get standardized emoji set for the application.
    
    Returns:
        Dictionary of emoji categories
    """
    return {
        'status': {
            'success': '✅',
            'warning': '⚠️',
            'error': '❌',
            'info': 'ℹ️',
            'loading': '⏳',
        },
        'severity': {
            'low': '🟢',
            'medium': '🟡',
            'high': '🟠',
            'critical': '🔴',
            'emergency': '🚨',
        },
        'category': {
            'crop': '🌱',
            'animal': '🐄',
            'weather': '🌤️',
            'location': '📍',
            'calendar': '📅',
            'doctor': '👨‍⚕️',
            'medicine': '💊',
            'safety': '🛡️',
        },
        'actions': {
            'upload': '📤',
            'download': '📥',
            'analyze': '🔬',
            'report': '📊',
            'help': '❓',
            'settings': '⚙️',
        }
    }


# Example usage functions
def create_status_box(message: str, box_type: str = 'info') -> str:
    """
    Create HTML for a status box.
    
    Args:
        message: Message to display
        box_type: Type of box (success/warning/danger/info)
        
    Returns:
        HTML string
    """
    return f'<div class="{box_type}-box">{message}</div>'


def create_metric_card(title: str, value: str, subtitle: str = "") -> str:
    """
    Create HTML for a metric card.
    
    Args:
        title: Card title
        value: Main value to display
        subtitle: Optional subtitle
        
    Returns:
        HTML string
    """
    html = f"""
    <div class="metric-card">
        <h3>{title}</h3>
        <div style="font-size: 2rem; font-weight: bold; color: var(--primary-color);">
            {value}
        </div>
    """
    
    if subtitle:
        html += f'<div style="color: var(--light-text); margin-top: 0.5rem;">{subtitle}</div>'
    
    html += '</div>'
    
    return html


def test_styles():
    """Test style generation"""
    print("🧪 Testing Styles...\n")
    
    # Test CSS generation
    css = get_custom_css()
    print(f"1. Generated CSS length: {len(css)} characters")
    
    # Test component styles
    components = get_component_styles()
    print(f"2. Component styles: {len(components)} components")
    
    # Test emoji set
    emojis = get_emoji_set()
    print(f"3. Emoji categories: {len(emojis)} categories")
    
    print("\n✅ Style system ready")


if __name__ == "__main__":
    test_styles()
