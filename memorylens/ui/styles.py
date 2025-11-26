#ui/styles.py
from enum import Enum
from typing import Dict, Any

class Theme(str, Enum):
    """Theme modes"""
    DARK = "dark"
    LIGHT = "light"
    AUTO = "auto"

class ColorScheme(str, Enum):
    """Color scheme presets"""
    PURPLE = "purple"  # Default
    BLUE = "blue"
    GREEN = "green"
    ORANGE = "orange"
    PINK = "pink"

# Color palettes
COLOR_PALETTES = {
    ColorScheme.PURPLE: {
        'primary': '#6366f1',
        'secondary': '#8b5cf6',
        'accent': '#a855f7',
        'gradient_start': '#667eea',
        'gradient_end': '#764ba2',
    },
    ColorScheme.BLUE: {
        'primary': '#3b82f6',
        'secondary': '#2563eb',
        'accent': '#60a5fa',
        'gradient_start': '#3b82f6',
        'gradient_end': '#1e40af',
    },
    ColorScheme.GREEN: {
        'primary': '#10b981',
        'secondary': '#059669',
        'accent': '#34d399',
        'gradient_start': '#10b981',
        'gradient_end': '#047857',
    },
    ColorScheme.ORANGE: {
        'primary': '#f59e0b',
        'secondary': '#d97706',
        'accent': '#fbbf24',
        'gradient_start': '#f59e0b',
        'gradient_end': '#ea580c',
    },
    ColorScheme.PINK: {
        'primary': '#ec4899',
        'secondary': '#db2777',
        'accent': '#f472b6',
        'gradient_start': '#ec4899',
        'gradient_end': '#be185d',
    },
}

def get_custom_css(
    theme: Theme = Theme.DARK,
    color_scheme: ColorScheme = ColorScheme.PURPLE,
    enable_animations: bool = True,
    enable_glassmorphism: bool = True
) -> str:
    """
    🎨 PRODUCTION-GRADE CSS WITH ADVANCED FEATURES
    
    Features:
    - Dark/Light mode support
    - Multiple color schemes
    - Glassmorphism effects
    - Smooth animations
    - Responsive design
    - Accessibility (WCAG 2.1 AA)
    - Modern gradient effects
    - Custom scrollbars
    - Loading states
    - Micro-interactions
    
    Args:
        theme: Theme mode (dark/light/auto)
        color_scheme: Color palette
        enable_animations: Enable smooth animations
        enable_glassmorphism: Enable glass effects
        
    Returns:
        CSS string
    """
    
    colors = COLOR_PALETTES[color_scheme]
    
    # Base colors (theme-dependent)
    if theme == Theme.DARK:
        bg_primary = '#0f172a'
        bg_secondary = '#1e293b'
        bg_tertiary = '#334155'
        text_primary = '#f1f5f9'
        text_secondary = '#94a3b8'
        text_tertiary = '#64748b'
    else:  # LIGHT
        bg_primary = '#ffffff'
        bg_secondary = '#f8fafc'
        bg_tertiary = '#e2e8f0'
        text_primary = '#0f172a'
        text_secondary = '#475569'
        text_tertiary = '#64748b'
    
    # Animation keyframes
        # Animation keyframes
    animations = f"""
      /* 🎬 ANIMATIONS */
      @keyframes fadeIn {{
          from {{ opacity: 0; transform: translateY(10px); }}
          to {{ opacity: 1; transform: translateY(0); }}
      }}

      @keyframes slideIn {{
          from {{ opacity: 0; transform: translateX(-20px); }}
          to {{ opacity: 1; transform: translateX(0); }}
      }}

      @keyframes pulse {{
          0%, 100% {{ opacity: 1; }}
          50% {{ opacity: 0.5; }}
      }}

      @keyframes shimmer {{
          0% {{ background-position: -1000px 0; }}
          100% {{ background-position: 1000px 0; }}
      }}

      @keyframes glow {{
          0%, 100% {{ box-shadow: 0 0 20px rgba({int(colors['primary'][1:3], 16)}, {int(colors['primary'][3:5], 16)}, {int(colors['primary'][5:7], 16)}, 0.3); }}
          50% {{ box-shadow: 0 0 40px rgba({int(colors['primary'][1:3], 16)}, {int(colors['primary'][3:5], 16)}, {int(colors['primary'][5:7], 16)}, 0.6); }}
      }}

      @keyframes rotate {{
          from {{ transform: rotate(0deg); }}
          to {{ transform: rotate(360deg); }}
      }}
      """ if enable_animations else ""

    
    # Glassmorphism effects
    glass_effect = """
    backdrop-filter: blur(10px) saturate(180%);
    -webkit-backdrop-filter: blur(10px) saturate(180%);
    background-color: rgba(30, 41, 59, 0.7);
    border: 1px solid rgba(255, 255, 255, 0.1);
    """ if enable_glassmorphism and theme == Theme.DARK else ""
    
    return f"""
    <style>
    /* 🎨 ROOT VARIABLES */
    :root {{
        /* Colors */
        --primary-color: {colors['primary']};
        --secondary-color: {colors['secondary']};
        --accent-color: {colors['accent']};
        --gradient-start: {colors['gradient_start']};
        --gradient-end: {colors['gradient_end']};
        
        --success-color: #10b981;
        --warning-color: #f59e0b;
        --danger-color: #ef4444;
        --info-color: {colors['primary']};
        
        --background-primary: {bg_primary};
        --background-secondary: {bg_secondary};
        --background-tertiary: {bg_tertiary};
        
        --text-primary: {text_primary};
        --text-secondary: {text_secondary};
        --text-tertiary: {text_tertiary};
        
        /* Spacing */
        --spacing-xs: 0.25rem;
        --spacing-sm: 0.5rem;
        --spacing-md: 1rem;
        --spacing-lg: 1.5rem;
        --spacing-xl: 2rem;
        
        /* Border radius */
        --radius-sm: 6px;
        --radius-md: 12px;
        --radius-lg: 16px;
        --radius-xl: 24px;
        
        /* Shadows */
        --shadow-sm: 0 1px 2px 0 rgba(0, 0, 0, 0.05);
        --shadow-md: 0 4px 6px -1px rgba(0, 0, 0, 0.1);
        --shadow-lg: 0 10px 15px -3px rgba(0, 0, 0, 0.1);
        --shadow-xl: 0 20px 25px -5px rgba(0, 0, 0, 0.1);
        --shadow-glow: 0 0 20px rgba({int(colors['primary'][1:3], 16)}, {int(colors['primary'][3:5], 16)}, {int(colors['primary'][5:7], 16)}, 0.3);
        
        /* Transitions */
        --transition-fast: 150ms cubic-bezier(0.4, 0, 0.2, 1);
        --transition-base: 300ms cubic-bezier(0.4, 0, 0.2, 1);
        --transition-slow: 500ms cubic-bezier(0.4, 0, 0.2, 1);
    }}
    
    {animations}
    
    /* 🌐 GLOBAL STYLES */
    * {{
        box-sizing: border-box;
    }}
    
    body {{
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', 'Roboto', sans-serif;
        background: var(--background-primary);
        color: var(--text-primary);
    }}
    
    /* 🎯 MAIN HEADER */
    .main-header {{
        font-size: clamp(2rem, 5vw, 3.5rem);
        font-weight: 900;
        text-align: center;
        background: linear-gradient(135deg, var(--gradient-start) 0%, var(--gradient-end) 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        background-clip: text;
        margin-bottom: 0.5rem;
        letter-spacing: -0.02em;
        line-height: 1.2;
        {"animation: fadeIn var(--transition-slow) ease-out;" if enable_animations else ""}
    }}
    
    .main-header::after {{
        content: '';
        display: block;
        width: 100px;
        height: 4px;
        background: linear-gradient(90deg, var(--gradient-start), var(--gradient-end));
        margin: 1rem auto;
        border-radius: 2px;
    }}
    
    .sub-header {{
        text-align: center;
        color: var(--text-secondary);
        font-size: clamp(1rem, 2vw, 1.3rem);
        margin-bottom: 2rem;
        font-weight: 400;
        line-height: 1.6;
        {"animation: fadeIn var(--transition-slow) 0.2s ease-out;" if enable_animations else ""}
    }}
    
    /* 💳 MEMORY CARDS */
    .memory-card {{
        background: var(--background-secondary);
        {glass_effect}
        border-left: 4px solid var(--primary-color);
        padding: var(--spacing-lg);
        border-radius: var(--radius-md);
        margin-bottom: var(--spacing-md);
        box-shadow: var(--shadow-md);
        transition: all var(--transition-base);
        position: relative;
        overflow: hidden;
        {"animation: slideIn var(--transition-base) ease-out;" if enable_animations else ""}
    }}
    
    .memory-card::before {{
        content: '';
        position: absolute;
        top: 0;
        left: 0;
        width: 100%;
        height: 100%;
        background: linear-gradient(135deg, 
            rgba({int(colors['primary'][1:3], 16)}, {int(colors['primary'][3:5], 16)}, {int(colors['primary'][5:7], 16)}, 0.05) 0%, 
            transparent 100%);
        opacity: 0;
        transition: opacity var(--transition-base);
        pointer-events: none;
    }}
    
    .memory-card:hover {{
        transform: translateY(-4px);
        box-shadow: var(--shadow-xl), var(--shadow-glow);
    }}
    
    .memory-card:hover::before {{
        opacity: 1;
    }}
    
    /* 📊 STAT CARDS */
    .stat-card {{
        background: linear-gradient(135deg, var(--gradient-start) 0%, var(--gradient-end) 100%);
        padding: var(--spacing-xl);
        border-radius: var(--radius-lg);
        text-align: center;
        color: white;
        box-shadow: var(--shadow-lg);
        position: relative;
        overflow: hidden;
        transition: all var(--transition-base);
    }}
    
    .stat-card::before {{
        content: '';
        position: absolute;
        top: -50%;
        left: -50%;
        width: 200%;
        height: 200%;
        background: radial-gradient(circle, rgba(255, 255, 255, 0.1) 0%, transparent 70%);
        opacity: 0;
        transition: opacity var(--transition-base);
    }}
    
    .stat-card:hover {{
        transform: translateY(-4px) scale(1.02);
        box-shadow: var(--shadow-xl);
    }}
    
    .stat-card:hover::before {{
        opacity: 1;
    }}
    
    .stat-value {{
        font-size: clamp(2rem, 4vw, 2.5rem);
        font-weight: 900;
        margin: 0.5rem 0;
        letter-spacing: -0.02em;
        {"animation: fadeIn var(--transition-slow) ease-out;" if enable_animations else ""}
    }}
    
    .stat-label {{
        font-size: 0.875rem;
        opacity: 0.95;
        text-transform: uppercase;
        letter-spacing: 0.1em;
        font-weight: 600;
    }}
    
    /* 📅 MEMORY TIMELINE */
    .timeline-container {{
        position: relative;
        padding-left: 40px;
        margin-top: var(--spacing-xl);
    }}
    
    .timeline-item {{
        position: relative;
        padding-bottom: var(--spacing-xl);
        {"animation: slideIn var(--transition-base) ease-out;" if enable_animations else ""}
    }}
    
    .timeline-item::before {{
        content: '';
        position: absolute;
        left: -28px;
        top: 0;
        width: 16px;
        height: 16px;
        border-radius: 50%;
        background: var(--primary-color);
        border: 4px solid var(--background-primary);
        box-shadow: 0 0 0 2px var(--primary-color);
        z-index: 2;
        transition: all var(--transition-base);
    }}
    
    .timeline-item:hover::before {{
        transform: scale(1.3);
        box-shadow: 0 0 0 4px rgba({int(colors['primary'][1:3], 16)}, {int(colors['primary'][3:5], 16)}, {int(colors['primary'][5:7], 16)}, 0.3);
    }}
    
    .timeline-item::after {{
        content: '';
        position: absolute;
        left: -21px;
        top: 20px;
        width: 2px;
        height: calc(100% - 20px);
        background: linear-gradient(180deg, var(--primary-color) 0%, var(--background-tertiary) 100%);
    }}
    
    .timeline-item:last-child::after {{
        display: none;
    }}
    
    /* 💬 CHAT MESSAGES */
    .user-message {{
        background: linear-gradient(135deg, var(--gradient-start) 0%, var(--gradient-end) 100%);
        color: white;
        padding: var(--spacing-md) var(--spacing-lg);
        border-radius: var(--radius-lg) var(--radius-lg) var(--radius-sm) var(--radius-lg);
        margin: var(--spacing-sm) 0;
        max-width: 80%;
        margin-left: auto;
        box-shadow: var(--shadow-md);
        word-wrap: break-word;
        {"animation: slideIn var(--transition-base) ease-out;" if enable_animations else ""}
    }}
    
    .assistant-message {{
        background: var(--background-secondary);
        {glass_effect}
        color: var(--text-primary);
        padding: var(--spacing-md) var(--spacing-lg);
        border-radius: var(--radius-lg) var(--radius-lg) var(--radius-lg) var(--radius-sm);
        margin: var(--spacing-sm) 0;
        max-width: 80%;
        border-left: 4px solid var(--primary-color);
        box-shadow: var(--shadow-md);
        word-wrap: break-word;
        {"animation: slideIn var(--transition-base) ease-out;" if enable_animations else ""}
    }}
    
    /* 🎛️ BUTTONS */
    .stButton>button {{
        border-radius: var(--radius-md);
        font-weight: 600;
        padding: 0.75rem 1.5rem;
        transition: all var(--transition-base);
        border: none;
        background: linear-gradient(135deg, var(--gradient-start) 0%, var(--gradient-end) 100%);
        color: white;
        box-shadow: var(--shadow-md);
        font-size: 1rem;
    }}
    
    .stButton>button:hover {{
        transform: translateY(-2px);
        box-shadow: var(--shadow-xl), var(--shadow-glow);
    }}
    
    .stButton>button:active {{
        transform: translateY(0);
    }}
    
    /* 📁 FILE UPLOADER */
    .uploadedFile {{
        border: 2px dashed var(--primary-color);
        border-radius: var(--radius-md);
        padding: var(--spacing-lg);
        background: rgba({int(colors['primary'][1:3], 16)}, {int(colors['primary'][3:5], 16)}, {int(colors['primary'][5:7], 16)}, 0.05);
        transition: all var(--transition-base);
    }}
    
    .uploadedFile:hover {{
        background: rgba({int(colors['primary'][1:3], 16)}, {int(colors['primary'][3:5], 16)}, {int(colors['primary'][5:7], 16)}, 0.1);
        border-color: var(--accent-color);
    }}
    
    /* 📂 EXPANDER */
    .streamlit-expanderHeader {{
        background: var(--background-secondary);
        {glass_effect}
        border-radius: var(--radius-md);
        font-weight: 600;
        padding: var(--spacing-md);
        transition: all var(--transition-base);
    }}
    
    .streamlit-expanderHeader:hover {{
        background: var(--background-tertiary);
    }}
    
    /* 📑 TABS */
    .stTabs [data-baseweb="tab-list"] {{
        gap: var(--spacing-sm);
        background: var(--background-secondary);
        padding: var(--spacing-sm);
        border-radius: var(--radius-lg);
        box-shadow: var(--shadow-sm);
    }}
    
    .stTabs [data-baseweb="tab"] {{
        font-size: 1rem;
        font-weight: 600;
        padding: var(--spacing-md) var(--spacing-lg);
        border-radius: var(--radius-md);
        background: transparent;
        transition: all var(--transition-base);
        color: var(--text-secondary);
    }}
    
    .stTabs [data-baseweb="tab"]:hover {{
        background: rgba({int(colors['primary'][1:3], 16)}, {int(colors['primary'][3:5], 16)}, {int(colors['primary'][5:7], 16)}, 0.1);
        color: var(--text-primary);
    }}
    
    .stTabs [aria-selected="true"] {{
        background: linear-gradient(135deg, var(--gradient-start) 0%, var(--gradient-end) 100%);
        color: white;
        box-shadow: var(--shadow-md);
    }}
    
    /* 📊 METRIC STYLING */
    .stMetric {{
        background: var(--background-secondary);
        {glass_effect}
        padding: var(--spacing-lg);
        border-radius: var(--radius-md);
        border-left: 4px solid var(--primary-color);
        box-shadow: var(--shadow-sm);
        transition: all var(--transition-base);
    }}
    
    .stMetric:hover {{
        transform: translateY(-2px);
        box-shadow: var(--shadow-md);
    }}
    
    /* ⚠️ ALERT BOXES */
    .success-box {{
        background: rgba(16, 185, 129, 0.1);
        border-left: 4px solid var(--success-color);
        padding: var(--spacing-lg);
        border-radius: var(--radius-md);
        margin: var(--spacing-md) 0;
        {"animation: slideIn var(--transition-base) ease-out;" if enable_animations else ""}
    }}
    
    .warning-box {{
        background: rgba(245, 158, 11, 0.1);
        border-left: 4px solid var(--warning-color);
        padding: var(--spacing-lg);
        border-radius: var(--radius-md);
        margin: var(--spacing-md) 0;
        {"animation: slideIn var(--transition-base) ease-out;" if enable_animations else ""}
    }}
    
    .error-box {{
        background: rgba(239, 68, 68, 0.1);
        border-left: 4px solid var(--danger-color);
        padding: var(--spacing-lg);
        border-radius: var(--radius-md);
        margin: var(--spacing-md) 0;
        {"animation: slideIn var(--transition-base) ease-out;" if enable_animations else ""}
    }}
    
    .info-box {{
        background: rgba({int(colors['primary'][1:3], 16)}, {int(colors['primary'][3:5], 16)}, {int(colors['primary'][5:7], 16)}, 0.1);
        border-left: 4px solid var(--info-color);
        padding: var(--spacing-lg);
        border-radius: var(--radius-md);
        margin: var(--spacing-md) 0;
        {"animation: slideIn var(--transition-base) ease-out;" if enable_animations else ""}
    }}
    
    /* 🎨 LOADING STATES */
    .loading-spinner {{
        width: 40px;
        height: 40px;
        border: 4px solid rgba({int(colors['primary'][1:3], 16)}, {int(colors['primary'][3:5], 16)}, {int(colors['primary'][5:7], 16)}, 0.2);
        border-top-color: var(--primary-color);
        border-radius: 50%;
        {"animation: rotate 1s linear infinite;" if enable_animations else ""}
        margin: 2rem auto;
    }}
    
    .skeleton {{
        background: linear-gradient(
            90deg,
            var(--background-secondary) 0%,
            var(--background-tertiary) 50%,
            var(--background-secondary) 100%
        );
        background-size: 200% 100%;
        {"animation: shimmer 1.5s infinite;" if enable_animations else ""}
        border-radius: var(--radius-md);
    }}
    
    /* 📜 SCROLLBAR */
    ::-webkit-scrollbar {{
        width: 10px;
        height: 10px;
    }}
    
    ::-webkit-scrollbar-track {{
        background: var(--background-primary);
        border-radius: var(--radius-sm);
    }}
    
    ::-webkit-scrollbar-thumb {{
        background: var(--primary-color);
        border-radius: var(--radius-sm);
        transition: background var(--transition-base);
    }}
    
    ::-webkit-scrollbar-thumb:hover {{
        background: var(--accent-color);
    }}
    
    /* 🎭 ACCESSIBILITY */
    .sr-only {{
        position: absolute;
        width: 1px;
        height: 1px;
        padding: 0;
        margin: -1px;
        overflow: hidden;
        clip: rect(0, 0, 0, 0);
        white-space: nowrap;
        border-width: 0;
    }}
    
    :focus-visible {{
        outline: 2px solid var(--primary-color);
        outline-offset: 2px;
    }}
    
    /* 📱 RESPONSIVE */
    @media (max-width: 768px) {{
        .main-header {{
            font-size: 2rem;
        }}
        
        .sub-header {{
            font-size: 1rem;
        }}
        
        .memory-card,
        .user-message,
        .assistant-message {{
            max-width: 95%;
        }}
        
        .stat-card {{
            padding: var(--spacing-md);
        }}
        
        .timeline-container {{
            padding-left: 25px;
        }}
    }}
    

    /* 🚫 HIDE STREAMLIT BRANDING (but keep sidebar toggle visible) */
    #MainMenu {{visibility: hidden;}}
    footer {{visibility: hidden;}}
    .stDeployButton {{display: none;}}

    /* keep header visible so sidebar toggle works */
    header {{visibility: visible !important;}}
        
    /* ✨ UTILITY CLASSES */
    .text-gradient {{
        background: linear-gradient(135deg, var(--gradient-start) 0%, var(--gradient-end) 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        background-clip: text;
    }}
    
    .glass {{
        {glass_effect}
    }}
    
    .fade-in {{
        {"animation: fadeIn var(--transition-base) ease-out;" if enable_animations else ""}
    }}
    
    .slide-in {{
        {"animation: slideIn var(--transition-base) ease-out;" if enable_animations else ""}
    }}
    
    </style>
    """

def get_dark_mode_toggle_script() -> str:
    """Get JavaScript for dark/light mode toggle"""
    return """
    <script>
    function toggleDarkMode() {
        document.body.classList.toggle('light-mode');
        localStorage.setItem('theme', 
            document.body.classList.contains('light-mode') ? 'light' : 'dark'
        );
    }
    
    // Load saved theme
    const savedTheme = localStorage.getItem('theme');
    if (savedTheme === 'light') {
        document.body.classList.add('light-mode');
    }
    </script>
    """

def get_loading_animation() -> str:
    """Get loading animation HTML"""
    return """
    <div class="loading-spinner"></div>
    """

def get_skeleton_loader(width: str = "100%", height: str = "20px") -> str:
    """Get skeleton loader HTML"""
    return f"""
    <div class="skeleton" style="width: {width}; height: {height};"></div>
    """