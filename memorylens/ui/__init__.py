# =============================================================================
# ui/__init__.py - MINIMAL SAFE VERSION
# =============================================================================
"""
UI Package for MemoryLens.

This version imports only what actually exists in the submodules.
No assumptions about ui/styles.py contents.
"""

__version__ = "1.0.0"
__author__ = "MemoryLens Development Team"

# =============================================================================
# CORE IMPORTS - Graph and Timeline (these definitely exist)
# =============================================================================

from ui.graph_visualizer import (
    GraphVisualizer,
    GraphLayout,
    GraphTheme,
    create_sample_graph,
)

from ui.memory_timeline import (
    MemoryTimelineVisualizer,
    TimelineType,
)

# =============================================================================
# OPTIONAL IMPORTS - Only import if they exist
# =============================================================================

# Try to import from styles.py - but don't assume anything exists
_styles_exports = []

try:
    from ui import styles
    # Check what's actually available in styles module
    _available = dir(styles)
    
    # Try each possible export
    if 'Theme' in _available:
        Theme = styles.Theme
        _styles_exports.append('Theme')
    else:
        Theme = None
    
    if 'ColorScheme' in _available:
        ColorScheme = styles.ColorScheme
        _styles_exports.append('ColorScheme')
    else:
        ColorScheme = None
    
    if 'get_custom_css' in _available:
        get_custom_css = styles.get_custom_css
        _styles_exports.append('get_custom_css')
    else:
        get_custom_css = None
    
    if 'get_loading_animation' in _available:
        get_loading_animation = styles.get_loading_animation
        _styles_exports.append('get_loading_animation')
    else:
        get_loading_animation = None
    
    if 'get_skeleton_loader' in _available:
        get_skeleton_loader = styles.get_skeleton_loader
        _styles_exports.append('get_skeleton_loader')
    else:
        get_skeleton_loader = None
    
    if 'COLOR_PALETTES' in _available:
        COLOR_PALETTES = styles.COLOR_PALETTES
        _styles_exports.append('COLOR_PALETTES')
    else:
        COLOR_PALETTES = None

except ImportError:
    # styles.py doesn't exist or is broken
    Theme = None
    ColorScheme = None
    get_custom_css = None
    get_loading_animation = None
    get_skeleton_loader = None
    COLOR_PALETTES = None

# Try to import components
try:
    from ui.components import (
        display_header,
        display_memory_card,
        display_memory_grid,
        display_comprehensive_stats,
        display_sidebar_config,
    )
    _HAS_COMPONENTS = True
except ImportError:
    display_header = None
    display_memory_card = None
    display_memory_grid = None
    display_comprehensive_stats = None
    display_sidebar_config = None
    _HAS_COMPONENTS = False

# =============================================================================
# PUBLIC API - Only export what exists
# =============================================================================

__all__ = [
    # Core (always available)
    "GraphVisualizer",
    "GraphLayout",
    "GraphTheme",
    "MemoryTimelineVisualizer",
    "TimelineType",
    "create_sample_graph",
]

# Add styles exports if available
__all__.extend(_styles_exports)

# Add components if available
if _HAS_COMPONENTS:
    __all__.extend([
        "display_header",
        "display_memory_card",
        "display_memory_grid",
        "display_comprehensive_stats",
        "display_sidebar_config",
    ])

# =============================================================================
# DIAGNOSTIC FUNCTION
# =============================================================================

def check_ui_imports():
    """
    Check what actually imported successfully.
    
    Usage:
        python -c "from ui import check_ui_imports; check_ui_imports()"
    """
    print("=" * 70)
    print("🔍 UI Module Import Diagnostics")
    print("=" * 70)
    
    print(f"\n✅ CORE (always available):")
    print(f"  • GraphVisualizer: ✓")
    print(f"  • MemoryTimelineVisualizer: ✓")
    print(f"  • GraphLayout, GraphTheme, TimelineType: ✓")
    
    print(f"\n📦 STYLES MODULE:")
    if _styles_exports:
        print(f"  Available: {', '.join(_styles_exports)}")
    else:
        print(f"  ⚠️  No exports from styles.py (module may be empty or broken)")
    
    print(f"\n🎨 COMPONENTS:")
    if _HAS_COMPONENTS:
        print(f"  ✓ Components available")
    else:
        print(f"  ⚠️  Components not available")
    
    print(f"\n📊 SUMMARY:")
    print(f"  Total exports: {len(__all__)}")
    print(f"  Version: {__version__}")
    
    print("=" * 70)
    
    return {
        'version': __version__,
        'total_exports': len(__all__),
        'styles_exports': _styles_exports,
        'has_components': _HAS_COMPONENTS,
        'all_exports': __all__
    }


def get_available_exports():
    """Get list of available exports."""
    return __all__.copy()


# =============================================================================
# AUTO-CHECK (only in debug mode)
# =============================================================================

import os
if os.getenv('DEBUG_UI'):
    print("\n[DEBUG MODE]")
    check_ui_imports()

# =============================================================================
# END
# =============================================================================