# =============================================================================
# utils/__init__.py
# =============================================================================
"""
Utility functions: helpers, validators, formatters.
"""

from utils.helpers import (
    format_memory_for_display,
    format_relevance_score,
    smart_truncate,
    highlight_text,
    format_file_size,
    format_duration,
    format_number,
    sanitize_text,
    sanitize_filename,
    escape_html,
    unescape_html,
    safe_json_loads,
    safe_json_dumps,
    create_memory_export,
    compute_hash,
    generate_id,
    get_memory_type_emoji,
    get_status_emoji,
    timing_decorator,
    batch_process,
    validate_email,
    validate_url,
    validate_date,
    interpolate_color
)
from utils.validators import (
    InputValidator,
    get_validator,
    ValidationResult,
    ValidationSeverity,
    RateLimiter,
    validate_email as validate_email_strict,
    validate_url as validate_url_strict,
    validate_username
)

__all__ = [
    # Helpers - Formatting
    'format_memory_for_display',
    'format_relevance_score',
    'smart_truncate',
    'highlight_text',
    'format_file_size',
    'format_duration',
    'format_number',
    
    # Helpers - Sanitization
    'sanitize_text',
    'sanitize_filename',
    'escape_html',
    'unescape_html',
    
    # Helpers - JSON
    'safe_json_loads',
    'safe_json_dumps',
    
    # Helpers - Export
    'create_memory_export',
    
    # Helpers - Hashing
    'compute_hash',
    'generate_id',
    
    # Helpers - Display
    'get_memory_type_emoji',
    'get_status_emoji',
    
    # Helpers - Performance
    'timing_decorator',
    'batch_process',
    
    # Helpers - Simple Validation
    'validate_email',
    'validate_url',
    'validate_date',
    
    # Helpers - Color
    'interpolate_color',
    
    # Validators
    'InputValidator',
    'get_validator',
    'ValidationResult',
    'ValidationSeverity',
    'RateLimiter',
    'validate_email_strict',
    'validate_url_strict',
    'validate_username',
]

