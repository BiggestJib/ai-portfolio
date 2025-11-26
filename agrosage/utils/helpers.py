# utils/helpers.py
"""
Helper Utilities for AgroSage Application.

Provides formatting, display, and data processing helpers
for the Streamlit frontend.
"""

import logging
import json
import re
from datetime import datetime
from typing import Dict, Any, Optional, List, Union
from pathlib import Path

# Setup logging
logger = logging.getLogger(__name__)


# ==================== DISPLAY FORMATTERS ====================

def format_confidence(confidence: float) -> str:
    """
    Format confidence score for user-friendly display.
    
    Args:
        confidence: Confidence value (0.0 to 1.0)
        
    Returns:
        Formatted string with emoji and description
        
    Example:
        >>> format_confidence(0.85)
        '🟢 85.0% (High Confidence)'
    """
    try:
        # Ensure confidence is in valid range
        confidence = max(0.0, min(1.0, confidence))
        
        percentage = confidence * 100
        
        if percentage >= 80:
            return f"🟢 {percentage:.1f}% (High Confidence)"
        elif percentage >= 60:
            return f"🟡 {percentage:.1f}% (Medium Confidence)"
        elif percentage >= 40:
            return f"🟠 {percentage:.1f}% (Low Confidence)"
        else:
            return f"🔴 {percentage:.1f}% (Very Low Confidence)"
    
    except (TypeError, ValueError) as e:
        logger.error(f"Error formatting confidence: {e}")
        return "⚪ Unknown Confidence"


def format_severity(severity: str) -> str:
    """
    Format severity level for display with appropriate urgency indicators.
    
    Args:
        severity: Severity level string
        
    Returns:
        Formatted severity with emoji
        
    Example:
        >>> format_severity("high")
        '🟠 High Severity'
    """
    if not severity:
        return "⚪ Unknown Severity"
    
    severity_map = {
        "low": "🟢 Low Severity",
        "medium": "🟡 Medium Severity",
        "high": "🟠 High Severity",
        "very_high": "🔴 Very High Severity",
        "critical": "🔴 Critical - Urgent Action Required",
        "critical_emergency": "🚨 EMERGENCY - Act Immediately",
        "emergency": "🚨 EMERGENCY - Act Immediately"
    }
    
    formatted = severity_map.get(severity.lower(), f"⚪ {severity.title()}")
    
    if severity.lower() not in severity_map:
        logger.warning(f"Unknown severity level: {severity}")
    
    return formatted


def format_urgency(urgency: str) -> str:
    """
    Format veterinary urgency level.
    
    Args:
        urgency: Urgency level string
        
    Returns:
        Formatted urgency with emoji
    """
    urgency_map = {
        "immediate": "🚨 IMMEDIATE - Call vet NOW",
        "within_6hrs": "🔴 Within 6 Hours",
        "within_24hrs": "🟠 Within 24 Hours",
        "within_week": "🟡 Within a Week",
        "not_urgent": "🟢 Not Urgent",
        "routine": "🟢 Routine Check-up"
    }
    
    return urgency_map.get(urgency.lower(), f"⚪ {urgency.replace('_', ' ').title()}")


def format_percentage(value: float, decimal_places: int = 1) -> str:
    """
    Format decimal value as percentage.
    
    Args:
        value: Decimal value (0.0 to 1.0)
        decimal_places: Number of decimal places
        
    Returns:
        Formatted percentage string
    """
    try:
        percentage = value * 100
        return f"{percentage:.{decimal_places}f}%"
    except (TypeError, ValueError):
        return "N/A"


def format_file_size(size_bytes: int) -> str:
    """
    Format byte size to human-readable format.
    
    Args:
        size_bytes: Size in bytes
        
    Returns:
        Human-readable size string
        
    Example:
        >>> format_file_size(1536)
        '1.5 KB'
    """
    try:
        for unit in ['B', 'KB', 'MB', 'GB']:
            if size_bytes < 1024.0:
                return f"{size_bytes:.1f} {unit}"
            size_bytes /= 1024.0
        return f"{size_bytes:.1f} TB"
    except (TypeError, ValueError):
        return "Unknown size"


def truncate_text(
    text: str,
    max_length: int = 100,
    suffix: str = "..."
) -> str:
    """
    Truncate text to maximum length with ellipsis.
    
    Args:
        text: Text to truncate
        max_length: Maximum length
        suffix: Suffix to add when truncated
        
    Returns:
        Truncated text
    """
    if not text:
        return ""
    
    if len(text) <= max_length:
        return text
    
    return text[:max_length - len(suffix)] + suffix


# ==================== JSON PARSING ====================

def safe_json_parse(text: str) -> Dict[str, Any]:
    """
    Robustly parse JSON from text, handling various formats.
    
    Handles:
    - Direct JSON
    - JSON in markdown code blocks
    - Malformed JSON with best-effort extraction
    
    Args:
        text: Text potentially containing JSON
        
    Returns:
        Parsed dictionary
        
    Raises:
        ValueError: If JSON cannot be parsed
    """
    if not text or not text.strip():
        raise ValueError("Empty text provided")
    
    # Try direct JSON parse
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    
    # Try extracting from markdown code blocks
    # Pattern: ```json\n{...}\n```
    json_match = re.search(
        r'```(?:json)?\s*(\{.*?\})\s*```',
        text,
        re.DOTALL | re.IGNORECASE
    )
    
    if json_match:
        try:
            return json.loads(json_match.group(1))
        except json.JSONDecodeError:
            pass
    
    # Try finding raw JSON object
    json_match = re.search(
        r'\{[^{}]*(?:\{[^{}]*\}[^{}]*)*\}',
        text,
        re.DOTALL
    )
    
    if json_match:
        try:
            return json.loads(json_match.group(0))
        except json.JSONDecodeError:
            pass
    
    # If all fails, raise error
    logger.error(f"Failed to parse JSON from text: {text[:100]}...")
    raise ValueError("Could not extract valid JSON from response")


# ==================== DATA FORMATTING ====================

def create_download_data(
    diagnosis_result: Dict[str, Any],
    category: str,
    additional_info: Optional[Dict[str, Any]] = None
) -> str:
    """
    Create formatted text report for download.
    
    Args:
        diagnosis_result: Diagnosis result dictionary
        category: 'crop' or 'animal'
        additional_info: Optional additional information
        
    Returns:
        Formatted text report
        
    Example:
        report = create_download_data(result, 'crop')
        st.download_button("Download", report, "report.txt")
    """
    try:
        # Header
        timestamp = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
        
        output = f"""{'='*70}
AGROSAGE DIAGNOSIS REPORT
{'='*70}
Category: {category.upper()}
Date: {timestamp}
Report Version: 1.0
{'='*70}

"""
        
        # Add additional info if provided
        if additional_info:
            if 'user_location' in additional_info:
                output += f"Location: {additional_info['user_location']}\n"
            if 'weather' in additional_info:
                output += f"Weather: {additional_info['weather']}\n"
            output += "\n"
        
        # Crop-specific formatting
        if category.lower() == "crop":
            output += _format_crop_diagnosis(diagnosis_result)
        
        # Animal-specific formatting
        elif category.lower() == "animal":
            output += _format_animal_diagnosis(diagnosis_result)
        
        else:
            logger.warning(f"Unknown category: {category}")
            output += f"DIAGNOSIS RESULT:\n{json.dumps(diagnosis_result, indent=2)}\n"
        
        # Footer
        output += f"""
{'='*70}
DISCLAIMER:
This report is generated by AgroSage AI and should be used as a guide.
For critical issues, always consult with certified agricultural
extension officers or licensed veterinarians.
{'='*70}
"""
        
        return output
    
    except Exception as e:
        logger.error(f"Error creating download data: {e}", exc_info=True)
        return f"Error generating report: {str(e)}"


def _format_crop_diagnosis(result: Dict[str, Any]) -> str:
    """Format crop diagnosis for text report"""
    output = ""
    
    # Assessment
    assessment = result.get('assessment', {})
    if assessment:
        output += "DISEASE ASSESSMENT:\n"
        output += f"- Disease: {assessment.get('disease_confirmed', 'Unknown')}\n"
        output += f"- Severity: {assessment.get('severity_level', 'Unknown')}\n"
        output += f"- Confidence: {assessment.get('confidence_explanation', 'N/A')}\n"
        output += f"- Plant Health: {'Healthy' if assessment.get('is_healthy', False) else 'Diseased'}\n\n"
    
    # Immediate Actions
    actions = result.get('immediate_actions', [])
    if actions:
        output += "IMMEDIATE ACTIONS:\n"
        if isinstance(actions, list):
            for i, action in enumerate(actions, 1):
                output += f"  {i}. {action}\n"
        else:
            output += f"  - {actions}\n"
        output += "\n"
    
    # Organic Treatment
    org_treatment = result.get('organic_treatment', {})
    if org_treatment:
        output += "ORGANIC TREATMENT OPTIONS:\n"
        
        methods = org_treatment.get('methods', [])
        if methods:
            output += "  Methods:\n"
            for method in methods:
                output += f"    • {method}\n"
        
        timing = org_treatment.get('application_timing', org_treatment.get('timing'))
        if timing:
            output += f"  Timing: {timing}\n"
        
        materials = org_treatment.get('materials_needed', [])
        if materials:
            output += "  Materials Needed:\n"
            for material in materials:
                output += f"    • {material}\n"
        
        output += "\n"
    
    # Chemical Treatment
    chem_treatment = result.get('chemical_treatment', {})
    if chem_treatment:
        output += "CHEMICAL TREATMENT OPTIONS:\n"
        
        products = chem_treatment.get('recommended_products', [])
        if products:
            output += "  Recommended Products:\n"
            for product in products:
                output += f"    • {product}\n"
        
        safety = chem_treatment.get('safety_precautions', [])
        if safety:
            output += "  Safety Precautions:\n"
            for precaution in safety:
                output += f"    • {precaution}\n"
        
        output += "\n"
    
    # Prevention
    prevention = result.get('prevention_strategies', result.get('prevention', {}).get('strategies', []))
    if prevention:
        output += "PREVENTION STRATEGIES:\n"
        if isinstance(prevention, list):
            for strategy in prevention:
                output += f"  • {strategy}\n"
        output += "\n"
    
    # Weather Advice
    weather_advice = result.get('weather_specific_advice', {})
    if weather_advice:
        output += "WEATHER-SPECIFIC ADVICE:\n"
        for key, value in weather_advice.items():
            if isinstance(value, list):
                for item in value:
                    output += f"  • {item}\n"
            else:
                output += f"  {key.replace('_', ' ').title()}: {value}\n"
        output += "\n"
    
    return output


def _format_animal_diagnosis(result: Dict[str, Any]) -> str:
    """Format animal diagnosis for text report"""
    output = ""
    
    # Assessment
    assessment = result.get('assessment', {})
    if assessment:
        output += "HEALTH ASSESSMENT:\n"
        output += f"- Severity: {assessment.get('severity', 'Unknown')}\n"
        output += f"- Confidence: {assessment.get('confidence', 'N/A')}\n\n"
        
        conditions = assessment.get('likely_conditions', [])
        if conditions:
            output += "LIKELY CONDITIONS:\n"
            for condition in conditions:
                if isinstance(condition, dict):
                    output += f"  • {condition.get('condition', 'Unknown')} "
                    output += f"({condition.get('probability', 'unknown')} probability)\n"
                    reasoning = condition.get('reasoning')
                    if reasoning:
                        output += f"    Reasoning: {reasoning}\n"
                else:
                    output += f"  • {condition}\n"
            output += "\n"
    
    # Immediate First Aid
    first_aid = result.get('immediate_first_aid', [])
    if first_aid:
        output += "IMMEDIATE FIRST AID:\n"
        if isinstance(first_aid, list):
            for i, action in enumerate(first_aid, 1):
                output += f"  {i}. {action}\n"
        output += "\n"
    
    # Veterinary Consultation
    vet_consult = result.get('veterinary_consultation', {})
    if vet_consult:
        output += "VETERINARY CONSULTATION:\n"
        urgency = vet_consult.get('urgency', 'unknown')
        output += f"  Urgency: {format_urgency(urgency)}\n"
        
        criteria = vet_consult.get('criteria', [])
        if criteria:
            output += "  Call Vet If:\n"
            for criterion in criteria:
                output += f"    • {criterion}\n"
        output += "\n"
    
    # Isolation & Biosecurity
    isolation = result.get('isolation_and_biosecurity', {})
    if isolation:
        output += "ISOLATION & BIOSECURITY:\n"
        if isolation.get('isolate_animal'):
            output += "  ⚠️ ISOLATE THIS ANIMAL IMMEDIATELY\n"
            instructions = isolation.get('isolation_instructions')
            if instructions:
                output += f"  Instructions: {instructions}\n"
        
        risk = isolation.get('contagion_risk')
        if risk:
            output += f"  Contagion Risk: {risk}\n"
        output += "\n"
    
    # Prognosis
    prognosis = result.get('prognosis', {})
    if prognosis:
        output += "PROGNOSIS:\n"
        for key, value in prognosis.items():
            output += f"  {key.replace('_', ' ').title()}: {value}\n"
        output += "\n"
    
    return output


def sanitize_filename(filename: str, max_length: int = 200) -> str:
    """
    Sanitize filename for safe file downloads.
    
    Args:
        filename: Original filename
        max_length: Maximum filename length
        
    Returns:
        Sanitized filename
    """
    # Remove unsafe characters
    filename = re.sub(r'[<>:"/\\|?*]', '_', filename)
    
    # Remove leading/trailing spaces and dots
    filename = filename.strip('. ')
    
    # Limit length
    if len(filename) > max_length:
        name, ext = Path(filename).stem, Path(filename).suffix
        filename = name[:max_length - len(ext)] + ext
    
    # Ensure filename is not empty
    if not filename:
        filename = "download.txt"
    
    return filename


def generate_report_filename(category: str, prefix: str = "agrosage") -> str:
    """
    Generate timestamped filename for reports.
    
    Args:
        category: Report category (crop/animal)
        prefix: Filename prefix
        
    Returns:
        Timestamped filename
        
    Example:
        >>> generate_report_filename("crop")
        'agrosage_crop_report_2025-01-15_143022.txt'
    """
    timestamp = datetime.now().strftime('%Y-%m-%d_%H%M%S')
    return f"{prefix}_{category}_report_{timestamp}.txt"


# ==================== VALIDATION HELPERS ====================

def is_valid_email(email: str) -> bool:
    """Validate email format"""
    pattern = r'^[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}$'
    return bool(re.match(pattern, email))


def is_valid_phone(phone: str) -> bool:
    """Validate phone number format (basic)"""
    # Remove common separators
    phone = re.sub(r'[\s\-\(\)]', '', phone)
    # Check if remaining is digits and reasonable length
    return phone.isdigit() and 7 <= len(phone) <= 15


# ==================== TESTING ====================

def test_helpers():
    """Test helper functions"""
    print("🧪 Testing Helper Functions...\n")
    
    # Test confidence formatting
    print("1. Testing confidence formatting...")
    for conf in [0.95, 0.75, 0.55, 0.35]:
        print(f"   {conf} → {format_confidence(conf)}")
    
    # Test severity formatting
    print("\n2. Testing severity formatting...")
    for sev in ["low", "medium", "high", "critical"]:
        print(f"   {sev} → {format_severity(sev)}")
    
    # Test file size formatting
    print("\n3. Testing file size formatting...")
    for size in [500, 1536, 1048576, 5242880]:
        print(f"   {size} bytes → {format_file_size(size)}")
    
    # Test filename generation
    print("\n4. Testing filename generation...")
    filename = generate_report_filename("crop")
    print(f"   Generated: {filename}")
    
    print("\n✅ All tests completed")


if __name__ == "__main__":
    test_helpers()
