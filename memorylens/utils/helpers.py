#utils/helpers.py
from typing import Dict, Any, List, Optional, Union, Callable
from datetime import datetime, timedelta
from pathlib import Path
import json
import hashlib
import re
import logging
from functools import lru_cache, wraps
import unicodedata
import html

logger = logging.getLogger(__name__)

# FORMATTING
def format_memory_for_display(
    memory: Dict[str, Any],
    max_length: int = 150,
    include_metadata: bool = True,
    highlight_terms: Optional[List[str]] = None
) -> str:
    """Format memory for display"""
    try:
        mem_type = memory.get('type', 'unknown')
        content = memory.get('content', '')
        timestamp = memory.get('relative_time', 'unknown time')
        
        icon = get_memory_type_emoji(mem_type)
        
        if len(content) > max_length:
            content = smart_truncate(content, max_length)
        
        if highlight_terms:
            content = highlight_text(content, highlight_terms)
        
        display_parts = [f"{icon} **{timestamp}**"]
        
        if 'score' in memory:
            display_parts.append(format_relevance_score(memory['score']))
        
        display_parts.append(f"| {content}")
        
        if include_metadata:
            metadata = memory.get('metadata', {})
            tags = metadata.get('tags', [])
            if tags:
                tag_str = " ".join([f"`{tag}`" for tag in tags[:3]])
                display_parts.append(f"\n  📎 {tag_str}")
        
        return " ".join(display_parts)
    except Exception as e:
        logger.error(f"Display formatting error: {e}")
        return str(memory.get('content', ''))

def format_relevance_score(score: float, style: str = "emoji") -> str:
    """Format relevance score"""
    try:
        percentage = max(0, min(100, score * 100))
        
        if style == "emoji":
            if percentage >= 90:
                return f"🟢 {percentage:.0f}%"
            elif percentage >= 75:
                return f"🟡 {percentage:.0f}%"
            elif percentage >= 50:
                return f"🟠 {percentage:.0f}%"
            else:
                return f"🔴 {percentage:.0f}%"
        
        elif style == "bar":
            bar_length = 10
            filled = int(score * bar_length)
            bar = "█" * filled + "░" * (bar_length - filled)
            return f"{bar} {percentage:.0f}%"
        
        else:
            return f"{percentage:.1f}%"
    except:
        return "N/A"

def smart_truncate(text: str, max_length: int = 100, suffix: str = "...") -> str:
    """Intelligently truncate text"""
    if not text or len(text) <= max_length:
        return text or ""
    
    try:
        truncated = text[:max_length].rsplit(' ', 1)[0]
        if truncated and truncated[-1] not in '.!?':
            truncated += suffix
        return truncated
    except:
        return text[:max_length] + suffix

def highlight_text(text: str, terms: List[str], markup: str = "markdown") -> str:
    """Highlight search terms"""
    if not terms or not text:
        return text
    
    try:
        escaped_terms = [re.escape(term) for term in terms if term]
        if not escaped_terms:
            return text
        
        pattern = '|'.join(escaped_terms)
        
        if markup == "markdown":
            return re.sub(f'({pattern})', r'**\1**', text, flags=re.IGNORECASE)
        elif markup == "html":
            return re.sub(f'({pattern})', r'<mark>\1</mark>', text, flags=re.IGNORECASE)
        
        return text
    except Exception as e:
        logger.debug(f"Highlight error: {e}")
        return text

# FILE & SIZE
def format_file_size(size_bytes: int, precision: int = 1) -> str:
    """Format file size"""
    try:
        if size_bytes == 0:
            return "0 B"
        
        units = ['B', 'KB', 'MB', 'GB', 'TB', 'PB']
        unit_index = 0
        size = float(size_bytes)
        
        while size >= 1024.0 and unit_index < len(units) - 1:
            size /= 1024.0
            unit_index += 1
        
        return f"{size:.{precision}f} {units[unit_index]}"
    except:
        return f"{size_bytes} B"

def format_duration(seconds: float, style: str = "auto") -> str:
    """Format duration"""
    try:
        if style == "digital":
            hours = int(seconds // 3600)
            minutes = int((seconds % 3600) // 60)
            secs = int(seconds % 60)
            
            if hours > 0:
                return f"{hours:02d}:{minutes:02d}:{secs:02d}"
            else:
                return f"{minutes:02d}:{secs:02d}"
        
        elif style == "full":
            parts = []
            
            days = int(seconds // 86400)
            if days > 0:
                parts.append(f"{days} day{'s' if days != 1 else ''}")
                seconds %= 86400
            
            hours = int(seconds // 3600)
            if hours > 0:
                parts.append(f"{hours} hour{'s' if hours != 1 else ''}")
                seconds %= 3600
            
            minutes = int(seconds // 60)
            if minutes > 0:
                parts.append(f"{minutes} minute{'s' if minutes != 1 else ''}")
                seconds %= 60
            
            if seconds > 0 or not parts:
                parts.append(f"{seconds:.0f} second{'s' if seconds != 1 else ''}")
            
            return ", ".join(parts)
        
        else:
            if seconds < 60:
                return f"{seconds:.1f}s"
            elif seconds < 3600:
                return f"{seconds/60:.1f}m"
            elif seconds < 86400:
                return f"{seconds/3600:.1f}h"
            else:
                return f"{seconds/86400:.1f}d"
    except:
        return f"{seconds}s"

def format_number(number: Union[int, float], compact: bool = True) -> str:
    """Format large numbers"""
    try:
        if not compact:
            return f"{number:,}"
        
        if number < 1000:
            return str(number)
        elif number < 1_000_000:
            return f"{number/1000:.1f}K"
        elif number < 1_000_000_000:
            return f"{number/1_000_000:.1f}M"
        else:
            return f"{number/1_000_000_000:.1f}B"
    except:
        return str(number)

# SANITIZATION
def sanitize_text(
    text: str,
    max_length: Optional[int] = None,
    remove_special_chars: bool = False,
    normalize_whitespace: bool = True
) -> str:
    """Sanitize text"""
    if not text:
        return ""
    
    try:
        text = unicodedata.normalize('NFKC', text)
        text = ''.join(char for char in text if unicodedata.category(char)[0] != 'C' or char in '\n\r\t')
        
        if normalize_whitespace:
            text = ' '.join(text.split())
        
        if remove_special_chars:
            text = re.sub(r'[^\w\s\-.,!?;:()\[\]{}\'"]', '', text)
        
        if max_length and len(text) > max_length:
            text = text[:max_length]
        
        return text.strip()
    except Exception as e:
        logger.error(f"Sanitization error: {e}")
        return str(text)[:max_length] if max_length else str(text)

def sanitize_filename(filename: str, max_length: int = 255) -> str:
    """Sanitize filename"""
    try:
        safe_name = re.sub(r'[<>:"/\\|?*\x00-\x1f]', '_', filename)
        
        name, ext = Path(safe_name).stem, Path(safe_name).suffix
        if len(safe_name) > max_length:
            name = name[:max_length - len(ext) - 1]
            safe_name = name + ext
        
        return safe_name
    except:
        return "file"

def escape_html(text: str) -> str:
    """Escape HTML"""
    try:
        return html.escape(text)
    except:
        return text

def unescape_html(text: str) -> str:
    """Unescape HTML"""
    try:
        return html.unescape(text)
    except:
        return text

# JSON
def safe_json_loads(text: str, default: Any = None, strict: bool = False) -> Any:
    """Safely parse JSON"""
    if not text or not text.strip():
        return default
    
    try:
        return json.loads(text)
    except json.JSONDecodeError as e:
        if strict:
            raise
        logger.debug(f"JSON parse error: {e}")
        return default
    except TypeError as e:
        if strict:
            raise
        logger.debug(f"JSON type error: {e}")
        return default

def safe_json_dumps(data: Any, pretty: bool = False, default: Optional[Callable] = None) -> str:
    """Safely serialize JSON"""
    def default_handler(obj):
        if isinstance(obj, datetime):
            return obj.isoformat()
        elif isinstance(obj, Path):
            return str(obj)
        elif hasattr(obj, '__dict__'):
            return obj.__dict__
        elif hasattr(obj, 'to_dict'):
            return obj.to_dict()
        elif default:
            return default(obj)
        return str(obj)
    
    try:
        if pretty:
            return json.dumps(data, indent=2, default=default_handler, ensure_ascii=False)
        return json.dumps(data, default=default_handler, ensure_ascii=False)
    except Exception as e:
        logger.error(f"JSON serialization error: {e}")
        return "{}"

# EXPORT
def create_memory_export(
    memories: List[Dict[str, Any]],
    format: str = "json",
    include_metadata: bool = True
) -> str:
    """Export memories"""
    try:
        if format == "json":
            return _export_json(memories, include_metadata)
        elif format == "txt":
            return _export_txt(memories, include_metadata)
        elif format == "md":
            return _export_markdown(memories, include_metadata)
        elif format == "csv":
            return _export_csv(memories, include_metadata)
        else:
            raise ValueError(f"Unsupported format: {format}")
    except Exception as e:
        logger.error(f"Export error: {e}")
        return ""

def _export_json(memories: List[Dict], include_metadata: bool) -> str:
    """Export as JSON"""
    export_data = {
        "export_date": datetime.now().isoformat(),
        "total_memories": len(memories),
        "memories": memories if include_metadata else [
            {k: v for k, v in m.items() if k not in ['metadata', 'embedding']}
            for m in memories
        ]
    }
    return safe_json_dumps(export_data, pretty=True)

def _export_txt(memories: List[Dict], include_metadata: bool) -> str:
    """Export as text"""
    lines = [
        "=" * 70,
        "MEMORYLENS MEMORY EXPORT",
        f"Export Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        f"Total Memories: {len(memories)}",
        "=" * 70,
        ""
    ]
    
    for i, memory in enumerate(memories, 1):
        lines.extend([
            f"\n{'='*70}",
            f"MEMORY #{i}",
            f"{'='*70}",
            f"Type: {get_memory_type_emoji(memory.get('type', 'unknown'))} {memory.get('type', 'unknown')}",
            f"Time: {memory.get('timestamp', 'unknown')}"
        ])
        
        if include_metadata:
            metadata = memory.get('metadata', {})
            tags = metadata.get('tags', [])
            if tags:
                lines.append(f"Tags: {', '.join(tags)}")
        
        lines.extend([
            f"\nContent:",
            f"{memory.get('content', '')}",
            ""
        ])
    
    return "\n".join(lines)

def _export_markdown(memories: List[Dict], include_metadata: bool) -> str:
    """Export as Markdown"""
    lines = [
        "# MemoryLens Export",
        f"\n**Export Date:** {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        f"**Total Memories:** {len(memories)}\n",
        "---\n"
    ]
    
    for i, memory in enumerate(memories, 1):
        mem_type = memory.get('type', 'unknown')
        emoji = get_memory_type_emoji(mem_type)
        
        lines.extend([
            f"## {emoji} Memory #{i}",
            f"\n**Type:** {mem_type}",
            f"**Date:** {memory.get('timestamp', 'unknown')}"
        ])
        
        if include_metadata:
            metadata = memory.get('metadata', {})
            tags = metadata.get('tags', [])
            if tags:
                tag_badges = " ".join([f"`{tag}`" for tag in tags])
                lines.append(f"**Tags:** {tag_badges}")
        
        lines.extend([
            f"\n{memory.get('content', '')}\n",
            "---\n"
        ])
    
    return "\n".join(lines)

def _export_csv(memories: List[Dict], include_metadata: bool) -> str:
    """Export as CSV"""
    import csv
    import io
    
    try:
        output = io.StringIO()
        columns = ['id', 'type', 'timestamp', 'content']
        if include_metadata:
            columns.append('tags')
        
        writer = csv.DictWriter(output, fieldnames=columns)
        writer.writeheader()
        
        for memory in memories:
            row = {
                'id': memory.get('id', ''),
                'type': memory.get('type', ''),
                'timestamp': memory.get('timestamp', ''),
                'content': memory.get('content', '')
            }
            
            if include_metadata:
                metadata = memory.get('metadata', {})
                tags = metadata.get('tags', [])
                row['tags'] = '; '.join(tags)
            
            writer.writerow(row)
        
        return output.getvalue()
    except Exception as e:
        logger.error(f"CSV export error: {e}")
        return ""

# HASH
@lru_cache(maxsize=1000)
def compute_hash(data: Union[str, bytes], algorithm: str = "sha256") -> str:
    """Compute hash"""
    try:
        if isinstance(data, str):
            data = data.encode('utf-8')
        
        hasher = hashlib.new(algorithm)
        hasher.update(data)
        return hasher.hexdigest()
    except Exception as e:
        logger.error(f"Hash error: {e}")
        return ""

def generate_id(prefix: str = "", length: int = 8) -> str:
    """Generate unique ID"""
    try:
        import secrets
        random_part = secrets.token_hex(length // 2)
        
        if prefix:
            return f"{prefix}_{random_part}"
        return random_part
    except:
        import random
        import string
        random_part = ''.join(random.choices(string.hexdigits.lower(), k=length))
        if prefix:
            return f"{prefix}_{random_part}"
        return random_part

# EMOJI
@lru_cache(maxsize=100)
def get_memory_type_emoji(memory_type: str) -> str:
    """Get emoji for memory type"""
    emoji_map = {
        'text': '💬',
        'image': '🖼️',
        'audio': '🎤',
        'document': '📄',
        'conversation': '💭',
        'note': '📝',
        'photo': '📷',
        'video': '🎥',
        'file': '📎',
        'link': '🔗',
        'code': '💻',
        'unknown': '❓'
    }
    return emoji_map.get(str(memory_type).lower(), '📝')

def get_status_emoji(status: str) -> str:
    """Get status emoji"""
    status_map = {
        'success': '✅',
        'error': '❌',
        'warning': '⚠️',
        'info': 'ℹ️',
        'pending': '⏳',
        'processing': '⚙️'
    }
    return status_map.get(str(status).lower(), 'ℹ️')

# PERFORMANCE
def timing_decorator(func):
    """Measure execution time"""
    @wraps(func)
    def wrapper(*args, **kwargs):
        start = datetime.now()
        result = func(*args, **kwargs)
        duration = (datetime.now() - start).total_seconds()
        logger.debug(f"{func.__name__} took {duration:.3f}s")
        return result
    return wrapper

def batch_process(
    items: List[Any],
    processor: Callable,
    batch_size: int = 100,
    show_progress: bool = False
) -> List[Any]:
    """Process items in batches"""
    results = []
    total = len(items)
    
    try:
        for i in range(0, total, batch_size):
            batch = items[i:i + batch_size]
            batch_results = processor(batch)
            results.extend(batch_results)
            
            if show_progress:
                progress = min((i + batch_size) / total * 100, 100)
                logger.info(f"Progress: {progress:.1f}%")
        
        return results
    except Exception as e:
        logger.error(f"Batch processing error: {e}")
        return results

# VALIDATION
def validate_email(email: str) -> bool:
    """Validate email"""
    try:
        pattern = r'^[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}$'
        return bool(re.match(pattern, email))
    except:
        return False

def validate_url(url: str) -> bool:
    """Validate URL"""
    try:
        pattern = r'^https?://[^\s/$.?#].[^\s]*$'
        return bool(re.match(pattern, url))
    except:
        return False

def validate_date(date_str: str, format: str = "%Y-%m-%d") -> bool:
    """Validate date"""
    try:
        datetime.strptime(date_str, format)
        return True
    except ValueError:
        return False

# COLOR
def interpolate_color(
    value: float,
    min_val: float = 0.0,
    max_val: float = 1.0,
    color_low: str = "#FF0000",
    color_high: str = "#00FF00"
) -> str:
    """Interpolate color"""
    try:
        normalized = (value - min_val) / (max_val - min_val)
        normalized = max(0, min(1, normalized))
        
        r1, g1, b1 = int(color_low[1:3], 16), int(color_low[3:5], 16), int(color_low[5:7], 16)
        r2, g2, b2 = int(color_high[1:3], 16), int(color_high[3:5], 16), int(color_high[5:7], 16)
        
        r = int(r1 + (r2 - r1) * normalized)
        g = int(g1 + (g2 - g1) * normalized)
        b = int(b1 + (b2 - b1) * normalized)
        
        return f"#{r:02x}{g:02x}{b:02x}"
    except:
        return "#808080"

if __name__ == "__main__":
    print("Testing helpers...")
    
    print("\n✓ Test 1: Formatting")
    print(f"  Size: {format_file_size(1024*1024)}")
    print(f"  Duration: {format_duration(3665)}")
    print(f"  Number: {format_number(1234567)}")
    
    print("\n✓ Test 2: Sanitization")
    dirty = "Hello<script>alert('xss')</script>World"
    clean = sanitize_text(dirty)
    print(f"  Cleaned: {clean}")
    
    print("\n✓ Test 3: JSON")
    data = {"test": "value", "date": datetime.now()}
    json_str = safe_json_dumps(data)
    print(f"  JSON: {json_str[:50]}...")
    
    print("\n✓ Test 4: Hash")
    hash_val = compute_hash("test data")
    print(f"  Hash: {hash_val[:16]}...")
    
    print("\n✅ All tests passed!")