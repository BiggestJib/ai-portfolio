# tools/query_logger.py
"""
Production-grade query logging system with analytics and monitoring.
Tracks queries, performance, errors, and provides insights.
"""
import os
import csv
import json
import logging
from typing import List, Dict, Any, Optional
from dataclasses import dataclass, asdict
from datetime import datetime
from pathlib import Path
import threading
from collections import defaultdict

from langchain_core.documents import Document

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Constants
DEFAULT_LOG_DIR = "logs"
QUERY_LOG_FILE = "query_logs.csv"
ERROR_LOG_FILE = "error_logs.csv"
ANALYTICS_FILE = "analytics.json"
MAX_LOG_SIZE_MB = 50  # Rotate logs when they exceed this size


@dataclass
class QueryLogEntry:
    """Structured query log entry"""
    timestamp: str
    query: str
    answer: str
    num_sources: int
    sources: str
    processing_time: float
    user_id: Optional[str] = None
    session_id: Optional[str] = None
    query_type: str = "standard"
    success: bool = True
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return asdict(self)
    
    def to_csv_row(self) -> List[str]:
        """Convert to CSV row."""
        return [
            self.timestamp,
            self.query,
            self.answer[:500],  # Truncate long answers
            str(self.num_sources),
            self.sources,
            f"{self.processing_time:.3f}",
            self.user_id or "anonymous",
            self.session_id or "",
            self.query_type,
            str(self.success)
        ]


@dataclass
class ErrorLogEntry:
    """Structured error log entry"""
    timestamp: str
    query: str
    error_type: str
    error_message: str
    stack_trace: str
    user_id: Optional[str] = None
    
    def to_csv_row(self) -> List[str]:
        """Convert to CSV row."""
        return [
            self.timestamp,
            self.query,
            self.error_type,
            self.error_message[:500],
            self.stack_trace[:1000],
            self.user_id or "anonymous"
        ]


class QueryLogger:
    """
    Production-grade query logger with analytics.
    
    Features:
    - Thread-safe logging
    - Automatic log rotation
    - Analytics tracking
    - Error logging
    - Query performance monitoring
    - Privacy-aware (PII redaction)
    """
    
    def __init__(
        self,
        log_dir: str = DEFAULT_LOG_DIR,
        enable_analytics: bool = True,
        max_log_size_mb: int = MAX_LOG_SIZE_MB,
        redact_pii: bool = True
    ):
        """
        Initialize the query logger.
        
        Args:
            log_dir: Directory for log files
            enable_analytics: Whether to track analytics
            max_log_size_mb: Maximum log file size before rotation
            redact_pii: Whether to redact PII (emails, phone numbers)
        """
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        
        self.query_log_path = self.log_dir / QUERY_LOG_FILE
        self.error_log_path = self.log_dir / ERROR_LOG_FILE
        self.analytics_path = self.log_dir / ANALYTICS_FILE
        
        self.enable_analytics = enable_analytics
        self.max_log_size_bytes = max_log_size_mb * 1024 * 1024
        self.redact_pii = redact_pii
        
        # Thread lock for safe concurrent logging
        self._lock = threading.Lock()
        
        # Initialize log files
        self._initialize_logs()
        
        # Load or initialize analytics
        self.analytics = self._load_analytics() if enable_analytics else {}
        
        logger.info(f"QueryLogger initialized: {self.log_dir}")
    
    def _initialize_logs(self):
        """Initialize log files with headers if they don't exist."""
        # Query log
        if not self.query_log_path.exists():
            with open(self.query_log_path, 'w', newline='', encoding='utf-8') as f:
                writer = csv.writer(f)
                writer.writerow([
                    "timestamp", "query", "answer", "num_sources", "sources",
                    "processing_time", "user_id", "session_id", "query_type", "success"
                ])
            logger.info(f"Created query log: {self.query_log_path}")
        
        # Error log
        if not self.error_log_path.exists():
            with open(self.error_log_path, 'w', newline='', encoding='utf-8') as f:
                writer = csv.writer(f)
                writer.writerow([
                    "timestamp", "query", "error_type", "error_message",
                    "stack_trace", "user_id"
                ])
            logger.info(f"Created error log: {self.error_log_path}")
    
    def _check_log_rotation(self, log_path: Path):
        """Check if log needs rotation and rotate if necessary."""
        if not log_path.exists():
            return
        
        file_size = log_path.stat().st_size
        
        if file_size > self.max_log_size_bytes:
            # Rotate log
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            backup_path = log_path.parent / f"{log_path.stem}_{timestamp}{log_path.suffix}"
            
            try:
                log_path.rename(backup_path)
                self._initialize_logs()
                logger.info(f"Rotated log: {log_path} -> {backup_path}")
            except Exception as e:
                logger.error(f"Failed to rotate log: {e}")
    
    def _redact_sensitive_data(self, text: str) -> str:
        """
        Redact PII from text.
        
        Args:
            text: Input text
            
        Returns:
            Text with PII redacted
        """
        if not self.redact_pii:
            return text
        
        import re
        
        # Redact email addresses
        text = re.sub(
            r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b',
            '[EMAIL_REDACTED]',
            text
        )
        
        # Redact phone numbers (various formats)
        text = re.sub(
            r'\b\d{3}[-.]?\d{3}[-.]?\d{4}\b',
            '[PHONE_REDACTED]',
            text
        )
        
        # Redact credit card numbers
        text = re.sub(
            r'\b\d{4}[-\s]?\d{4}[-\s]?\d{4}[-\s]?\d{4}\b',
            '[CARD_REDACTED]',
            text
        )
        
        return text
    
    def _format_sources(self, sources: List[Document]) -> str:
        """
        Format document sources for logging.
        
        Args:
            sources: List of source documents
            
        Returns:
            Formatted sources string
        """
        if not sources:
            return "No sources"
        
        formatted = []
        for doc in sources:
            source_name = doc.metadata.get('source', 'unknown')
            page = doc.metadata.get('page', '?')
            formatted.append(f"{source_name} (p{page})")
        
        return "; ".join(formatted)
    
    def _load_analytics(self) -> Dict[str, Any]:
        """Load analytics from file."""
        if not self.analytics_path.exists():
            return {
                "total_queries": 0,
                "total_errors": 0,
                "avg_processing_time": 0.0,
                "query_types": defaultdict(int),
                "error_types": defaultdict(int),
                "queries_by_hour": defaultdict(int),
                "last_updated": datetime.now().isoformat()
            }
        
        try:
            with open(self.analytics_path, 'r') as f:
                data = json.load(f)
                # Convert defaultdicts
                data["query_types"] = defaultdict(int, data.get("query_types", {}))
                data["error_types"] = defaultdict(int, data.get("error_types", {}))
                data["queries_by_hour"] = defaultdict(int, data.get("queries_by_hour", {}))
                return data
        except Exception as e:
            logger.error(f"Failed to load analytics: {e}")
            return self._load_analytics()  # Return default
    
    def _save_analytics(self):
        """Save analytics to file."""
        if not self.enable_analytics:
            return
        
        try:
            # Convert defaultdicts to regular dicts for JSON serialization
            analytics_copy = {
                "total_queries": self.analytics["total_queries"],
                "total_errors": self.analytics["total_errors"],
                "avg_processing_time": self.analytics["avg_processing_time"],
                "query_types": dict(self.analytics["query_types"]),
                "error_types": dict(self.analytics["error_types"]),
                "queries_by_hour": dict(self.analytics["queries_by_hour"]),
                "last_updated": datetime.now().isoformat()
            }
            
            with open(self.analytics_path, 'w') as f:
                json.dump(analytics_copy, f, indent=2)
        except Exception as e:
            logger.error(f"Failed to save analytics: {e}")
    
    def log_query(
        self,
        query: str,
        answer: str,
        sources: List[Document],
        processing_time: float,
        user_id: Optional[str] = None,
        session_id: Optional[str] = None,
        query_type: str = "standard"
    ) -> bool:
        """
        Log a successful query.
        
        Args:
            query: User query
            answer: Generated answer
            sources: Source documents
            processing_time: Query processing time in seconds
            user_id: Optional user identifier
            session_id: Optional session identifier
            query_type: Type of query (e.g., "standard", "hybrid", "graph")
            
        Returns:
            True if logged successfully
        """
        with self._lock:
            try:
                # Redact sensitive data
                query_safe = self._redact_sensitive_data(query)
                answer_safe = self._redact_sensitive_data(answer)
                
                # Format sources
                sources_str = self._format_sources(sources)
                
                # Create log entry
                entry = QueryLogEntry(
                    timestamp=datetime.now().isoformat(),
                    query=query_safe,
                    answer=answer_safe,
                    num_sources=len(sources),
                    sources=sources_str,
                    processing_time=processing_time,
                    user_id=user_id,
                    session_id=session_id,
                    query_type=query_type,
                    success=True
                )
                
                # Check log rotation
                self._check_log_rotation(self.query_log_path)
                
                # Write to log
                with open(self.query_log_path, 'a', newline='', encoding='utf-8') as f:
                    writer = csv.writer(f)
                    writer.writerow(entry.to_csv_row())
                
                # Update analytics
                if self.enable_analytics:
                    self.analytics["total_queries"] += 1
                    self.analytics["query_types"][query_type] += 1
                    
                    # Update average processing time
                    total = self.analytics["total_queries"]
                    current_avg = self.analytics["avg_processing_time"]
                    new_avg = ((current_avg * (total - 1)) + processing_time) / total
                    self.analytics["avg_processing_time"] = new_avg
                    
                    # Track by hour
                    hour = datetime.now().hour
                    self.analytics["queries_by_hour"][str(hour)] += 1
                    
                    self._save_analytics()
                
                return True
                
            except Exception as e:
                logger.error(f"Failed to log query: {e}")
                return False
    
    def log_error(
        self,
        query: str,
        error: Exception,
        user_id: Optional[str] = None
    ) -> bool:
        """
        Log an error.
        
        Args:
            query: User query that caused error
            error: Exception object
            user_id: Optional user identifier
            
        Returns:
            True if logged successfully
        """
        with self._lock:
            try:
                import traceback
                
                # Redact sensitive data
                query_safe = self._redact_sensitive_data(query)
                
                # Create error entry
                entry = ErrorLogEntry(
                    timestamp=datetime.now().isoformat(),
                    query=query_safe,
                    error_type=type(error).__name__,
                    error_message=str(error),
                    stack_trace=traceback.format_exc(),
                    user_id=user_id
                )
                
                # Check log rotation
                self._check_log_rotation(self.error_log_path)
                
                # Write to log
                with open(self.error_log_path, 'a', newline='', encoding='utf-8') as f:
                    writer = csv.writer(f)
                    writer.writerow(entry.to_csv_row())
                
                # Update analytics
                if self.enable_analytics:
                    self.analytics["total_errors"] += 1
                    self.analytics["error_types"][entry.error_type] += 1
                    self._save_analytics()
                
                return True
                
            except Exception as e:
                logger.error(f"Failed to log error: {e}")
                return False
    
    def get_analytics(self) -> Dict[str, Any]:
        """
        Get current analytics.
        
        Returns:
            Dictionary with analytics data
        """
        if not self.enable_analytics:
            return {"message": "Analytics disabled"}
        
        return {
            "total_queries": self.analytics["total_queries"],
            "total_errors": self.analytics["total_errors"],
            "success_rate": (
                (self.analytics["total_queries"] - self.analytics["total_errors"]) /
                self.analytics["total_queries"]
                if self.analytics["total_queries"] > 0
                else 1.0
            ),
            "avg_processing_time": self.analytics["avg_processing_time"],
            "query_types": dict(self.analytics["query_types"]),
            "error_types": dict(self.analytics["error_types"]),
            "queries_by_hour": dict(self.analytics["queries_by_hour"]),
            "last_updated": self.analytics["last_updated"]
        }
    
    def get_recent_queries(self, n: int = 10) -> List[Dict[str, Any]]:
        """
        Get N most recent queries.
        
        Args:
            n: Number of queries to retrieve
            
        Returns:
            List of query dictionaries
        """
        if not self.query_log_path.exists():
            return []
        
        try:
            with open(self.query_log_path, 'r', encoding='utf-8') as f:
                reader = csv.DictReader(f)
                rows = list(reader)
                return rows[-n:]  # Last N rows
        except Exception as e:
            logger.error(f"Failed to read recent queries: {e}")
            return []


# Singleton instance
_logger_instance: Optional[QueryLogger] = None


def get_logger() -> QueryLogger:
    """Get or create singleton logger instance."""
    global _logger_instance
    if _logger_instance is None:
        _logger_instance = QueryLogger()
    return _logger_instance


# Convenience functions for backward compatibility
def init_logger():
    """Initialize the logger (backward compatible)."""
    get_logger()


def log_query(query: str, answer: str, num_sources: int, sources: List[Document]):
    """Log a query (backward compatible)."""
    logger_instance = get_logger()
    logger_instance.log_query(
        query=query,
        answer=answer,
        sources=sources,
        processing_time=0.0  # Unknown in old interface
    )


# Example usage
if __name__ == "__main__":
    # Initialize logger
    logger_instance = QueryLogger(enable_analytics=True, redact_pii=True)
    
    # Sample documents
    sample_docs = [
        Document(
            page_content="Sample content",
            metadata={"source": "doc1.pdf", "page": 1}
        )
    ]
    
    # Log a query
    logger_instance.log_query(
        query="What is machine learning?",
        answer="Machine learning is a subset of AI...",
        sources=sample_docs,
        processing_time=1.5,
        user_id="user123",
        query_type="standard"
    )
    
    # Log an error
    try:
        raise ValueError("Test error")
    except Exception as e:
        logger_instance.log_error(
            query="Problematic query",
            error=e,
            user_id="user123"
        )
    
    # Get analytics
    analytics = logger_instance.get_analytics()
    print("\n📊 Analytics:")
    print(json.dumps(analytics, indent=2))
    
    # Get recent queries
    recent = logger_instance.get_recent_queries(n=5)
    print(f"\n📝 Recent queries: {len(recent)}")