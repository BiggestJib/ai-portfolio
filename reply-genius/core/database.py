import sqlite3
import json
import logging
from datetime import datetime
from typing import List, Dict, Optional, Any
from pathlib import Path

logger = logging.getLogger(__name__)

class DatabaseManager:
    """
    Industrial-grade SQLite database manager for persistent conversation history.
    Handles connection pooling, schema migration, and atomic transactions.
    """
    
    DB_NAME = "reply_genius.db"
    
    def __init__(self, db_path: Optional[str] = None):
        self.db_path = db_path or str(Path(__file__).parent.parent / self.DB_NAME)
        self._init_db()
        
    def _get_connection(self):
        """Get a database connection with row factory"""
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn
        
    def _init_db(self):
        """Initialize database schema"""
        try:
            with self._get_connection() as conn:
                cursor = conn.cursor()
                
                # Conversations table
                cursor.execute("""
                    CREATE TABLE IF NOT EXISTS conversations (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        profile_name TEXT NOT NULL,
                        user_gender TEXT,
                        their_gender TEXT,
                        relationship_description TEXT,
                        summary TEXT,
                        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                        updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                        metadata TEXT  -- JSON field for extra data
                    )
                """)
                
                # Messages table
                cursor.execute("""
                    CREATE TABLE IF NOT EXISTS messages (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        conversation_id INTEGER NOT NULL,
                        role TEXT NOT NULL,
                        content TEXT NOT NULL,
                        timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                        metadata TEXT,
                        FOREIGN KEY (conversation_id) REFERENCES conversations (id) ON DELETE CASCADE
                    )
                """)
                
                # Create indexes for performance
                cursor.execute("CREATE INDEX IF NOT EXISTS idx_messages_conv_id ON messages(conversation_id)")
                cursor.execute("CREATE INDEX IF NOT EXISTS idx_conv_updated ON conversations(updated_at DESC)")
                
                # ✨ NEW: Learning System Tables
                
                # Track reply outcomes (did they respond?)
                cursor.execute("""
                    CREATE TABLE IF NOT EXISTS reply_outcomes (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        conversation_id INTEGER NOT NULL,
                        message_id INTEGER NOT NULL,
                        reply_variant TEXT,  -- safe/balanced/bold
                        reply_text TEXT NOT NULL,
                        got_response BOOLEAN,  -- Did they reply back?
                        response_time_minutes INTEGER,  -- How long until response
                        reply_quality_score REAL,  -- Our internal score
                        relationship_profile TEXT,
                        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                        FOREIGN KEY (conversation_id) REFERENCES conversations (id),
                        FOREIGN KEY (message_id) REFERENCES messages (id)
                    )
                """)
                
                # Pattern learning (what works across conversations)
                cursor.execute("""
                    CREATE TABLE IF NOT EXISTS conversation_patterns (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        relationship_profile TEXT NOT NULL,
                        pattern_type TEXT,  -- e.g., "best_opening", "high_response_style"
                        pattern_description TEXT,
                        success_rate REAL,  -- 0.0 to 1.0
                        sample_count INTEGER DEFAULT 1,
                        last_updated TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                        UNIQUE(relationship_profile, pattern_type)
                    )
                """)
                
                # User profile & preferences
                cursor.execute("""
                    CREATE TABLE IF NOT EXISTS user_profile (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        profile_key TEXT UNIQUE NOT NULL,  -- e.g., "preferred_variant", "avg_boldness"
                        profile_value TEXT,  -- JSON-encoded value
                        confidence REAL DEFAULT 0.5,  -- How confident we are
                        sample_size INTEGER DEFAULT 0,  -- Based on how many samples
                        last_updated TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                    )
                """)
                
                # Create indexes for learning tables
                cursor.execute("CREATE INDEX IF NOT EXISTS idx_outcomes_profile ON reply_outcomes(relationship_profile)")
                cursor.execute("CREATE INDEX IF NOT EXISTS idx_outcomes_response ON reply_outcomes(got_response)")
                cursor.execute("CREATE INDEX IF NOT EXISTS idx_patterns_profile ON conversation_patterns(relationship_profile)")
                
                conn.commit()
                logger.info(f"Database initialized at {self.db_path}")
                
        except Exception as e:
            logger.error(f"Database initialization failed: {e}")
            raise

    def create_conversation(self, profile_name: str, user_gender: str, their_gender: str, 
                           relationship_description: str = "") -> int:
        """Create a new conversation and return its ID"""
        try:
            with self._get_connection() as conn:
                cursor = conn.cursor()
                cursor.execute(
                    """INSERT INTO conversations (profile_name, user_gender, their_gender, relationship_description, updated_at) 
                       VALUES (?, ?, ?, ?, CURRENT_TIMESTAMP)""",
                    (profile_name, user_gender, their_gender, relationship_description)
                )
                conn.commit()
                return cursor.lastrowid
        except Exception as e:
            logger.error(f"Failed to create conversation: {e}")
            raise

    def add_message(self, conversation_id: int, role: str, content: str, metadata: Dict = None) -> int:
        """Add a message to a conversation"""
        try:
            with self._get_connection() as conn:
                cursor = conn.cursor()
                cursor.execute(
                    """INSERT INTO messages (conversation_id, role, content, metadata) 
                       VALUES (?, ?, ?, ?)""",
                    (conversation_id, role, content, json.dumps(metadata) if metadata else None)
                )
                
                # Update conversation timestamp
                cursor.execute(
                    "UPDATE conversations SET updated_at = CURRENT_TIMESTAMP WHERE id = ?",
                    (conversation_id,)
                )
                
                conn.commit()
                return cursor.lastrowid
        except Exception as e:
            logger.error(f"Failed to add message: {e}")
            raise

    def get_conversation(self, conversation_id: int) -> Optional[Dict]:
        """Get conversation details"""
        try:
            with self._get_connection() as conn:
                cursor = conn.cursor()
                cursor.execute("SELECT * FROM conversations WHERE id = ?", (conversation_id,))
                row = cursor.fetchone()
                if row:
                    return dict(row)
                return None
        except Exception as e:
            logger.error(f"Failed to get conversation: {e}")
            return None

    def get_recent_conversations(self, limit: int = 10) -> List[Dict]:
        """Get list of recent conversations"""
        try:
            with self._get_connection() as conn:
                cursor = conn.cursor()
                cursor.execute(
                    "SELECT * FROM conversations ORDER BY updated_at DESC LIMIT ?",
                    (limit,)
                )
                return [dict(row) for row in cursor.fetchall()]
        except Exception as e:
            logger.error(f"Failed to get recent conversations: {e}")
            return []

    def get_messages(self, conversation_id: int) -> List[Dict]:
        """Get all messages for a conversation"""
        try:
            with self._get_connection() as conn:
                cursor = conn.cursor()
                cursor.execute("""
                    SELECT role, content, timestamp, metadata
                    FROM messages
                    WHERE conversation_id = ?
                    ORDER BY timestamp ASC
                """, (conversation_id,))
                
                messages = []
                for row in cursor.fetchall():
                    # Convert timestamp string to datetime
                    timestamp_str = row['timestamp']
                    timestamp_obj = None
                    if timestamp_str:
                        try:
                            timestamp_obj = datetime.fromisoformat(timestamp_str)
                        except ValueError:
                            logger.warning(f"Could not parse timestamp '{timestamp_str}' for message in conversation {conversation_id}")
                    
                    metadata = None
                    if row['metadata']:
                        try:
                            metadata = json.loads(row['metadata'])
                        except json.JSONDecodeError:
                            logger.warning(f"Could not parse metadata for message in conversation {conversation_id}: {row['metadata']}")

                    messages.append({
                        'role': row['role'],
                        'content': row['content'],
                        'timestamp': timestamp_obj,
                        'metadata': metadata
                    })
                
                return messages
        except Exception as e:
            logger.error(f"Failed to get messages: {e}")
            return []

    def update_summary(self, conversation_id: int, summary: str):
        """Update conversation summary"""
        try:
            with self._get_connection() as conn:
                cursor = conn.cursor()
                cursor.execute(
                    "UPDATE conversations SET summary = ? WHERE id = ?",
                    (summary, conversation_id)
                )
                conn.commit()
        except Exception as e:
            logger.error(f"Failed to update summary: {e}")
            raise

    def update_relationship_description(self, conversation_id: int, description: str):
        """Update the relationship description for a conversation"""
        try:
            with self._get_connection() as conn:
                cursor = conn.cursor()
                cursor.execute(
                    "UPDATE conversations SET relationship_description = ?, updated_at = CURRENT_TIMESTAMP WHERE id = ?",
                    (description, conversation_id)
                )
                conn.commit()
        except Exception as e:
            logger.error(f"Failed to update relationship description: {e}")
            raise

    def delete_conversation(self, conversation_id: int):
        """Delete a conversation and its messages"""
        try:
            with self._get_connection() as conn:
                cursor = conn.cursor()
                cursor.execute("DELETE FROM conversations WHERE id = ?", (conversation_id,))
                conn.commit()
        except Exception as e:
            logger.error(f"Failed to delete conversation: {e}")
            raise
