"""
MCP Integration Layer
Connects the MCP conversation memory server with the generation pipeline
"""

import json
import subprocess
import asyncio
from typing import Dict, List, Optional, Any
import logging

logger = logging.getLogger(__name__)


class MCPConversationMemory:
    """
    Client for interacting with the MCP conversation memory server.
    Provides conversation context, successful patterns, and response tracking.
    """
    
    def __init__(self):
        self.server_process = None
        self.enabled = False
        
    async def start_server(self):
        """Start the MCP server process"""
        try:
            # For now, we'll use direct database access instead of subprocess
            # This is simpler and more reliable for integration
            self.enabled = True
            logger.info("✅ MCP Conversation Memory enabled (direct mode)")
        except Exception as e:
            logger.warning(f"Failed to start MCP server: {e}")
            self.enabled = False
    
    async def get_conversation_context(self, conversation_id: str) -> Dict[str, Any]:
        """
        Get stored context for a conversation.
        
        Returns:
            Dict with their_name, relationship_type, relationship_description, recent_topics, etc.
        """
        if not self.enabled:
            return {}
        
        try:
            # Import here to avoid circular dependencies
            import sqlite3
            from pathlib import Path
            
            db_path = Path(__file__).parent.parent.parent / "reply_genius_memory.db"
            conn = sqlite3.connect(str(db_path))
            conn.row_factory = sqlite3.Row
            cursor = conn.cursor()
            
            row = cursor.execute(
                "SELECT * FROM conversation_memory WHERE conversation_id = ?",
                (conversation_id,)
            ).fetchone()
            
            conn.close()
            
            if row:
                return {
                    "their_name": row["their_name"],
                    "relationship_type": row["relationship_type"],
                    "relationship_description": row["relationship_description"],
                    "recent_topics": json.loads(row["recent_topics"]) if row["recent_topics"] else [],
                    "user_notes": row["user_notes"]
                }
        except Exception as e:
            logger.error(f"Error getting conversation context: {e}")
        
        return {}
    
    async def store_conversation_context(
        self,
        conversation_id: str,
        their_name: Optional[str] = None,
        relationship_type: Optional[str] = None,
        relationship_description: Optional[str] = None,
        recent_topics: Optional[List[str]] = None,
        user_notes: Optional[str] = None
    ) -> bool:
        """Store or update conversation context"""
        if not self.enabled:
            return False
        
        try:
            import sqlite3
            from pathlib import Path
            
            db_path = Path(__file__).parent.parent.parent / "reply_genius_memory.db"
            conn = sqlite3.connect(str(db_path))
            cursor = conn.cursor()
            
            cursor.execute("""
                INSERT OR REPLACE INTO conversation_memory 
                (conversation_id, their_name, relationship_type, relationship_description, recent_topics, user_notes, last_updated)
                VALUES (?, ?, ?, ?, ?, ?, CURRENT_TIMESTAMP)
            """, (
                conversation_id,
                their_name or "",
                relationship_type or "",
                relationship_description or "",
                json.dumps(recent_topics or []),
                user_notes or ""
            ))
            
            conn.commit()
            conn.close()
            
            logger.info(f"✅ Stored context for conversation {conversation_id}")
            return True
        except Exception as e:
            logger.error(f"Error storing conversation context: {e}")
            return False
    
    async def get_successful_patterns(
        self,
        pattern_type: Optional[str] = None,
        limit: int = 5
    ) -> List[Dict[str, Any]]:
        """Get successful reply patterns that got responses"""
        if not self.enabled:
            return []
        
        try:
            import  sqlite3
            from pathlib import Path
            
            db_path = Path(__file__).parent.parent.parent / "reply_genius_memory.db"
            conn = sqlite3.connect(str(db_path))
            conn.row_factory = sqlite3.Row
            cursor = conn.cursor()
            
            if pattern_type:
                rows = cursor.execute(
                    "SELECT * FROM successful_patterns WHERE pattern_type = ? AND response_received = 1 ORDER BY engagement_score DESC LIMIT ?",
                    (pattern_type, limit)
                ).fetchall()
            else:
                rows = cursor.execute(
                    "SELECT * FROM successful_patterns WHERE response_received = 1 ORDER BY engagement_score DESC LIMIT ?",
                    (limit,)
                ).fetchall()
            
            conn.close()
            
            patterns = [
                {
                    "pattern_type": row["pattern_type"],
                    "context": row["context"],
                    "reply_text": row["reply_text"],
                    "engagement_score": row["engagement_score"]
                }
                for row in rows
            ]
            
            return patterns
        except Exception as e:
            logger.error(f"Error getting successful patterns: {e}")
            return []
    
    async def record_interaction(
        self,
        conversation_id: str,
        their_message: str,
        our_reply: str,
        got_response: bool = False
    ) -> bool:
        """Record an interaction and whether it got a response"""
        if not self.enabled:
            return False
        
        try:
            import sqlite3
            from pathlib import Path
            
            db_path = Path(__file__).parent.parent.parent / "reply_genius_memory.db"
            conn = sqlite3.connect(str(db_path))
            cursor = conn.cursor()
            
            cursor.execute("""
                INSERT INTO interaction_history (conversation_id, their_message, our_reply, got_response)
                VALUES (?, ?, ?, ?)
            """, (conversation_id, their_message, our_reply, 1 if got_response else 0))
            
            conn.commit()
            conn.close()
            
            logger.info(f"✅ Recorded interaction for conversation {conversation_id}")
            return True
        except Exception as e:
            logger.error(f"Error recording interaction: {e}")
            return False
    
    async def get_response_rate(self, conversation_id: Optional[str] = None) -> Dict[str, Any]:
        """Get response rate statistics"""
        if not self.enabled:
            return {"total_messages": 0, "responses_received": 0, "response_rate": 0}
        
        try:
            import sqlite3
            from pathlib import Path
            
            db_path = Path(__file__).parent.parent.parent / "reply_genius_memory.db"
            conn = sqlite3.connect(str(db_path))
            conn.row_factory = sqlite3.Row
            cursor = conn.cursor()
            
            if conversation_id:
                stats = cursor.execute("""
                    SELECT 
                        COUNT(*) as total_messages,
                        SUM(got_response) as responses_received,
                        CAST(SUM(got_response) AS FLOAT) / COUNT(*) as response_rate
                    FROM interaction_history
                    WHERE conversation_id = ?
                """, (conversation_id,)).fetchone()
            else:
                stats = cursor.execute("""
                    SELECT 
                        COUNT(*) as total_messages,
                        SUM(got_response) as responses_received,
                        CAST(SUM(got_response) AS FLOAT) / COUNT(*) as response_rate
                    FROM interaction_history
                """).fetchone()
            
            conn.close()
            
            return {
                "total_messages": stats["total_messages"] or 0,
                "responses_received": stats["responses_received"] or 0,
                "response_rate": round((stats["response_rate"] or 0) * 100, 2)
            }
        except Exception as e:
            logger.error(f"Error getting response rate: {e}")
            return {"total_messages": 0, "responses_received": 0, "response_rate": 0}


# Global instance
_mcp_memory = None


async def get_mcp_memory() -> MCPConversationMemory:
    """Get or create the global MCP memory instance"""
    global _mcp_memory
    
    if _mcp_memory is None:
        _mcp_memory = MCPConversationMemory()
        await _mcp_memory.start_server()
    
    return _mcp_memory
