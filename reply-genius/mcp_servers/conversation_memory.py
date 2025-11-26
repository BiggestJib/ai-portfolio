"""
MCP Conversation Memory Server
Stores and retrieves conversation context, successful patterns, and relationship notes.
"""

import json
import sqlite3
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Any
import mcp.types as types
from mcp.server import Server
from mcp.server.stdio import stdio_server
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Initialize MCP server
server = Server("conversation-memory")

# Database setup
DB_PATH = Path(__file__).parent.parent.parent / "reply_genius_memory.db"


def get_db_connection():
    """Get database connection"""
    conn = sqlite3.connect(str(DB_PATH))
    conn.row_factory = sqlite3.Row
    return conn


def init_database():
    """Initialize memory database"""
    conn = get_db_connection()
    cursor = conn.cursor()
    
    # Conversation context table
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS conversation_memory (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            conversation_id TEXT NOT NULL,
            their_name TEXT,
            relationship_type TEXT,
            relationship_description TEXT,
            recent_topics TEXT,  -- JSON array
            user_notes TEXT,
            last_updated TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            UNIQUE(conversation_id)
        )
    """)
    
    # Successful pattern tracking
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS successful_patterns (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            pattern_type TEXT NOT NULL,
            context TEXT,  -- What situation it worked in
            reply_text TEXT NOT NULL,
            response_received INTEGER DEFAULT 0,  -- 1 if they responded
            engagement_score REAL,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    """)
    
    # Recent interactions
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS interaction_history (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            conversation_id TEXT NOT NULL,
            their_message TEXT,
            our_reply TEXT,
            timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            got_response INTEGER DEFAULT 0
        )
    """)
    
    conn.commit()
    conn.close()
    logger.info(f"✅ Memory database initialized at {DB_PATH}")


# Initialize on startup
init_database()


@server.list_tools()
async def list_tools() -> list[types.Tool]:
    """List available conversation memory tools"""
    return [
        types.Tool(
            name="get_conversation_context",
            description="Retrieve stored context for a conversation including relationship details, recent topics, and notes",
            inputSchema={
                "type": "object",
                "properties": {
                    "conversation_id": {
                        "type": "string",
                        "description": "Unique identifier for the conversation"
                    }
                },
                "required": ["conversation_id"]
            }
        ),
        types.Tool(
            name="store_conversation_context",
            description="Store or update conversation context and relationship details",
            inputSchema={
                "type": "object",
                "properties": {
                    "conversation_id": {"type": "string"},
                    "their_name": {"type": "string"},
                    "relationship_type": {"type": "string"},
                    "relationship_description": {"type": "string"},
                    "recent_topics": {
                        "type": "array",
                        "items": {"type": "string"}
                    },
                    "user_notes": {"type": "string"}
                },
                "required": ["conversation_id"]
            }
        ),
        types.Tool(
            name="get_successful_patterns",
            description="Retrieve successful reply patterns that got responses",
            inputSchema={
                "type": "object",
                "properties": {
                    "pattern_type": {
                        "type": "string",
                        "description": "Type of pattern: callback, curiosity, challenge, etc"
                    },
                    "limit": {
                        "type": "integer",
                        "description": "Maximum number of patterns to return",
                        "default": 5
                    }
                },
                "required": []
            }
        ),
        types.Tool(
            name="record_interaction",
            description="Record an interaction and whether it got a response",
            inputSchema={
                "type": "object",
                "properties": {
                    "conversation_id": {"type": "string"},
                    "their_message": {"type": "string"},
                    "our_reply": {"type": "string"},
                    "got_response": {"type": "boolean"}
                },
                "required": ["conversation_id", "their_message", "our_reply"]
            }
        ),
        types.Tool(
            name="analyze_response_rate",
            description="Get response rate statistics for pattern optimization",
            inputSchema={
                "type": "object",
                "properties": {
                    "conversation_id": {
                        "type": "string",
                        "description": "Optional: Filter by conversation"
                    }
                },
                "required": []
            }
        )
    ]


@server.call_tool()
async def call_tool(name: str, arguments: dict) -> list[types.TextContent]:
    """Handle tool calls"""
    
    if name == "get_conversation_context":
        conversation_id = arguments["conversation_id"]
        
        conn = get_db_connection()
        cursor = conn.cursor()
        
        row = cursor.execute(
            "SELECT * FROM conversation_memory WHERE conversation_id = ?",
            (conversation_id,)
        ).fetchone()
        
        conn.close()
        
        if row:
            context = {
                "their_name": row["their_name"],
                "relationship_type": row["relationship_type"],
                "relationship_description": row["relationship_description"],
                "recent_topics": json.loads(row["recent_topics"]) if row["recent_topics"] else [],
                "user_notes": row["user_notes"],
                "last_updated": row["last_updated"]
            }
            return [types.TextContent(
                type="text",
                text=json.dumps(context, indent=2)
            )]
        else:
            return [types.TextContent(
                type="text",
                text=json.dumps({"error": "No context found for this conversation"})
            )]
    
    elif name == "store_conversation_context":
        conversation_id = arguments["conversation_id"]
        their_name = arguments.get("their_name", "")
        relationship_type = arguments.get("relationship_type", "")
        relationship_description = arguments.get("relationship_description", "")
        recent_topics = json.dumps(arguments.get("recent_topics", []))
        user_notes = arguments.get("user_notes", "")
        
        conn = get_db_connection()
        cursor = conn.cursor()
        
        cursor.execute("""
            INSERT OR REPLACE INTO conversation_memory 
            (conversation_id, their_name, relationship_type, relationship_description, recent_topics, user_notes, last_updated)
            VALUES (?, ?, ?, ?, ?, ?, CURRENT_TIMESTAMP)
        """, (conversation_id, their_name, relationship_type, relationship_description, recent_topics, user_notes))
        
        conn.commit()
        conn.close()
        
        return [types.TextContent(
            type="text",
            text=json.dumps({"success": True, "message": "Context stored successfully"})
        )]
    
    elif name == "get_successful_patterns":
        pattern_type = arguments.get("pattern_type")
        limit = arguments.get("limit", 5)
        
        conn = get_db_connection()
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
        
        return [types.TextContent(
            type="text",
            text=json.dumps(patterns, indent=2)
        )]
    
    elif name == "record_interaction":
        conversation_id = arguments["conversation_id"]
        their_message = arguments["their_message"]
        our_reply = arguments["our_reply"]
        got_response = 1 if arguments.get("got_response", False) else 0
        
        conn = get_db_connection()
        cursor = conn.cursor()
        
        cursor.execute("""
            INSERT INTO interaction_history (conversation_id, their_message, our_reply, got_response)
            VALUES (?, ?, ?, ?)
        """, (conversation_id, their_message, our_reply, got_response))
        
        conn.commit()
        conn.close()
        
        return [types.TextContent(
            type="text",
            text=json.dumps({"success": True, "message": "Interaction recorded"})
        )]
    
    elif name == "analyze_response_rate":
        conversation_id = arguments.get("conversation_id")
        
        conn = get_db_connection()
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
        
        result = {
            "total_messages": stats["total_messages"],
            "responses_received": stats["responses_received"],
            "response_rate": round(stats["response_rate"] * 100, 2) if stats["response_rate"] else 0
        }
        
        return [types.TextContent(
            type="text",
            text=json.dumps(result, indent=2)
        )]
    
    else:
        return [types.TextContent(
            type="text",
            text=json.dumps({"error": f"Unknown tool: {name}"})
        )]


async def main():
    """Run the MCP server"""
    async with stdio_server() as (read_stream, write_stream):
        await server.run(
            read_stream,
            write_stream,
            server.create_initialization_options()
        )


if __name__ == "__main__":
    import asyncio
    asyncio.run(main())
