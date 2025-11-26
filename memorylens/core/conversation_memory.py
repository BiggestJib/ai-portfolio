
from typing import List, Dict, Optional
from datetime import datetime
import logging

logger = logging.getLogger(__name__)


class ConversationMemory:
    """
    🧠 CONVERSATION MEMORY MANAGER
    
    Gives LLM short-term memory of the current conversation
    
    Features:
    - Maintains conversation context
    - Sliding window (keeps last N messages)
    - Automatic summarization for long conversations
    - Entity tracking across conversation
    """
    
    def __init__(
        self,
        max_messages: int = 20,
        summarize_threshold: int = 30,
        llm_factory=None
    ):
        self.max_messages = max_messages
        self.summarize_threshold = summarize_threshold
        self.llm_factory = llm_factory
        
        self.messages: List[Dict] = []
        self.summary: Optional[str] = None
        self.entities_mentioned: Dict[str, int] = {}  # Track recurring entities
    
    def add_message(self, role: str, content: str, metadata: Optional[Dict] = None):
        """Add a message to conversation history"""
        message = {
            'role': role,
            'content': content,
            'timestamp': datetime.now().isoformat(),
            'metadata': metadata or {}
        }
        
        self.messages.append(message)
        
        # Extract entities from user messages
        if role == 'user':
            self._track_entities(content)
        
        # Auto-summarize if too long
        if len(self.messages) > self.summarize_threshold:
            self._auto_summarize()
    
    def get_context(
        self,
        include_summary: bool = True,
        max_tokens: int = 2000
    ) -> str:
        """
        Build conversation context string for LLM
        
        Returns:
            Formatted conversation history with optional summary
        """
        context_parts = []
        
        # Add summary if available
        if include_summary and self.summary:
            context_parts.append(f"CONVERSATION SUMMARY:\n{self.summary}\n")
        
        # Add recent messages
        recent_messages = self.messages[-self.max_messages:]
        
        if recent_messages:
            context_parts.append("RECENT CONVERSATION:")
            
            for msg in recent_messages:
                role = msg['role'].upper()
                content = msg['content']
                
                # Truncate very long messages
                if len(content) > 500:
                    content = content[:500] + "..."
                
                context_parts.append(f"{role}: {content}")
        
        # Add entity tracking info
        if self.entities_mentioned:
            top_entities = sorted(
                self.entities_mentioned.items(),
                key=lambda x: x[1],
                reverse=True
            )[:5]
            
            entities_str = ", ".join([f"{e} ({c}x)" for e, c in top_entities])
            context_parts.append(f"\nRECURRING ENTITIES: {entities_str}")
        
        full_context = "\n".join(context_parts)
        
        # Truncate if too long (rough token estimate: 1 token ≈ 4 chars)
        max_chars = max_tokens * 4
        if len(full_context) > max_chars:
            full_context = full_context[:max_chars] + "\n[... truncated ...]"
        
        return full_context
    
    def _track_entities(self, text: str):
        """Track entities mentioned across conversation"""
        import re
        
        # Extract capitalized words (likely names/entities)
        words = text.split()
        for word in words:
            clean = word.strip('.,!?;:')
            if clean and len(clean) > 1 and clean[0].isupper():
                entity = clean.lower()
                self.entities_mentioned[entity] = self.entities_mentioned.get(entity, 0) + 1
    
    def _auto_summarize(self):
        """
        Automatically summarize old messages when conversation gets too long
        """
        if not self.llm_factory or len(self.messages) < self.summarize_threshold:
            return
        
        try:
            # Get messages to summarize (oldest half)
            to_summarize = self.messages[:len(self.messages) // 2]
            
            # Build prompt
            conversation_text = "\n".join([
                f"{msg['role'].upper()}: {msg['content']}"
                for msg in to_summarize
            ])
            
            prompt = f"""Summarize this conversation concisely, preserving key facts and context:

{conversation_text}

Summary (2-3 sentences):"""
            
            from models.llm_factory import Message, MessageRole, GenerationConfig
            
            response = self.llm_factory.generate(
                messages=[Message(MessageRole.USER, prompt)],
                config=GenerationConfig(max_tokens=200, temperature=0.3)
            )
            
            # Update summary
            if self.summary:
                self.summary = f"{self.summary}\n\n{response.content}"
            else:
                self.summary = response.content
            
            # Remove summarized messages, keep recent ones
            self.messages = self.messages[len(to_summarize):]
            
            logger.info(f"✅ Auto-summarized {len(to_summarize)} messages")
        
        except Exception as e:
            logger.warning(f"Auto-summarization failed: {e}")
    
    def clear(self):
        """Clear conversation history"""
        self.messages = []
        self.summary = None
        self.entities_mentioned = {}
    
    def get_last_n_messages(self, n: int = 5) -> List[Dict]:
        """Get last N messages"""
        return self.messages[-n:] if self.messages else []
    
    def find_message_by_content(self, search_term: str) -> Optional[Dict]:
        """Find a message containing specific text"""
        search_lower = search_term.lower()
        
        for msg in reversed(self.messages):  # Search from most recent
            if search_lower in msg['content'].lower():
                return msg
        
        return None

