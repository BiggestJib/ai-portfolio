import logging
from typing import List, Dict, Any, Optional
from core.database import DatabaseManager
from config.settings import get_settings

logger = logging.getLogger(__name__)

class ContextEngine:
    """
    Intelligent Context Manager for long-term memory and summarization.
    Ensures the AI remembers key details without hitting token limits.
    """
    
    def __init__(self, db_manager: DatabaseManager):
        self.db = db_manager
        self.settings = get_settings()
        self.llm = self._init_llm()
        
    def _init_llm(self):
        """Initialize LLM for summarization (uses primary provider)"""
        try:
            # Reuse existing provider logic or simple client
            # For summarization, we can use the active provider
            
            if self.settings.active_provider == 'openai' and self.settings.is_provider_available('openai'):
                from openai import OpenAI
                config = self.settings.get_api_config('openai')
                return OpenAI(api_key=config.api_key)
            elif self.settings.active_provider == 'groq' and self.settings.is_provider_available('groq'):
                from groq import Groq
                config = self.settings.get_api_config('groq')
                return Groq(api_key=config.api_key)
            elif self.settings.active_provider == 'anthropic' and self.settings.is_provider_available('anthropic'):
                from anthropic import Anthropic
                config = self.settings.get_api_config('anthropic')
                return Anthropic(api_key=config.api_key)
            return None
        except Exception as e:
            logger.error(f"Failed to init ContextEngine LLM: {e}")
            return None

    def get_context_formatted(self, conversation_id: int, limit: int = 20) -> str:
        """
        Get formatted context for generation:
        [SUMMARY OF PAST] + [RECENT MESSAGES]
        """
        conversation = self.db.get_conversation(conversation_id)
        if not conversation:
            return ""
            
        messages = self.db.get_messages(conversation_id)
        
        # Split into old and recent
        if len(messages) > limit:
            recent_messages = messages[-limit:]
            
            # If we have a summary, use it. If not, and we have enough history, trigger summarization
            summary = conversation.get('summary')
            if not summary and len(messages) > limit + 5:
                # Trigger background summarization (in real app, use task queue)
                # For now, we'll do it lazily or just return what we have
                pass
        else:
            recent_messages = messages
            summary = conversation.get('summary')
            
        context_str = ""
        
        # Add Summary if exists
        if summary:
            context_str += f"PREVIOUS CONTEXT SUMMARY:\n{summary}\n\n"
            
        # Add Recent Messages
        context_str += "RECENT CONVERSATION:\n"
        for msg in recent_messages:
            role = "Them" if msg['role'] == 'user' else "You"
            context_str += f"{role}: {msg['content']}\n"
            
        return context_str

    def summarize_conversation(self, conversation_id: int):
        """
        Summarize the conversation history to save tokens.
        Should be called periodically (e.g., every 20 messages).
        """
        if not self.llm:
            logger.warning("No LLM available for summarization")
            return

        messages = self.db.get_messages(conversation_id)
        if len(messages) < 10:
            return

        # Create transcript
        transcript = "\n".join([f"{m['role']}: {m['content']}" for m in messages])
        
        prompt = f"""Summarize the following conversation history into a concise paragraph. 
        Focus on key facts, relationship dynamics, and important details mentioned.
        
        CONVERSATION:
        {transcript}
        
        SUMMARY:"""
        
        try:
            summary = self._call_llm(prompt)
            if summary:
                self.db.update_summary(conversation_id, summary)
                logger.info(f"Updated summary for conversation {conversation_id}")
        except Exception as e:
            logger.error(f"Summarization failed: {e}")

    def _call_llm(self, prompt: str) -> str:
        """Helper to call LLM"""
        # Simplified call logic similar to other engines
        if hasattr(self.llm, 'chat'):
            response = self.llm.chat.completions.create(
                model=self.settings.get_api_config(self.settings.active_provider).model_name,
                messages=[{"role": "user", "content": prompt}],
                max_tokens=500
            )
            return response.choices[0].message.content
        elif hasattr(self.llm, 'messages'):
            response = self.llm.messages.create(
                model="claude-sonnet-4-20250514",
                messages=[{"role": "user", "content": prompt}],
                max_tokens=500
            )
            return response.content[0].text
        return ""
