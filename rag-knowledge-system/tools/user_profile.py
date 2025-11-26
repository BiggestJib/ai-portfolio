# tools/user_profile.py
"""
Production-grade user profile and preference management.
Tracks user behavior, preferences, and interaction patterns.
"""
import logging
from typing import List, Dict, Any, Optional, Tuple
from dataclasses import dataclass, asdict
from collections import Counter, defaultdict
from datetime import datetime
import json
from pathlib import Path

from langchain_core.documents import Document

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Constants
DEFAULT_PROFILE_DIR = "data/profiles"
DEFAULT_USER_ID = "default_user"
DEFAULT_TOP_N = 3
MIN_HISTORY_FOR_PROFILE = 3


@dataclass
class UserPreferences:
    """User preferences extracted from interaction history"""
    preferred_files: List[str]
    preferred_context_mode: str
    preferred_tone: str
    preferred_format: str
    feedback_summary: Dict[str, int]
    interaction_count: int
    last_updated: str
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return asdict(self)


@dataclass
class InteractionPattern:
    """Detected user interaction patterns"""
    query_complexity: str  # simple, moderate, complex
    detail_level: str  # brief, standard, detailed
    domain_focus: List[str]  # detected topics
    session_duration: float  # average time per query
    success_rate: float  # positive feedback ratio


class UserProfileManager:
    """
    Production-grade user profile manager.
    
    Features:
    - Behavior pattern detection
    - Preference learning
    - Personalization recommendations
    - Profile persistence
    - Privacy-aware (anonymized)
    """
    
    def __init__(
        self,
        profile_dir: str = DEFAULT_PROFILE_DIR,
        min_history_size: int = MIN_HISTORY_FOR_PROFILE
    ):
        """
        Initialize user profile manager.
        
        Args:
            profile_dir: Directory for storing profiles
            min_history_size: Minimum interactions before building profile
        """
        self.profile_dir = Path(profile_dir)
        self.profile_dir.mkdir(parents=True, exist_ok=True)
        
        self.min_history_size = min_history_size
        
        logger.info("UserProfileManager initialized")
    
    def _validate_history(
        self,
        history: List[Dict[str, Any]]
    ) -> Tuple[bool, Optional[str]]:
        """Validate interaction history."""
        if not history:
            return False, "History is empty"
        
        if not isinstance(history, list):
            return False, f"History must be list, got {type(history)}"
        
        for i, entry in enumerate(history):
            if not isinstance(entry, dict):
                return False, f"Entry {i} must be dict, got {type(entry)}"
            
            if "query" not in entry:
                return False, f"Entry {i} missing 'query' field"
        
        return True, None
    
    def _extract_file_preferences(
        self,
        history: List[Dict[str, Any]],
        top_n: int = DEFAULT_TOP_N
    ) -> List[str]:
        """Extract most frequently accessed files."""
        file_counter = Counter()
        
        for entry in history:
            sources = entry.get("sources", [])
            
            for source in sources:
                file_name = None
                if isinstance(source, Document):
                    file_name = source.metadata.get("source") or source.metadata.get("filename")
                elif isinstance(source, dict):
                    file_name = source.get("filename") or source.get("source")
                
                if file_name:
                    file_counter[file_name] += 1
        
        return [file_name for file_name, _ in file_counter.most_common(top_n)]
    
    def _extract_context_mode(self, history: List[Dict[str, Any]]) -> str:
        """Determine preferred context mode."""
        context_counter = Counter()
        
        for entry in history:
            context_mode = entry.get("context_mode")
            if context_mode:
                context_counter[context_mode] += 1
        
        return context_counter.most_common(1)[0][0] if context_counter else "vector"
    
    def _extract_feedback_summary(self, history: List[Dict[str, Any]]) -> Dict[str, int]:
        """Summarize user feedback."""
        feedback_counter = Counter()
        
        for entry in history:
            feedback = entry.get("feedback")
            if feedback:
                feedback_counter[feedback] += 1
        
        return dict(feedback_counter)
    
    def _detect_tone_preference(self, history: List[Dict[str, Any]]) -> str:
        """Detect preferred communication tone."""
        tone_indicators = {
            "casual": ["explain", "simple", "help", "understand", "eli5", "basics"],
            "formal": ["analysis", "research", "study", "examine", "investigate"],
            "technical": ["algorithm", "implementation", "architecture", "technical", "detailed"]
        }
        
        tone_counter = Counter()
        
        for entry in history:
            query = entry.get("query", "").lower()
            for tone, keywords in tone_indicators.items():
                if any(word in query for word in keywords):
                    tone_counter[tone] += 1
        
        return tone_counter.most_common(1)[0][0] if tone_counter else "neutral"
    
    def _detect_format_preference(self, history: List[Dict[str, Any]]) -> str:
        """Detect preferred response format."""
        format_indicators = {
            "bullets": ["summary", "key points", "bullets", "list", "highlights"],
            "structured": ["report", "table", "analysis", "breakdown", "organized"],
            "narrative": ["explain", "describe", "tell me", "story", "walk through"],
            "technical": ["code", "formula", "equation", "implementation"]
        }
        
        format_counter = Counter()
        
        for entry in history:
            query = entry.get("query", "").lower()
            for fmt, keywords in format_indicators.items():
                if any(word in query for word in keywords):
                    format_counter[fmt] += 1
        
        return format_counter.most_common(1)[0][0] if format_counter else "default"
    
    def _detect_query_complexity(self, history: List[Dict[str, Any]]) -> str:
        """Analyze query complexity patterns."""
        complexity_scores = []
        
        for entry in history:
            query = entry.get("query", "")
            score = 0
            
            if len(query) > 100:
                score += 2
            elif len(query) > 50:
                score += 1
            
            question_words = ["what", "why", "how", "when", "where", "who"]
            question_count = sum(1 for word in question_words if word in query.lower())
            score += min(question_count, 3)
            
            technical_terms = ["implement", "optimize", "algorithm", "architecture", "compare"]
            if any(term in query.lower() for term in technical_terms):
                score += 2
            
            complexity_scores.append(score)
        
        if not complexity_scores:
            return "moderate"
        
        avg_score = sum(complexity_scores) / len(complexity_scores)
        
        if avg_score < 2:
            return "simple"
        elif avg_score < 4:
            return "moderate"
        else:
            return "complex"
    
    def _detect_interaction_patterns(self, history: List[Dict[str, Any]]) -> InteractionPattern:
        """Detect comprehensive interaction patterns."""
        complexity = self._detect_query_complexity(history)
        
        detail_scores = []
        for entry in history:
            answer = entry.get("answer", "")
            if len(answer) < 200:
                detail_scores.append(1)
            elif len(answer) < 500:
                detail_scores.append(2)
            else:
                detail_scores.append(3)
        
        avg_detail = sum(detail_scores) / len(detail_scores) if detail_scores else 2
        if avg_detail < 1.5:
            detail_level = "brief"
        elif avg_detail < 2.5:
            detail_level = "standard"
        else:
            detail_level = "detailed"
        
        all_words = []
        for entry in history:
            query = entry.get("query", "").lower()
            words = query.split()
            all_words.extend([w for w in words if len(w) > 4])
        
        word_counter = Counter(all_words)
        domain_focus = [word for word, _ in word_counter.most_common(5)]
        
        feedback_summary = self._extract_feedback_summary(history)
        total_feedback = sum(feedback_summary.values())
        positive_feedback = feedback_summary.get("positive", 0) + feedback_summary.get("helpful", 0)
        success_rate = positive_feedback / total_feedback if total_feedback > 0 else 0.5
        
        durations = [entry.get("processing_time", 0) for entry in history]
        avg_duration = sum(durations) / len(durations) if durations else 0.0
        
        return InteractionPattern(
            query_complexity=complexity,
            detail_level=detail_level,
            domain_focus=domain_focus,
            session_duration=avg_duration,
            success_rate=success_rate
        )
    
    def build_profile(
        self,
        history: List[Dict[str, Any]],
        user_id: str = "default"
    ) -> Optional[UserPreferences]:
        """
        Build user profile from interaction history.
        
        Args:
            history: List of interaction entries
            user_id: User identifier
            
        Returns:
            UserPreferences object or None if insufficient data
        """
        is_valid, error = self._validate_history(history)
        if not is_valid:
            logger.error(f"Invalid history: {error}")
            return None
        
        if len(history) < self.min_history_size:
            logger.warning(f"Insufficient history ({len(history)} < {self.min_history_size})")
            return None
        
        logger.info(f"Building profile from {len(history)} interactions...")
        
        try:
            profile = UserPreferences(
                preferred_files=self._extract_file_preferences(history),
                preferred_context_mode=self._extract_context_mode(history),
                preferred_tone=self._detect_tone_preference(history),
                preferred_format=self._detect_format_preference(history),
                feedback_summary=self._extract_feedback_summary(history),
                interaction_count=len(history),
                last_updated=datetime.now().isoformat()
            )
            
            logger.info(f"✅ Profile built: tone={profile.preferred_tone}, format={profile.preferred_format}")
            self._save_profile(user_id, profile)
            return profile
            
        except Exception as e:
            logger.error(f"Failed to build profile: {e}")
            return None
    
    def _save_profile(self, user_id: str, profile: UserPreferences):
        """Save user profile to disk."""
        try:
            profile_path = self.profile_dir / f"{user_id}_profile.json"
            with open(profile_path, 'w') as f:
                json.dump(profile.to_dict(), f, indent=2)
            logger.info(f"Profile saved: {profile_path}")
        except Exception as e:
            logger.error(f"Failed to save profile: {e}")
    
    def load_profile(self, user_id: str = "default") -> Optional[UserPreferences]:
        """Load user profile from disk."""
        profile_path = self.profile_dir / f"{user_id}_profile.json"
        
        if not profile_path.exists():
            logger.info(f"No profile found for user: {user_id}")
            return None
        
        try:
            with open(profile_path, 'r') as f:
                data = json.load(f)
            profile = UserPreferences(**data)
            logger.info(f"Loaded profile for user: {user_id}")
            return profile
        except Exception as e:
            logger.error(f"Failed to load profile: {e}")
            return None
    
    def get_personalization_hints(self, profile: UserPreferences) -> Dict[str, Any]:
        """Generate personalization hints for query processing."""
        return {
            "boost_sources": profile.preferred_files,
            "context_mode": profile.preferred_context_mode,
            "response_tone": profile.preferred_tone,
            "response_format": profile.preferred_format,
            "success_indicators": profile.feedback_summary
        }


# ============================================================================
# BACKWARD-COMPATIBLE FUNCTIONS
# ============================================================================

def default_profile() -> Dict[str, str]:
    """Get default user profile (backward compatible)."""
    return {
        "name": "User",
        "role": "Beginner",
        "tone": "Friendly",
        "format": "default",
        "domain": "General"
    }


def format_profile_context(profile: Dict[str, str]) -> str:
    """Format profile into context string for LLM (backward compatible)."""
    return (
        f"You are assisting a {profile.get('role', 'User')} in the field of {profile.get('domain', 'General')}.\n"
        f"Respond in a {profile.get('tone', 'Friendly')} tone.\n"
        f"User's name is {profile.get('name', 'User')}.\n"
    )


def build_user_profile(history: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Build user profile (backward compatible)."""
    manager = UserProfileManager()
    profile = manager.build_profile(history)
    
    if profile:
        return profile.to_dict()
    else:
        return {
            "preferred_files": [],
            "preferred_context_mode": "vector",
            "preferred_tone": "neutral",
            "preferred_format": "default",
            "feedback_summary": {},
            "interaction_count": 0
        }


def detect_user_preferences(history: List[Dict[str, Any]]) -> Dict[str, str]:
    """Detect user preferences (backward compatible)."""
    manager = UserProfileManager()
    tone = manager._detect_tone_preference(history)
    format_pref = manager._detect_format_preference(history)
    
    return {
        "tone": tone,
        "format": format_pref
    }


def get_profile_for_user(user_id: str = DEFAULT_USER_ID) -> Dict[str, str]:
    """Get profile for a specific user."""
    manager = UserProfileManager()
    profile = manager.load_profile(user_id)
    
    if profile:
        return {
            "name": "User",
            "role": "Beginner",
            "tone": profile.preferred_tone,
            "format": profile.preferred_format,
            "domain": "General"
        }
    return default_profile()


def create_custom_profile(
    name: str,
    role: str = "Beginner",
    tone: str = "Friendly",
    language: str = "English",
    domain: str = "General"
) -> Dict[str, str]:
    """Create a custom profile."""
    return {
        "name": name,
        "role": role,
        "tone": tone,
        "language": language,
        "domain": domain
    }


def format_profile_for_rag(profile: Dict[str, str]) -> str:
    """Format profile for RAG system prompts."""
    return format_profile_context(profile)


# Example usage
if __name__ == "__main__":
    sample_history = [
        {
            "query": "Explain machine learning in simple terms",
            "answer": "Machine learning is...",
            "sources": [Document(page_content="...", metadata={"source": "ml_intro.pdf"})],
            "context_mode": "vector",
            "feedback": "positive",
            "processing_time": 1.5
        },
        {
            "query": "What are the key points of deep learning?",
            "answer": "Key points include...",
            "sources": [Document(page_content="...", metadata={"source": "ml_intro.pdf"})],
            "context_mode": "hybrid",
            "feedback": "helpful"
        },
        {
            "query": "Help me understand neural networks",
            "answer": "Neural networks are...",
            "sources": [],
            "context_mode": "vector",
            "feedback": "positive"
        }
    ]
    
    manager = UserProfileManager()
    profile = manager.build_profile(sample_history, user_id="test_user")
    
    if profile:
        print("\n📊 User Profile:")
        print(f"  Preferred files: {profile.preferred_files}")
        print(f"  Context mode: {profile.preferred_context_mode}")
        print(f"  Tone: {profile.preferred_tone}")
        print(f"  Format: {profile.preferred_format}")
        print(f"  Interactions: {profile.interaction_count}")
        print(f"  Feedback: {profile.feedback_summary}")
        
        hints = manager.get_personalization_hints(profile)
        print(f"\n💡 Personalization Hints:")
        print(json.dumps(hints, indent=2))