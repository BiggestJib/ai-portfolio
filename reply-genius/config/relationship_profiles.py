"""
Relationship Profile Definitions
Enterprise-grade relationship archetype system with behavioral modeling and dynamic adaptation.
Author: ReplyGenius Team
Version: 1.0.0
"""

from typing import Dict, Any, List, Optional, Set, Tuple
from dataclasses import dataclass, field
from enum import Enum
from functools import lru_cache
import logging

logger = logging.getLogger(__name__)


class FormalityLevel(float, Enum):
    """Formality levels with semantic meaning"""
    VERY_CASUAL = 0.1
    CASUAL = 0.3
    NEUTRAL = 0.5
    SEMI_FORMAL = 0.6
    FORMAL = 0.8
    VERY_FORMAL = 1.0


class EmojiUsage(str, Enum):
    """Emoji usage patterns"""
    NONE = "none"
    MINIMAL = "minimal"          # 0-1 per message
    MODERATE = "moderate"        # 1-3 per message
    HEAVY = "heavy"              # 3+ per message
    CONTEXTUAL = "contextual"    # Varies by mood/topic


class HumorStyle(str, Enum):
    """Types of humor appropriate for relationship"""
    NONE = "none"
    MINIMAL = "minimal"          # Rare, safe jokes
    WITTY = "witty"              # Clever wordplay
    PLAYFUL = "playful"          # Teasing, banter
    SARCASTIC = "sarcastic"      # Sarcasm (use carefully)
    ABSURD = "absurd"            # Random/meme humor


class QuestionFrequency(str, Enum):
    """How often to ask questions"""
    RARE = "rare"                # Only when necessary
    LOW = "low"                  # 1 per 3-4 messages
    MEDIUM = "medium"            # 1 per 2 messages
    HIGH = "high"                # Nearly every message
    ADAPTIVE = "adaptive"        # Match their pattern


class ConversationPhase(str, Enum):
    """Stages of relationship development"""
    INITIAL_CONTACT = "initial_contact"
    BUILDING_RAPPORT = "building_rapport"
    ESTABLISHED = "established"
    DEEPENING = "deepening"
    MAINTAINING = "maintaining"
    DECLINING = "declining"
    RECOVERY = "recovery"


@dataclass
class ResponseTiming:
    """Timing strategy for responses"""
    min_seconds: int
    max_seconds: int
    immediate_threshold: float = 0.2  # 20% chance of instant reply
    
    def get_range_minutes(self) -> Tuple[int, int]:
        """Get timing range in minutes"""
        return (self.min_seconds // 60, self.max_seconds // 60)


@dataclass
class CommunicationStyle:
    """Detailed communication style parameters"""
    formality_level: FormalityLevel
    emoji_usage: EmojiUsage
    humor_style: HumorStyle
    question_frequency: QuestionFrequency
    
    # Advanced style parameters
    sentence_length: str = "medium"  # short, medium, long, varied
    punctuation_style: str = "casual"  # minimal, casual, standard, formal
    capitalization: str = "mixed"  # lowercase, mixed, standard
    uses_slang: bool = True
    uses_abbreviations: bool = True
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for serialization"""
        return {
            "formality": self.formality_level.value,
            "emojis": self.emoji_usage.value,
            "humor": self.humor_style.value,
            "questions": self.question_frequency.value,
            "sentence_length": self.sentence_length,
            "punctuation": self.punctuation_style,
            "capitalization": self.capitalization,
            "slang": self.uses_slang,
            "abbreviations": self.uses_abbreviations,
        }


@dataclass
class BehavioralGuidelines:
    """Strategic behavioral rules"""
    boldness_default: float  # 0.0-1.0
    max_effort_ratio: float  # Max investment vs their effort
    min_effort_ratio: float = 0.7  # Min to avoid seeming disinterested
    
    # Advanced behavioral parameters
    compliment_frequency: str = "moderate"  # rare, moderate, frequent
    vulnerability_level: str = "guarded"  # closed, guarded, open, very_open
    initiative_taking: str = "balanced"  # passive, balanced, proactive
    
    # Conversation mechanics
    double_text_allowed: bool = False
    voice_note_appropriate: bool = True
    call_appropriate: bool = False
    
    def validate(self) -> Tuple[bool, Optional[str]]:
        """Validate behavioral parameters"""
        if not 0.0 <= self.boldness_default <= 1.0:
            return False, "boldness_default must be between 0.0 and 1.0"
        if self.max_effort_ratio < self.min_effort_ratio:
            return False, "max_effort_ratio must be >= min_effort_ratio"
        return True, None


@dataclass
class ConversationStrategy:
    """Strategic conversation guidance"""
    primary_goal: str
    secondary_goals: List[str]
    success_indicators: List[str]
    
    # Topic management
    recommended_topics: List[str]
    avoid_topics: List[str]
    conversation_starters: List[str]
    
    # Phase-specific strategies
    phase_strategies: Dict[ConversationPhase, List[str]] = field(default_factory=dict)
    
    # Recovery tactics
    recovery_strategies: Dict[str, List[str]] = field(default_factory=dict)


@dataclass
class RedFlags:
    """Things to avoid in this relationship type"""
    critical_warnings: List[str]  # Never do these
    moderate_warnings: List[str]  # Be careful with these
    context_dependent: List[str]  # Depends on situation
    
    def get_all_warnings(self) -> List[str]:
        """Get all warnings combined"""
        return self.critical_warnings + self.moderate_warnings + self.context_dependent


@dataclass
class RelationshipProfile:
    """
    Comprehensive relationship archetype definition.
    Defines all behavioral parameters for a specific relationship type.
    """
    # Core identification
    id: str
    name: str
    emoji: str
    description: str
    category: str  # romantic, friendship, professional, family, other
    
    # Communication style
    communication: CommunicationStyle
    
    # Behavioral guidelines
    behavior: BehavioralGuidelines
    
    # Strategic guidance
    strategy: ConversationStrategy
    
    # Risk management
    red_flags: RedFlags
    
    # Response timing
    timing: ResponseTiming
    
    # Relationship dynamics
    flirtiness_allowed: bool = False
    emotional_depth: str = "moderate"  # surface, moderate, deep, very_deep
    commitment_level: str = "casual"  # casual, moderate, committed, intense
    
    # Metadata
    tags: Set[str] = field(default_factory=set)
    version: str = "1.0"
    
    def __post_init__(self):
        """Validate profile on creation"""
        is_valid, error = self.validate()
        if not is_valid:
            raise ValueError(f"Invalid profile '{self.id}': {error}")
    
    def validate(self) -> Tuple[bool, Optional[str]]:
        """Comprehensive validation"""
        if not self.id or not self.name:
            return False, "id and name are required"
        
        is_valid, error = self.behavior.validate()
        if not is_valid:
            return False, f"Behavior validation failed: {error}"
        
        return True, None
    
    def get_display_name(self) -> str:
        """Get formatted display name"""
        return f"{self.emoji} {self.name}"
    
    def matches_tags(self, tags: Set[str]) -> bool:
        """Check if profile matches given tags"""
        return bool(self.tags.intersection(tags))
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for serialization"""
        return {
            "id": self.id,
            "name": self.name,
            "emoji": self.emoji,
            "category": self.category,
            "communication": self.communication.to_dict(),
            "flirtiness_allowed": self.flirtiness_allowed,
            "primary_goal": self.strategy.primary_goal,
        }


class RelationshipProfiles:
    """
    Registry of all relationship profiles with advanced querying capabilities.
    Implements factory pattern for profile creation and management.
    """
    
    _profiles: Dict[str, RelationshipProfile] = None
    _initialized: bool = False
    
    @classmethod
    def _initialize(cls):
        """Lazy initialization of profiles"""
        if cls._initialized:
            return
        
        cls._profiles = cls._build_profiles()
        cls._initialized = True
        logger.info(f"Initialized {len(cls._profiles)} relationship profiles")
    
    @classmethod
    def _build_profiles(cls) -> Dict[str, RelationshipProfile]:
        """Build all relationship profiles"""
        profiles = {}
        
        # ==================== ROMANTIC/DATING ====================
        
        profiles["dating_interested"] = RelationshipProfile(
            id="dating_interested",
            name="Someone I'm interested in (dating)",
            emoji="💕",
            description="Someone you're attracted to and want to pursue romantically",
            category="romantic",
            communication=CommunicationStyle(
                formality_level=FormalityLevel.CASUAL,
                emoji_usage=EmojiUsage.MODERATE,
                humor_style=HumorStyle.PLAYFUL,
                question_frequency=QuestionFrequency.HIGH,
                sentence_length="varied",
                punctuation_style="casual",
                capitalization="mixed",
                uses_slang=True,
                uses_abbreviations=True,
            ),
            behavior=BehavioralGuidelines(
                boldness_default=0.6,
                max_effort_ratio=1.5,
                min_effort_ratio=0.8,
                compliment_frequency="moderate",
                vulnerability_level="guarded",
                initiative_taking="balanced",
                double_text_allowed=False,
                voice_note_appropriate=True,
                call_appropriate=False,
            ),
            strategy=ConversationStrategy(
                primary_goal="Build attraction and chemistry, progress toward date/meetup",
                secondary_goals=[
                    "Establish common interests",
                    "Create emotional investment",
                    "Stand out from other options",
                    "Build sexual tension (subtly)",
                ],
                success_indicators=[
                    "They initiate conversations",
                    "Longer, more engaged replies",
                    "Asks questions back",
                    "Suggests meeting up",
                    "Uses flirty emojis",
                ],
                recommended_topics=[
                    "Shared interests/hobbies",
                    "Travel stories",
                    "Food/restaurants",
                    "Movies/shows/music",
                    "Weekend plans",
                    "Funny stories",
                    "Ambitions/passions",
                ],
                avoid_topics=[
                    "Exes or past relationships",
                    "Heavy personal problems",
                    "Politics (early on)",
                    "Money issues",
                    "Desperation signals",
                ],
                conversation_starters=[
                    "Callback to previous conversation",
                    "Tease about something playful",
                    "Share interesting experience",
                    "Ask about their passion/interest",
                    "Suggest activity together",
                ],
                phase_strategies={
                    ConversationPhase.INITIAL_CONTACT: [
                        "Be interesting, not perfect",
                        "Show personality immediately",
                        "Avoid interview mode",
                    ],
                    ConversationPhase.BUILDING_RAPPORT: [
                        "Find commonalities",
                        "Light teasing/banter",
                        "Share stories, not just facts",
                    ],
                    ConversationPhase.ESTABLISHED: [
                        "Suggest meeting up",
                        "Create inside jokes",
                        "Increase investment slightly",
                    ],
                },
                recovery_strategies={
                    "left_on_read": [
                        "Wait 2-3 days minimum",
                        "Send something funny/interesting (no reference to being ignored)",
                        "If ignored again, move on",
                    ],
                    "short_replies": [
                        "Pull back investment",
                        "Stop asking questions",
                        "Let them reinvest",
                    ],
                    "conversation_dying": [
                        "Change topic dramatically",
                        "Share something exciting from your life",
                        "Ask about their passion",
                    ],
                },
            ),
            red_flags=RedFlags(
                critical_warnings=[
                    "Never double/triple text",
                    "Never be overly available",
                    "Never be too sexual too early",
                    "Never overuse compliments",
                    "Never show desperation",
                ],
                moderate_warnings=[
                    "Avoid always initiating",
                    "Don't reply too quickly every time",
                    "Don't over-explain yourself",
                    "Avoid long paragraphs early on",
                ],
                context_dependent=[
                    "Calling (wait until they suggest it)",
                    "Pet names (only if they use them first)",
                    "Good morning/night texts (gauge interest first)",
                ],
            ),
            timing=ResponseTiming(
                min_seconds=180,  # 3 minutes
                max_seconds=420,  # 7 minutes
                immediate_threshold=0.15,
            ),
            flirtiness_allowed=True,
            emotional_depth="moderate",
            commitment_level="casual",
            tags={"romantic", "dating", "attraction", "flirty"},
        )
        
        profiles["online_dating_match"] = RelationshipProfile(
            id="online_dating_match",
            name="Online dating match",
            emoji="📱",
            description="Someone you matched with on a dating app",
            category="romantic",
            communication=CommunicationStyle(
                formality_level=FormalityLevel.CASUAL,
                emoji_usage=EmojiUsage.MODERATE,
                humor_style=HumorStyle.PLAYFUL,
                question_frequency=QuestionFrequency.HIGH,
                sentence_length="short",
                uses_slang=True,
            ),
            behavior=BehavioralGuidelines(
                boldness_default=0.7,
                max_effort_ratio=1.3,
                initiative_taking="proactive",
                double_text_allowed=False,
            ),
            strategy=ConversationStrategy(
                primary_goal="Stand out from competition, move off-app to real date quickly",
                secondary_goals=[
                    "Avoid boring small talk",
                    "Get phone number within 5-10 messages",
                    "Set up date within 24-48 hours",
                ],
                success_indicators=[
                    "Engaged, enthusiastic replies",
                    "They give phone number",
                    "Agree to date",
                ],
                recommended_topics=[
                    "Something specific from their profile",
                    "Unique questions (not 'how's your day')",
                    "Playful challenges",
                ],
                avoid_topics=[
                    "Generic compliments",
                    "Boring small talk",
                    "Interview questions",
                ],
                conversation_starters=[
                    "Specific observation from profile",
                    "Playful opening",
                    "Unique question",
                ],
                recovery_strategies={
                    "no_response": [
                        "Wait 24 hours",
                        "Send completely different message",
                        "If ignored twice, unmatch and move on",
                    ],
                },
            ),
            red_flags=RedFlags(
                critical_warnings=[
                    "Never use generic pickup lines",
                    "Don't wait too long to suggest meeting",
                    "Avoid interview mode",
                ],
                moderate_warnings=[
                    "Don't over-text before meeting",
                ],
                context_dependent=[],
            ),
            timing=ResponseTiming(min_seconds=120, max_seconds=360),
            flirtiness_allowed=True,
            tags={"romantic", "dating", "online", "apps"},
        )
        
        # ==================== FRIENDSHIP ====================
        
        profiles["close_friend"] = RelationshipProfile(
            id="close_friend",
            name="Close friend",
            emoji="👥",
            description="A good friend you talk to regularly",
            category="friendship",
            communication=CommunicationStyle(
                formality_level=FormalityLevel.VERY_CASUAL,
                emoji_usage=EmojiUsage.MODERATE,
                humor_style=HumorStyle.PLAYFUL,
                question_frequency=QuestionFrequency.MEDIUM,
                uses_slang=True,
            ),
            behavior=BehavioralGuidelines(
                boldness_default=0.7,
                max_effort_ratio=1.2,
                vulnerability_level="open",
                double_text_allowed=True,
                voice_note_appropriate=True,
                call_appropriate=True,
            ),
            strategy=ConversationStrategy(
                primary_goal="Maintain friendship, have genuine conversations, stay connected",
                secondary_goals=["Support each other", "Make plans", "Share life updates"],
                success_indicators=["Regular communication", "Deep conversations", "Making plans"],
                recommended_topics=["Life updates", "Problems", "Plans", "Jokes", "Memories"],
                avoid_topics=["Being fake", "One-sided venting"],
                conversation_starters=["Check in genuinely", "Share something funny", "Suggest hangout"],
                recovery_strategies={
                    "distant": ["Check in with genuine concern", "Give space if needed"],
                },
            ),
            red_flags=RedFlags(
                critical_warnings=["Don't be a bad friend", "Don't only reach out when you need something"],
                moderate_warnings=["Avoid being too clingy"],
                context_dependent=[],
            ),
            timing=ResponseTiming(min_seconds=60, max_seconds=600, immediate_threshold=0.4),
            tags={"friendship", "close", "genuine"},
        )
        
        profiles["casual_friend"] = RelationshipProfile(
            id="casual_friend",
            name="Casual friend",
            emoji="🤝",
            description="Someone you're friendly with but not super close",
            category="friendship",
            communication=CommunicationStyle(
                formality_level=FormalityLevel.CASUAL,
                emoji_usage=EmojiUsage.MINIMAL,
                humor_style=HumorStyle.PLAYFUL,
                question_frequency=QuestionFrequency.MEDIUM,
            ),
            behavior=BehavioralGuidelines(
                boldness_default=0.5,
                max_effort_ratio=1.0,
                vulnerability_level="guarded",
            ),
            strategy=ConversationStrategy(
                primary_goal="Keep things friendly and light, low pressure",
                secondary_goals=["Maintain casual connection"],
                success_indicators=["Friendly interactions"],
                recommended_topics=["Shared interests", "General chat"],
                avoid_topics=["Deep personal issues"],
                conversation_starters=["Light topics"],
                recovery_strategies={"dying": ["Let it die naturally"]},
            ),
            red_flags=RedFlags(
                critical_warnings=["Don't overshare"],
                moderate_warnings=["Avoid being too intense"],
                context_dependent=[],
            ),
            timing=ResponseTiming(min_seconds=300, max_seconds=1800),
            tags={"friendship", "casual", "light"},
        )
        
        profiles["new_acquaintance"] = RelationshipProfile(
            id="new_acquaintance",
            name="New acquaintance",
            emoji="🆕",
            description="Someone you just met and are getting to know",
            category="friendship",
            communication=CommunicationStyle(
                formality_level=FormalityLevel.NEUTRAL,
                emoji_usage=EmojiUsage.MINIMAL,
                humor_style=HumorStyle.WITTY,
                question_frequency=QuestionFrequency.HIGH,
            ),
            behavior=BehavioralGuidelines(
                boldness_default=0.5,
                max_effort_ratio=1.0,
                vulnerability_level="closed",
            ),
            strategy=ConversationStrategy(
                primary_goal="Build rapport, get to know each other naturally",
                secondary_goals=["Find common ground", "Establish comfort"],
                success_indicators=["Conversation flows naturally"],
                recommended_topics=["Interests", "Hobbies", "Light topics"],
                avoid_topics=["Controversial topics", "Deep personal stuff"],
                conversation_starters=["Ask about interests"],
                recovery_strategies={},
            ),
            red_flags=RedFlags(
                critical_warnings=["Don't be too personal too fast", "Avoid overwhelming"],
                moderate_warnings=[],
                context_dependent=[],
            ),
            timing=ResponseTiming(min_seconds=240, max_seconds=900),
            tags={"friendship", "new", "getting_to_know"},
        )
        
        # ==================== PROFESSIONAL ====================
        
        profiles["coworker"] = RelationshipProfile(
            id="coworker",
            name="Coworker/Professional contact",
            emoji="💼",
            description="Someone you work with professionally",
            category="professional",
            communication=CommunicationStyle(
                formality_level=FormalityLevel.SEMI_FORMAL,
                emoji_usage=EmojiUsage.MINIMAL,
                humor_style=HumorStyle.MINIMAL,
                question_frequency=QuestionFrequency.LOW,
                punctuation_style="standard",
                capitalization="standard",
                uses_slang=False,
            ),
            behavior=BehavioralGuidelines(
                boldness_default=0.4,
                max_effort_ratio=1.0,
                vulnerability_level="closed",
                voice_note_appropriate=False,
                call_appropriate=True,
            ),
            strategy=ConversationStrategy(
                primary_goal="Maintain professional relationship, effective communication",
                secondary_goals=["Build professional rapport"],
                success_indicators=["Clear communication", "Professional respect"],
                recommended_topics=["Work topics", "Light personal chat"],
                avoid_topics=["Controversial topics", "Too personal"],
                conversation_starters=["Work-related inquiries"],
                recovery_strategies={},
            ),
            red_flags=RedFlags(
                critical_warnings=["Never flirt", "Avoid inappropriate topics", "Respect boundaries"],
                moderate_warnings=["Don't message outside work hours unnecessarily"],
                context_dependent=[],
            ),
            timing=ResponseTiming(min_seconds=300, max_seconds=3600),
            tags={"professional", "work", "colleague"},
        )
        
        profiles["boss"] = RelationshipProfile(
            id="boss",
            name="Boss/Superior",
            emoji="👔",
            description="Your manager or someone senior to you",
            category="professional",
            communication=CommunicationStyle(
                formality_level=FormalityLevel.FORMAL,
                emoji_usage=EmojiUsage.NONE,
                humor_style=HumorStyle.MINIMAL,
                question_frequency=QuestionFrequency.RARE,
                punctuation_style="formal",
                capitalization="standard",
                uses_slang=False,
                uses_abbreviations=False,
            ),
            behavior=BehavioralGuidelines(
                boldness_default=0.3,
                max_effort_ratio=1.0,
                vulnerability_level="closed",
                voice_note_appropriate=False,
                call_appropriate=True,
            ),
            strategy=ConversationStrategy(
                primary_goal="Professional, respectful, clear communication",
                secondary_goals=["Show competence", "Be responsive"],
                success_indicators=["Clear responses", "Professional relationship"],
                recommended_topics=["Work matters"],
                avoid_topics=["Personal problems", "Casual chat"],
                conversation_starters=["Work-focused"],
                recovery_strategies={},
            ),
            red_flags=RedFlags(
                critical_warnings=["Never be casual", "Always professional", "Respect hierarchy"],
                moderate_warnings=[],
                context_dependent=[],
            ),
            timing=ResponseTiming(min_seconds=60, max_seconds=1800),
            tags={"professional", "management", "senior"},
        )
        
        # ==================== FAMILY ====================
        
        profiles["family"] = RelationshipProfile(
            id="family",
            name="Family member",
            emoji="👨‍👩‍👧‍👦",
            description="A family member you communicate with",
            category="family",
            communication=CommunicationStyle(
                formality_level=FormalityLevel.CASUAL,
                emoji_usage=EmojiUsage.MODERATE,
                humor_style=HumorStyle.PLAYFUL,
                question_frequency=QuestionFrequency.MEDIUM,
            ),
            behavior=BehavioralGuidelines(
                boldness_default=0.6,
                max_effort_ratio=1.3,
                vulnerability_level="open",
                call_appropriate=True,
            ),
            strategy=ConversationStrategy(
                primary_goal="Stay connected, show care and support",
                secondary_goals=["Share life updates", "Maintain family bonds"],
                success_indicators=["Regular communication", "Genuine connection"],
                recommended_topics=["Family updates", "Life events", "Wellbeing"],
                avoid_topics=["Being dismissive"],
                conversation_starters=["Check in", "Share updates"],
                recovery_strategies={},
            ),
            red_flags=RedFlags(
                critical_warnings=["Don't neglect family"],
                moderate_warnings=[],
                context_dependent=[],
            ),
            timing=ResponseTiming(min_seconds=120, max_seconds=7200, immediate_threshold=0.3),
            tags={"family", "personal", "close"},
        )
        
        # ==================== OTHER ====================
        
        profiles["ex_friendly"] = RelationshipProfile(
            id="ex_friendly",
            name="Ex (staying friendly)",
            emoji="💔",
            description="An ex-partner you're trying to stay cordial with",
            category="other",
            communication=CommunicationStyle(
                formality_level=FormalityLevel.NEUTRAL,
                emoji_usage=EmojiUsage.MINIMAL,
                humor_style=HumorStyle.MINIMAL,
                question_frequency=QuestionFrequency.LOW,
            ),
            behavior=BehavioralGuidelines(
                boldness_default=0.4,
                max_effort_ratio=0.9,
                vulnerability_level="closed",
            ),
            strategy=ConversationStrategy(
                primary_goal="Maintain civil, boundaried communication",
                secondary_goals=["Avoid drama", "Keep distance"],
                success_indicators=["Polite interactions"],
                recommended_topics=["Neutral topics"],
                avoid_topics=["The relationship", "Dating life"],
                conversation_starters=["Brief, polite"],
                recovery_strategies={},
            ),
            red_flags=RedFlags(
                critical_warnings=["Don't flirt", "Don't give mixed signals", "Maintain boundaries"],
                moderate_warnings=["Avoid being too available"],
                context_dependent=[],
            ),
            timing=ResponseTiming(min_seconds=600, max_seconds=7200),
            tags={"ex", "boundaries", "careful"},
        )
        
        # Additional profiles for completeness
        profiles["classmate"] = RelationshipProfile(
            id="classmate",
            name="Classmate/Study buddy",
            emoji="🎓",
            description="Someone from your class or study group",
            category="other",
            communication=CommunicationStyle(
                formality_level=FormalityLevel.CASUAL,
                emoji_usage=EmojiUsage.MINIMAL,
                humor_style=HumorStyle.PLAYFUL,
                question_frequency=QuestionFrequency.MEDIUM,
            ),
            behavior=BehavioralGuidelines(boldness_default=0.5, max_effort_ratio=1.0),
            strategy=ConversationStrategy(
                primary_goal="Coordinate on class/study activities",
                secondary_goals=["Build study partnership"],
                success_indicators=["Effective coordination"],
                recommended_topics=["Class", "Assignments", "Study"],
                avoid_topics=["Being demanding"],
                conversation_starters=["Class-related"],
                recovery_strategies={},
            ),
            red_flags=RedFlags(
                critical_warnings=["Don't be too demanding"],
                moderate_warnings=[],
                context_dependent=[],
            ),
            timing=ResponseTiming(min_seconds=300, max_seconds=3600),
            tags={"academic", "study", "school"},
        )
        
        profiles["activity_partner"] = RelationshipProfile(
            id="activity_partner",
            name="Gym/Activity partner",
            emoji="🏋️",
            description="Someone you do activities with (gym, sports, etc.)",
            category="other",
            communication=CommunicationStyle(
                formality_level=FormalityLevel.CASUAL,
                emoji_usage=EmojiUsage.MINIMAL,
                humor_style=HumorStyle.PLAYFUL,
                question_frequency=QuestionFrequency.LOW,
            ),
            behavior=BehavioralGuidelines(boldness_default=0.5, max_effort_ratio=1.0),
            strategy=ConversationStrategy(
                primary_goal="Coordinate activities, stay motivated",
                secondary_goals=["Build workout consistency"],
                success_indicators=["Regular sessions"],
                recommended_topics=["Workouts", "Progress", "Schedule"],
                avoid_topics=["Being judgmental"],
                conversation_starters=["Activity planning"],
                recovery_strategies={},
            ),
            red_flags=RedFlags(
                critical_warnings=["Don't be pushy"],
                moderate_warnings=[],
                context_dependent=[],
            ),
            timing=ResponseTiming(min_seconds=300, max_seconds=7200),
            tags={"fitness", "activity", "sports"},
        )
        
        profiles["gaming_friend"] = RelationshipProfile(
            id="gaming_friend",
            name="Gaming friend",
            emoji="🎮",
            description="Someone you play games with online",
            category="other",
            communication=CommunicationStyle(
                formality_level=FormalityLevel.VERY_CASUAL,
                emoji_usage=EmojiUsage.MODERATE,
                humor_style=HumorStyle.PLAYFUL,
                question_frequency=QuestionFrequency.LOW,
            ),
            behavior=BehavioralGuidelines(boldness_default=0.6, max_effort_ratio=1.0),
            strategy=ConversationStrategy(
                primary_goal="Have fun gaming together",
                secondary_goals=["Coordinate gaming sessions"],
                success_indicators=["Regular gaming", "Fun interactions"],
                recommended_topics=["Games", "Gaming sessions", "Memes"],
                avoid_topics=["Being toxic"],
                conversation_starters=["Gaming coordination"],
                recovery_strategies={},
            ),
            red_flags=RedFlags(
                critical_warnings=["Don't be toxic", "Don't be salty"],
                moderate_warnings=[],
                context_dependent=[],
            ),
            timing=ResponseTiming(min_seconds=60, max_seconds=3600, immediate_threshold=0.5),
            tags={"gaming", "online", "casual"},
        )
        
        return profiles
    
    # ==================== PUBLIC API ====================
    
    @classmethod
    @lru_cache(maxsize=128)
    def get_profile(cls, profile_id: str) -> Optional[RelationshipProfile]:
        """
        Get a specific relationship profile by ID (cached).
        
        Args:
            profile_id: Unique identifier for the profile
            
        Returns:
            RelationshipProfile or None if not found
        """
        cls._initialize()
        profile = cls._profiles.get(profile_id)
        if not profile:
            logger.warning(f"Profile '{profile_id}' not found")
        return profile
    
    @classmethod
    def get_all_profiles(cls) -> Dict[str, RelationshipProfile]:
        """Get all relationship profiles"""
        cls._initialize()
        return cls._profiles.copy()
    
    @classmethod
    def get_profiles_by_category(cls, category: str) -> List[RelationshipProfile]:
        """
        Get all profiles in a specific category.
        
        Args:
            category: Category name (romantic, friendship, professional, family, other)
            
        Returns:
            List of matching profiles
        """
        cls._initialize()
        return [p for p in cls._profiles.values() if p.category == category]
    
    @classmethod
    def get_profiles_by_tags(cls, tags: Set[str], match_all: bool = False) -> List[RelationshipProfile]:
        """
        Get profiles matching specific tags.
        
        Args:
            tags: Set of tags to match
            match_all: If True, profile must have all tags. If False, any tag matches.
            
        Returns:
            List of matching profiles
        """
        cls._initialize()
        results = []
        for profile in cls._profiles.values():
            if match_all:
                if tags.issubset(profile.tags):
                    results.append(profile)
            else:
                if profile.matches_tags(tags):
                    results.append(profile)
        return results
    
    @classmethod
    def get_profile_names(cls) -> List[str]:
        """
        Get list of all profile display names for UI dropdown.
        Sorted by category for better UX.
        """
        cls._initialize()
        
        # Group by category
        categories = {
            "romantic": [],
            "friendship": [],
            "professional": [],
            "family": [],
            "other": [],
        }
        
        for profile in cls._profiles.values():
            categories[profile.category].append(profile.get_display_name())
        
        # Flatten with category headers
        result = []
        category_names = {
            "romantic": "💘 ROMANTIC",
            "friendship": "👫 FRIENDSHIP",
            "professional": "💼 PROFESSIONAL",
            "family": "👪 FAMILY",
            "other": "📋 OTHER",
        }
        
        for category, profiles in categories.items():
            if profiles:
                result.append(f"--- {category_names[category]} ---")
                result.extend(sorted(profiles))
        
        return result
    
    @classmethod
    def get_profile_by_name(cls, display_name: str) -> Optional[RelationshipProfile]:
        """
        Get profile by display name (e.g., "💕 Someone I'm interested in").
        
        Args:
            display_name: Full display name with emoji
            
        Returns:
            RelationshipProfile or None if not found
        """
        cls._initialize()
        
        # Remove category separator if present
        if display_name.startswith("---"):
            return None
        
        for profile in cls._profiles.values():
            if profile.get_display_name() == display_name:
                return profile
        
        logger.warning(f"Profile with name '{display_name}' not found")
        return None
    
    @classmethod
    def get_categories(cls) -> List[str]:
        """Get list of all profile categories"""
        return ["romantic", "friendship", "professional", "family", "other"]
    
    @classmethod
    def search_profiles(cls, query: str) -> List[RelationshipProfile]:
        """
        Search profiles by name, description, or tags.
        
        Args:
            query: Search term
            
        Returns:
            List of matching profiles
        """
        cls._initialize()
        query_lower = query.lower()
        results = []
        
        for profile in cls._profiles.values():
            if (query_lower in profile.name.lower() or
                query_lower in profile.description.lower() or
                query_lower in profile.category.lower() or
                any(query_lower in tag for tag in profile.tags)):
                results.append(profile)
        
        return results
    
    @classmethod
    def validate_all_profiles(cls) -> Tuple[bool, List[str]]:
        """
        Validate all profiles in the registry.
        
        Returns:
            (is_valid, list_of_errors)
        """
        cls._initialize()
        errors = []
        
        for profile_id, profile in cls._profiles.items():
            is_valid, error = profile.validate()
            if not is_valid:
                errors.append(f"Profile '{profile_id}': {error}")
        
        return len(errors) == 0, errors
    
    @classmethod
    def get_profile_stats(cls) -> Dict[str, Any]:
        """Get statistics about the profile registry"""
        cls._initialize()
        
        category_counts = {}
        for profile in cls._profiles.values():
            category_counts[profile.category] = category_counts.get(profile.category, 0) + 1
        
        all_tags = set()
        for profile in cls._profiles.values():
            all_tags.update(profile.tags)
        
        return {
            "total_profiles": len(cls._profiles),
            "categories": category_counts,
            "unique_tags": len(all_tags),
            "all_tags": sorted(all_tags),
        }
    
    @classmethod
    def export_profile_summary(cls, profile_id: str) -> Dict[str, Any]:
        """
        Export a profile as a simplified dictionary.
        Useful for API responses or serialization.
        """
        profile = cls.get_profile(profile_id)
        if not profile:
            return None
        
        return {
            "id": profile.id,
            "name": profile.name,
            "emoji": profile.emoji,
            "description": profile.description,
            "category": profile.category,
            "formality": profile.communication.formality_level.value,
            "emoji_usage": profile.communication.emoji_usage.value,
            "humor_style": profile.communication.humor_style.value,
            "boldness": profile.behavior.boldness_default,
            "flirtiness_allowed": profile.flirtiness_allowed,
            "primary_goal": profile.strategy.primary_goal,
            "timing_min_minutes": profile.timing.get_range_minutes()[0],
            "timing_max_minutes": profile.timing.get_range_minutes()[1],
            "tags": list(profile.tags),
        }


# ==================== HELPER FUNCTIONS ====================

def get_recommended_profile(user_description: str) -> Optional[RelationshipProfile]:
    """
    Recommend a profile based on user description.
    Uses simple keyword matching.
    
    Args:
        user_description: Natural language description of relationship
        
    Returns:
        Best matching profile or None
    """
    description_lower = user_description.lower()
    
    # Keyword to profile mapping
    keyword_map = {
        "dating": "dating_interested",
        "interested": "dating_interested",
        "crush": "dating_interested",
        "like": "dating_interested",
        "tinder": "online_dating_match",
        "bumble": "online_dating_match",
        "hinge": "online_dating_match",
        "match": "online_dating_match",
        "friend": "close_friend",
        "best friend": "close_friend",
        "coworker": "coworker",
        "colleague": "coworker",
        "boss": "boss",
        "manager": "boss",
        "family": "family",
        "ex": "ex_friendly",
        "classmate": "classmate",
        "gym": "activity_partner",
        "workout": "activity_partner",
        "gaming": "gaming_friend",
    }
    
    for keyword, profile_id in keyword_map.items():
        if keyword in description_lower:
            return RelationshipProfiles.get_profile(profile_id)
    
    return None


def compare_profiles(profile_id1: str, profile_id2: str) -> Dict[str, Any]:
    """
    Compare two profiles to see their differences.
    Useful for understanding profile nuances.
    """
    profile1 = RelationshipProfiles.get_profile(profile_id1)
    profile2 = RelationshipProfiles.get_profile(profile_id2)
    
    if not profile1 or not profile2:
        return None
    
    return {
        "formality_diff": abs(profile1.communication.formality_level.value - 
                             profile2.communication.formality_level.value),
        "boldness_diff": abs(profile1.behavior.boldness_default - 
                            profile2.behavior.boldness_default),
        "max_effort_diff": abs(profile1.behavior.max_effort_ratio - 
                              profile2.behavior.max_effort_ratio),
        "profile1_goal": profile1.strategy.primary_goal,
        "profile2_goal": profile2.strategy.primary_goal,
    }


# ==================== CLI TESTING ====================

if __name__ == "__main__":
    import sys
    
    print("=" * 80)
    print("🎯 ReplyGenius Relationship Profiles System")
    print("=" * 80)
    
    # Validate all profiles
    is_valid, errors = RelationshipProfiles.validate_all_profiles()
    if is_valid:
        print("✅ All profiles validated successfully\n")
    else:
        print("❌ Profile validation errors:")
        for error in errors:
            print(f"  {error}")
        sys.exit(1)
    
    # Display statistics
    stats = RelationshipProfiles.get_profile_stats()
    print(f"📊 Statistics:")
    print(f"  Total profiles: {stats['total_profiles']}")
    print(f"  Categories: {dict(stats['categories'])}")
    print(f"  Unique tags: {stats['unique_tags']}")
    print()
    
    # Display all profiles
    print("📋 Available Profiles:")
    print("-" * 80)
    
    for category in ["romantic", "friendship", "professional", "family", "other"]:
        profiles = RelationshipProfiles.get_profiles_by_category(category)
        if profiles:
            print(f"\n{category.upper()}:")
            for profile in profiles:
                print(f"  {profile.get_display_name()}")
                print(f"    └─ {profile.description}")
                print(f"       Formality: {profile.communication.formality_level.value:.1f} | "
                      f"Boldness: {profile.behavior.boldness_default:.1f} | "
                      f"Goal: {profile.strategy.primary_goal[:50]}...")
    
    print("\n" + "=" * 80)
    print("✨ All profiles loaded and ready for use!")
    print("=" * 80)
    
    # Test profile retrieval
    print("\n🔍 Testing profile retrieval...")
    test_profile = RelationshipProfiles.get_profile("dating_interested")
    if test_profile:
        print(f"✅ Successfully retrieved: {test_profile.get_display_name()}")
        print(f"   Primary goal: {test_profile.strategy.primary_goal}")
        print(f"   Critical warnings: {len(test_profile.red_flags.critical_warnings)}")
        print(f"   Response timing: {test_profile.timing.get_range_minutes()} minutes")
    
    # Test search
    print("\n🔎 Testing search functionality...")
    results = RelationshipProfiles.search_profiles("romantic")
    print(f"✅ Found {len(results)} profiles matching 'romantic'")
    
    print("\n✅ All tests passed! System ready for production.")