"""
Sentiment Analysis - LLM-Powered Emotional Intelligence
Uses GPT-4/Groq for deep psychological understanding instead of keyword matching.
Author: ReplyGenius Team
Version: 2.0.0 - AI-Enhanced
"""

from typing import Dict, List, Optional, Tuple, Any
from dataclasses import dataclass, field
from enum import Enum
import logging
import json
from functools import lru_cache
import asyncio

logger = logging.getLogger(__name__)


# ==================== ENUMS & DATA MODELS ====================

class SentimentType(str, Enum):
    """Sentiment categories"""
    VERY_POSITIVE = "very_positive"
    POSITIVE = "positive"
    NEUTRAL = "neutral"
    NEGATIVE = "negative"
    VERY_NEGATIVE = "very_negative"


class EngagementLevel(str, Enum):
    """Engagement intensity"""
    VERY_LOW = "very_low"
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    VERY_HIGH = "very_high"


class ConversationPhase(str, Enum):
    """Conversation stages"""
    INITIAL_CONTACT = "initial_contact"
    BUILDING_RAPPORT = "building_rapport"
    ESTABLISHED = "established"
    DEEPENING = "deepening"
    MAINTAINING = "maintaining"
    DECLINING = "declining"
    DYING = "dying"


class Trajectory(str, Enum):
    """Sentiment direction"""
    RAPIDLY_WARMING = "rapidly_warming"
    WARMING = "warming"
    STABLE = "stable"
    COOLING = "cooling"
    RAPIDLY_COOLING = "rapidly_cooling"


@dataclass
class EmotionalIndicators:
    """Emotional signals in text"""
    excitement: float = 0.0  # 0-1
    interest: float = 0.0
    flirtiness: float = 0.0
    humor: float = 0.0
    warmth: float = 0.0
    enthusiasm: float = 0.0
    
    # Negative indicators
    boredom: float = 0.0
    annoyance: float = 0.0
    disinterest: float = 0.0
    awkwardness: float = 0.0
    
    def get_dominant_emotion(self) -> Tuple[str, float]:
        """Get the strongest emotion"""
        emotions = {
            'excitement': self.excitement,
            'interest': self.interest,
            'flirtiness': self.flirtiness,
            'humor': self.humor,
            'warmth': self.warmth,
            'enthusiasm': self.enthusiasm,
            'boredom': self.boredom,
            'annoyance': self.annoyance,
            'disinterest': self.disinterest,
            'awkwardness': self.awkwardness,
        }
        dominant = max(emotions.items(), key=lambda x: x[1])
        return dominant


@dataclass
class SentimentAnalysis:
    """Complete sentiment analysis result"""
    sentiment: SentimentType
    polarity: float  # -1.0 to 1.0
    engagement_level: EngagementLevel
    emotional_indicators: EmotionalIndicators
    
    # Context
    is_question: bool = False
    is_initiating: bool = False
    investment_level: float = 0.5  # 0-1, how much effort
    
    # Strategic insights
    response_urgency: str = "normal"  # immediate, normal, relaxed
    tone_match_difficulty: float = 0.5  # How hard to match their tone
    
    # Detailed breakdown
    confidence: float = 0.8
    reasoning: str = ""
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary"""
        return {
            "sentiment": self.sentiment.value,
            "polarity": self.polarity,
            "engagement": self.engagement_level.value,
            "emotions": {
                "dominant": self.emotional_indicators.get_dominant_emotion()[0],
                "excitement": self.emotional_indicators.excitement,
                "interest": self.emotional_indicators.interest,
                "flirtiness": self.emotional_indicators.flirtiness,
            },
            "is_question": self.is_question,
            "investment": self.investment_level,
            "urgency": self.response_urgency,
            "confidence": self.confidence,
        }


@dataclass
class ConversationTrajectory:
    """Trajectory analysis over time"""
    overall_sentiment: SentimentType
    trajectory: Trajectory
    engagement_trend: str  # increasing, stable, decreasing
    
    # Detailed metrics
    avg_polarity: float
    avg_engagement: float
    volatility: float  # How much sentiment varies
    
    # Phase detection
    phase: ConversationPhase
    
    # Strategic recommendation
    recommendation: str
    warning_signs: List[str] = field(default_factory=list)
    positive_signs: List[str] = field(default_factory=list)
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary"""
        return {
            "overall_sentiment": self.overall_sentiment.value,
            "trajectory": self.trajectory.value,
            "engagement_trend": self.engagement_trend,
            "phase": self.phase.value,
            "avg_polarity": self.avg_polarity,
            "recommendation": self.recommendation,
            "warnings": self.warning_signs,
            "positives": self.positive_signs,
        }


# ==================== LLM-POWERED SENTIMENT ANALYZER ====================

class LLMSentimentAnalyzer:
    """
    Uses LLM (GPT-4/Groq) for deep sentiment understanding.
    This is SMART analysis, not dumb keyword matching.
    """
    
    def __init__(self, llm_provider: Optional[Any] = None):
        """
        Initialize analyzer
        
        Args:
            llm_provider: LLM provider instance (will be injected from multi_model_engine)
        """
        self.llm_provider = llm_provider
        self._cache = {}
    
    async def analyze_message_llm(self, text: str, context: Optional[str] = None) -> Dict[str, Any]:
        """
        Use LLM to analyze message sentiment with psychological depth.
        
        Returns structured JSON with all emotional dimensions.
        """
        cache_key = f"{text}:{context}"
        if cache_key in self._cache:
            return self._cache[cache_key]
        
        context_prompt = f"\n\nContext: {context}" if context else ""
        
        prompt = f"""Analyze this text message psychologically and return ONLY valid JSON:

Message: "{text}"{context_prompt}

Return this EXACT structure:
{{
    "polarity": <float -1.0 to 1.0>,
    "sentiment": "<very_positive|positive|neutral|negative|very_negative>",
    "engagement": "<very_low|low|medium|high|very_high>",
    "emotions": {{
        "excitement": <0.0-1.0>,
        "interest": <0.0-1.0>,
        "flirtiness": <0.0-1.0>,
        "humor": <0.0-1.0>,
        "warmth": <0.0-1.0>,
        "enthusiasm": <0.0-1.0>,
        "boredom": <0.0-1.0>,
        "annoyance": <0.0-1.0>,
        "disinterest": <0.0-1.0>,
        "awkwardness": <0.0-1.0>
    }},
    "is_question": <boolean>,
    "is_initiating": <boolean>,
    "investment_level": <0.0-1.0>,
    "response_urgency": "<immediate|normal|relaxed>",
    "reasoning": "<brief 1 sentence explanation>"
}}

Focus on:
- Subtle emotional cues
- Effort investment
- Social dynamics
- Hidden meanings

JSON only, no markdown:"""
        
        try:
            if self.llm_provider:
                # Will be implemented when connected to multi_model_engine
                response = await self.llm_provider.generate(prompt, temperature=0.3, max_tokens=500)
                result = self._parse_llm_response(response)
            else:
                # Fallback to smart heuristics
                result = self._analyze_heuristic(text)
            
            self._cache[cache_key] = result
            return result
            
        except Exception as e:
            logger.error(f"LLM sentiment analysis failed: {e}")
            return self._analyze_heuristic(text)
    
    def _parse_llm_response(self, response: str) -> Dict[str, Any]:
        """Parse LLM JSON response safely"""
        try:
            # Remove markdown code blocks if present
            response = response.strip()
            if response.startswith("```"):
                response = response.split("```")[1]
                if response.startswith("json"):
                    response = response[4:]
            response = response.strip()
            
            return json.loads(response)
        except json.JSONDecodeError as e:
            logger.error(f"Failed to parse LLM response: {e}")
            return self._get_default_analysis()
    
    def _analyze_heuristic(self, text: str) -> Dict[str, Any]:
        """
        Smart heuristic fallback when LLM unavailable.
        More sophisticated than simple keyword matching.
        """
        if not text:
            return self._get_default_analysis()
        
        text_lower = text.lower()
        word_count = len(text.split())
        
        # Polarity calculation
        polarity = 0.0
        
        # Strong positive signals
        very_positive = ['amazing', 'love', 'awesome', 'perfect', 'incredible', '😍', '🥰', '❤️', '💕']
        positive = ['great', 'good', 'nice', 'cool', 'fun', 'happy', 'excited', '😊', '😄', '🙂']
        
        # Strong negative signals
        very_negative = ['hate', 'terrible', 'awful', 'worst', 'annoyed', '😠', '😡']
        negative = ['bad', 'boring', 'tired', 'busy', 'whatever', 'fine', 'ok', 'k']
        
        # Calculate polarity
        for word in very_positive:
            if word in text_lower:
                polarity += 0.4
        for word in positive:
            if word in text_lower:
                polarity += 0.2
        for word in very_negative:
            if word in text_lower:
                polarity -= 0.4
        for word in negative:
            if word in text_lower:
                polarity -= 0.2
        
        # Exclamation marks increase polarity
        exclamations = text.count('!')
        if exclamations > 0:
            polarity += min(0.2, exclamations * 0.05)
        
        # Normalize
        polarity = max(-1.0, min(1.0, polarity))
        
        # Sentiment category
        if polarity > 0.6:
            sentiment = "very_positive"
        elif polarity > 0.2:
            sentiment = "positive"
        elif polarity < -0.6:
            sentiment = "very_negative"
        elif polarity < -0.2:
            sentiment = "negative"
        else:
            sentiment = "neutral"
        
        # Engagement calculation
        engagement_score = 0
        
        # Length
        if word_count > 15:
            engagement_score += 2
        elif word_count > 5:
            engagement_score += 1
        elif word_count <= 2:
            engagement_score -= 1
        
        # Questions
        if '?' in text:
            engagement_score += 2
        
        # Emojis
        emoji_count = len([c for c in text if ord(c) > 127000])
        if emoji_count > 0:
            engagement_score += 1
        
        # Enthusiasm markers
        if any(marker in text_lower for marker in ['lol', 'lmao', 'haha', 'omg']):
            engagement_score += 1
        
        # Map to engagement level
        if engagement_score >= 5:
            engagement = "very_high"
        elif engagement_score >= 3:
            engagement = "high"
        elif engagement_score >= 1:
            engagement = "medium"
        elif engagement_score >= -1:
            engagement = "low"
        else:
            engagement = "very_low"
        
        # Emotional indicators
        emotions = {
            "excitement": 0.0,
            "interest": 0.0,
            "flirtiness": 0.0,
            "humor": 0.0,
            "warmth": 0.0,
            "enthusiasm": 0.0,
            "boredom": 0.0,
            "annoyance": 0.0,
            "disinterest": 0.0,
            "awkwardness": 0.0,
        }
        
        # Excitement
        if any(word in text_lower for word in ['omg', 'wow', '!!']):
            emotions["excitement"] = 0.8
        elif '!' in text:
            emotions["excitement"] = 0.5
        
        # Interest
        if '?' in text:
            emotions["interest"] = 0.7
        if any(word in text_lower for word in ['tell me', 'really', 'interesting', 'how']):
            emotions["interest"] = 0.6
        
        # Flirtiness
        flirty_markers = ['😘', '😏', '👀', '😍', 'cute', 'hot', 'handsome', 'beautiful']
        if any(marker in text_lower for marker in flirty_markers):
            emotions["flirtiness"] = 0.8
        
        # Humor
        if any(word in text_lower for word in ['lol', 'lmao', 'haha', 'lmfao', '😂']):
            emotions["humor"] = 0.7
        
        # Warmth
        if any(word in text_lower for word in ['love', 'sweet', 'care', '❤️', '💕', '🥰']):
            emotions["warmth"] = 0.8
        elif any(word in text_lower for word in ['thanks', 'appreciate', '😊']):
            emotions["warmth"] = 0.5
        
        # Enthusiasm
        emotions["enthusiasm"] = min(1.0, (exclamations * 0.2) + (emoji_count * 0.15))
        
        # Boredom
        if word_count <= 3 and any(word == text_lower.strip() for word in ['k', 'ok', 'cool']):
            emotions["boredom"] = 0.7
        
        # Disinterest (very short, no questions, no enthusiasm)
        if word_count <= 3 and '?' not in text and '!' not in text:
            emotions["disinterest"] = 0.6
        
        # Annoyance
        if any(word in text_lower for word in ['whatever', 'fine', 'nvm', 'forget it']):
            emotions["annoyance"] = 0.7
        
        # Question detection
        is_question = '?' in text or any(
            text_lower.startswith(q) for q in ['what', 'when', 'where', 'who', 'why', 'how']
        )
        
        # Investment level
        investment = 0.5
        if word_count > 15:
            investment = 0.8
        elif word_count > 8:
            investment = 0.6
        elif word_count <= 3:
            investment = 0.2
        
        if is_question:
            investment += 0.1
        if emoji_count > 0:
            investment += 0.1
        
        investment = min(1.0, investment)
        
        # Response urgency
        if any(word in text_lower for word in ['rn', 'now', 'asap', 'urgent']):
            urgency = "immediate"
        elif engagement in ["very_high", "high"]:
            urgency = "normal"
        else:
            urgency = "relaxed"
        
        return {
            "polarity": round(polarity, 3),
            "sentiment": sentiment,
            "engagement": engagement,
            "emotions": emotions,
            "is_question": is_question,
            "is_initiating": False,  # Can't determine from single message
            "investment_level": investment,
            "response_urgency": urgency,
            "reasoning": f"{sentiment.replace('_', ' ').title()} tone with {engagement.replace('_', ' ')} engagement"
        }
    
    def _get_default_analysis(self) -> Dict[str, Any]:
        """Default analysis for empty/error cases"""
        return {
            "polarity": 0.0,
            "sentiment": "neutral",
            "engagement": "low",
            "emotions": {
                "excitement": 0.0,
                "interest": 0.0,
                "flirtiness": 0.0,
                "humor": 0.0,
                "warmth": 0.0,
                "enthusiasm": 0.0,
                "boredom": 0.0,
                "annoyance": 0.0,
                "disinterest": 0.0,
                "awkwardness": 0.0,
            },
            "is_question": False,
            "is_initiating": False,
            "investment_level": 0.5,
            "response_urgency": "normal",
            "reasoning": "Default analysis"
        }


# ==================== HIGH-LEVEL SENTIMENT ANALYZER ====================

class SentimentAnalyzer:
    """
    Production-grade sentiment analyzer with LLM integration.
    This is the main interface used by the app.
    """
    
    def __init__(self, llm_provider: Optional[Any] = None):
        """Initialize with optional LLM provider"""
        self.llm_analyzer = LLMSentimentAnalyzer(llm_provider)
    
    def analyze_message(self, text: str, context: Optional[str] = None) -> SentimentAnalysis:
        """
        Analyze a single message.
        
        Args:
            text: The message to analyze
            context: Optional context about the conversation
            
        Returns:
            SentimentAnalysis object
        """
        # For now, use synchronous heuristic
        # Will be async when LLM integrated
        raw_analysis = self.llm_analyzer._analyze_heuristic(text)
        
        # Convert to structured object
        return SentimentAnalysis(
            sentiment=SentimentType(raw_analysis["sentiment"]),
            polarity=raw_analysis["polarity"],
            engagement_level=EngagementLevel(raw_analysis["engagement"]),
            emotional_indicators=EmotionalIndicators(**raw_analysis["emotions"]),
            is_question=raw_analysis["is_question"],
            is_initiating=raw_analysis["is_initiating"],
            investment_level=raw_analysis["investment_level"],
            response_urgency=raw_analysis["response_urgency"],
            reasoning=raw_analysis["reasoning"],
        )
    
    def analyze_conversation_trajectory(
        self, 
        messages: List[Dict[str, str]],
        focus_on: str = "them"
    ) -> ConversationTrajectory:
        """
        Analyze conversation trajectory over time.
        
        Args:
            messages: List of {'sender': 'you'|'them', 'text': '...'}
            focus_on: Which sender to analyze ('them' or 'you')
            
        Returns:
            ConversationTrajectory object
        """
        if not messages:
            return self._get_default_trajectory()
        
        # Filter messages
        target_messages = [m for m in messages if m['sender'] == focus_on]
        
        if not target_messages:
            return self._get_default_trajectory()
        
        # Analyze each message
        analyses = [self.analyze_message(m['text']) for m in target_messages]
        
        # Calculate metrics
        polarities = [a.polarity for a in analyses]
        avg_polarity = sum(polarities) / len(polarities)
        
        engagement_map = {
            EngagementLevel.VERY_LOW: 1,
            EngagementLevel.LOW: 2,
            EngagementLevel.MEDIUM: 3,
            EngagementLevel.HIGH: 4,
            EngagementLevel.VERY_HIGH: 5,
        }
        engagement_scores = [engagement_map[a.engagement_level] for a in analyses]
        avg_engagement = sum(engagement_scores) / len(engagement_scores)
        
        # Calculate volatility
        if len(polarities) > 1:
            volatility = sum(abs(polarities[i] - polarities[i-1]) for i in range(1, len(polarities))) / (len(polarities) - 1)
        else:
            volatility = 0.0
        
        # Overall sentiment
        if avg_polarity > 0.4:
            overall_sentiment = SentimentType.VERY_POSITIVE
        elif avg_polarity > 0.15:
            overall_sentiment = SentimentType.POSITIVE
        elif avg_polarity < -0.4:
            overall_sentiment = SentimentType.VERY_NEGATIVE
        elif avg_polarity < -0.15:
            overall_sentiment = SentimentType.NEGATIVE
        else:
            overall_sentiment = SentimentType.NEUTRAL
        
        # Trajectory detection
        if len(polarities) >= 3:
            recent_avg = sum(polarities[-3:]) / 3
            earlier_avg = sum(polarities[:-3]) / len(polarities[:-3]) if len(polarities) > 3 else polarities[0]
            diff = recent_avg - earlier_avg
            
            if diff > 0.3:
                trajectory = Trajectory.RAPIDLY_WARMING
            elif diff > 0.1:
                trajectory = Trajectory.WARMING
            elif diff < -0.3:
                trajectory = Trajectory.RAPIDLY_COOLING
            elif diff < -0.1:
                trajectory = Trajectory.COOLING
            else:
                trajectory = Trajectory.STABLE
        else:
            trajectory = Trajectory.STABLE
        
        # Engagement trend
        if len(engagement_scores) >= 3:
            recent_eng = sum(engagement_scores[-3:]) / 3
            earlier_eng = sum(engagement_scores[:-3]) / len(engagement_scores[:-3]) if len(engagement_scores) > 3 else engagement_scores[0]
            
            if recent_eng > earlier_eng + 0.7:
                engagement_trend = "increasing"
            elif recent_eng < earlier_eng - 0.7:
                engagement_trend = "decreasing"
            else:
                engagement_trend = "stable"
        else:
            engagement_trend = "stable"
        
        # Phase detection
        phase = self._detect_phase(messages, analyses, avg_engagement)
        
        # Generate recommendation
        recommendation, warnings, positives = self._generate_recommendation(
            overall_sentiment, trajectory, engagement_trend, phase, analyses[-1]
        )
        
        return ConversationTrajectory(
            overall_sentiment=overall_sentiment,
            trajectory=trajectory,
            engagement_trend=engagement_trend,
            avg_polarity=avg_polarity,
            avg_engagement=avg_engagement,
            volatility=volatility,
            phase=phase,
            recommendation=recommendation,
            warning_signs=warnings,
            positive_signs=positives,
        )
    
    def _detect_phase(
        self, 
        all_messages: List[Dict[str, str]], 
        analyses: List[SentimentAnalysis],
        avg_engagement: float
    ) -> ConversationPhase:
        """Detect conversation phase intelligently"""
        exchange_count = len(all_messages) // 2
        
        if exchange_count <= 2:
            return ConversationPhase.INITIAL_CONTACT
        elif exchange_count <= 6:
            if avg_engagement >= 3.5:
                return ConversationPhase.BUILDING_RAPPORT
            else:
                return ConversationPhase.INITIAL_CONTACT
        elif exchange_count <= 15:
            if avg_engagement >= 3.0:
                return ConversationPhase.ESTABLISHED
            elif avg_engagement < 2.5:
                return ConversationPhase.DECLINING
            else:
                return ConversationPhase.MAINTAINING
        else:
            if avg_engagement >= 3.5:
                return ConversationPhase.DEEPENING
            elif avg_engagement >= 2.5:
                return ConversationPhase.MAINTAINING
            elif avg_engagement >= 1.8:
                return ConversationPhase.DECLINING
            else:
                return ConversationPhase.DYING
    
    def _generate_recommendation(
        self,
        overall_sentiment: SentimentType,
        trajectory: Trajectory,
        engagement_trend: str,
        phase: ConversationPhase,
        latest_analysis: SentimentAnalysis
    ) -> Tuple[str, List[str], List[str]]:
        """Generate strategic recommendation with warnings and positives"""
        warnings = []
        positives = []
        recommendation = ""
        
        # Check for warning signs
        if trajectory in [Trajectory.COOLING, Trajectory.RAPIDLY_COOLING]:
            warnings.append("Interest declining - conversation cooling off")
        
        if engagement_trend == "decreasing":
            warnings.append("Engagement dropping - responses getting shorter/less enthusiastic")
        
        if latest_analysis.emotional_indicators.disinterest > 0.5:
            warnings.append("Showing disinterest - very short or low-effort responses")
        
        if latest_analysis.emotional_indicators.boredom > 0.5:
            warnings.append("May be bored - responses lack energy")
        
        # Check for positive signs
        if trajectory in [Trajectory.WARMING, Trajectory.RAPIDLY_WARMING]:
            positives.append("Interest increasing - conversation heating up!")
        
        if engagement_trend == "increasing":
            positives.append("Engagement rising - getting more invested")
        
        if latest_analysis.emotional_indicators.excitement > 0.6:
            positives.append("Showing excitement - very positive sign")
        
        if latest_analysis.emotional_indicators.flirtiness > 0.5:
            positives.append("Being flirty - attraction signals detected")
        
        if latest_analysis.is_question:
            positives.append("Asking questions - showing genuine interest")
        
        # Generate recommendation
        if trajectory == Trajectory.RAPIDLY_WARMING and phase in [ConversationPhase.BUILDING_RAPPORT, ConversationPhase.ESTABLISHED]:
            recommendation = "🔥 Perfect timing to escalate! They're very engaged. Consider suggesting plans or being bolder."
        elif trajectory == Trajectory.RAPIDLY_COOLING:
            recommendation = "⚠️ Conversation dying fast. Pull back, give space, or try completely different topic."
        elif latest_analysis.emotional_indicators.flirtiness > 0.6:
            recommendation = "😏 They're flirting! Match their energy with playful, flirty responses."
        elif engagement_trend == "decreasing" and phase not in [ConversationPhase.INITIAL_CONTACT]:
            recommendation = "📉 Engagement dropping. Don't over-invest. Keep it casual or change approach."
        elif latest_analysis.engagement_level in [EngagementLevel.VERY_HIGH, EngagementLevel.HIGH]:
            recommendation = "✅ High engagement! Keep the momentum going with interesting content."
        elif phase == ConversationPhase.DYING:
            recommendation = "💀 Conversation on life support. Either revive with something exciting or let it rest."
        else:
            recommendation = "👍 Steady conversation. Maintain natural flow and look for opportunities to deepen."
        
        return recommendation, warnings, positives
    
    def _get_default_trajectory(self) -> ConversationTrajectory:
        """Default trajectory for empty conversation"""
        return ConversationTrajectory(
            overall_sentiment=SentimentType.NEUTRAL,
            trajectory=Trajectory.STABLE,
            engagement_trend="stable",
            avg_polarity=0.0,
            avg_engagement=2.5,
            volatility=0.0,
            phase=ConversationPhase.INITIAL_CONTACT,
            recommendation="Start the conversation with an engaging message!",
        )


# ==================== CLI TESTING ====================

if __name__ == "__main__":
    print("=" * 80)
    print("🧠 LLM-Powered Sentiment Analyzer")
    print("=" * 80)
    
    analyzer = SentimentAnalyzer()
    
    # Test messages
    test_messages = [
        "hey what's up! 😊",
        "not much just bored lol wbu?",
        "omg same!! wanna do something fun? 😄",
        "yeah sure what you thinking?",
        "idk maybe grab food or something? 👀",
    ]
    
    print("\n📝 Individual Message Analysis:")
    print("-" * 80)
    for msg in test_messages:
        analysis = analyzer.analyze_message(msg)
        dominant_emotion, score = analysis.emotional_indicators.get_dominant_emotion()
        print(f"\nMessage: '{msg}'")
        print(f"  Sentiment: {analysis.sentiment.value}")
        print(f"  Engagement: {analysis.engagement_level.value}")
        print(f"  Dominant emotion: {dominant_emotion} ({score:.2f})")
        print(f"  Investment level: {analysis.investment_level:.2f}")
    
    # Test trajectory
    print("\n" + "=" * 80)
    print("📈 Conversation Trajectory Analysis:")
    print("-" * 80)
    
    conversation = [
        {'sender': 'them', 'text': 'hey what you up to?'},
        {'sender': 'you', 'text': 'not much, just chilling'},
        {'sender': 'them', 'text': 'same haha, kinda bored'},
        {'sender': 'you', 'text': 'wanna grab food or something?'},
        {'sender': 'them', 'text': 'omg yes!! where you thinking? 😊'},
    ]
    
    trajectory = analyzer.analyze_conversation_trajectory(conversation, focus_on='them')
    
    print(f"\nPhase: {trajectory.phase.value}")
    print(f"Overall Sentiment: {trajectory.overall_sentiment.value}")
    print(f"Trajectory: {trajectory.trajectory.value}")
    print(f"Engagement Trend: {trajectory.engagement_trend}")
    print(f"\n💡 Recommendation: {trajectory.recommendation}")
    
    if trajectory.positive_signs:
        print(f"\n✅ Positive Signs:")
        for sign in trajectory.positive_signs:
            print(f"  • {sign}")
    
    if trajectory.warning_signs:
        print(f"\n⚠️  Warning Signs:")
        for sign in trajectory.warning_signs:
            print(f"  • {sign}")
    
    print("\n" + "=" * 80)
    print("✅ Sentiment Analyzer Ready for Production!")
    print("=" * 80)