"""
Conversation Analyzer - AI-Powered Intelligence Core
The brain of ReplyGenius that orchestrates all analysis and generates deep insights.
Uses LLM for context understanding that regex/keywords could never achieve.
Author: ReplyGenius Team
Version: 2.0.0 - AI-Enhanced
"""

import sys
from pathlib import Path
from typing import Dict, List, Optional, Any, Tuple
from dataclasses import dataclass, asdict
import logging
import json

# Add project root to path
sys.path.append(str(Path(__file__).parent.parent))

from utils.text_processing import TextProcessor, TextStyle
from utils.sentiment_analyzer import SentimentAnalyzer, ConversationTrajectory, SentimentAnalysis
from config.relationship_profiles import RelationshipProfiles, RelationshipProfile

logger = logging.getLogger(__name__)


# ==================== DATA MODELS ====================

@dataclass
class ConversationContext:
    """Rich conversation context"""
    relationship_type: str
    relationship_profile: RelationshipProfile
    user_gender: str
    their_gender: str
    
    # Conversation metadata
    total_messages: int
    their_message_count: int
    your_message_count: int
    conversation_age_hours: Optional[float] = None
    relationship_description: str = ""  # NEW: User's custom description (optional, so at end)
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary"""
        return {
            "relationship": self.relationship_type,
            "relationship_description": self.relationship_description,
            "user_gender": self.user_gender,
            "their_gender": self.their_gender,
            "total_messages": self.total_messages,
            "their_messages": self.their_message_count,
            "your_messages": self.your_message_count,
        }


@dataclass
class EffortRecommendation:
    """Effort investment recommendation"""
    their_effort_score: float
    target_effort_score: float
    length_category: str  # short, medium, long
    word_target_range: Tuple[int, int]
    reasoning: str
    current_effort_ratio: float
    should_increase_investment: bool
    should_decrease_investment: bool
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary"""
        return {
            "their_effort": round(self.their_effort_score, 1),
            "target_effort": round(self.target_effort_score, 1),
            "length": self.length_category,
            "words": f"{self.word_target_range[0]}-{self.word_target_range[1]}",
            "reasoning": self.reasoning,
            "ratio": round(self.current_effort_ratio, 2),
            "adjust": "increase" if self.should_increase_investment else "decrease" if self.should_decrease_investment else "maintain",
        }


@dataclass
class StrategyRecommendation:
    """Strategic reply guidance"""
    tone: str  # very_casual, casual, balanced, semi_formal, formal
    boldness_level: float  # 0.0-1.0
    include_question: bool
    inject_humor: bool
    show_vulnerability: bool
    create_callback: bool  # Reference something from earlier
    
    # Advanced strategies
    use_push_pull: bool  # Push-pull dynamic for attraction
    create_intrigue: bool  # Leave them wanting more
    establish_frame: bool  # Set conversational frame
    
    reasoning: List[str]
    warnings: List[str]
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary"""
        return {
            "tone": self.tone,
            "boldness": self.boldness_level,
            "question": self.include_question,
            "humor": self.inject_humor,
            "vulnerability": self.show_vulnerability,
            "callback": self.create_callback,
            "push_pull": self.use_push_pull,
            "intrigue": self.create_intrigue,
            "reasoning": self.reasoning,
            "warnings": self.warnings,
        }


@dataclass
class ConversationAnalysis:
    """Complete conversation analysis result"""
    # Context
    context: ConversationContext
    
    # Their profile
    their_style: TextStyle
    their_latest_message: str
    latest_message_analysis: SentimentAnalysis
    
    # Trajectory
    trajectory: ConversationTrajectory
    
    # Recommendations
    effort_recommendation: EffortRecommendation
    strategy: StrategyRecommendation
    
    # Key insights
    key_insights: List[str]
    critical_warnings: List[str]
    positive_signals: List[str]
    
    # Topics and callbacks
    detected_topics: List[str]
    callback_opportunities: List[str]
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for serialization"""
        return {
            "context": self.context.to_dict(),
            "their_style": self.their_style.to_dict(),
            "latest_message": self.their_latest_message,
            "trajectory": self.trajectory.to_dict(),
            "effort": self.effort_recommendation.to_dict(),
            "strategy": self.strategy.to_dict(),
            "insights": self.key_insights,
            "warnings": self.critical_warnings,
            "positives": self.positive_signals,
            "topics": self.detected_topics,
            "callbacks": self.callback_opportunities,
        }
    
    def get_summary(self) -> str:
        """Generate human-readable summary"""
        parts = [
            f"Phase: {self.trajectory.phase.value}",
            f"Trajectory: {self.trajectory.trajectory.value}",
            f"Engagement: {self.latest_message_analysis.engagement_level.value}",
            f"Sentiment: {self.latest_message_analysis.sentiment.value}",
        ]
        return " | ".join(parts)


# ==================== LLM-ENHANCED ANALYZER ====================

class LLMConversationEnhancer:
    """
    Uses LLM to extract insights that traditional analysis can't detect:
    - Subtle emotional cues
    - Topic extraction
    - Callback opportunities
    - Social dynamics
    - Hidden meanings
    """
    
    def __init__(self, llm_provider: Optional[Any] = None):
        """Initialize with optional LLM provider"""
        self.llm_provider = llm_provider
    
    async def extract_conversation_insights(
        self,
        messages: List[Dict[str, str]],
        relationship_type: str
    ) -> Dict[str, Any]:
        """
        Use LLM to extract deep insights from conversation.
        Returns topics, callbacks, dynamics, warnings.
        """
        if not self.llm_provider:
            return self._extract_insights_heuristic(messages)
        
        # Format conversation for LLM
        conversation_text = "\n".join([
            f"{'Them' if m['sender'] == 'them' else 'You'}: {m['text']}"
            for m in messages[-10:]  # Last 10 messages for context
        ])
        
        prompt = f"""Analyze this text conversation and return ONLY valid JSON:

Relationship: {relationship_type}
Conversation:
{conversation_text}

Return this EXACT structure:
{{
    "topics_discussed": ["topic1", "topic2", "topic3"],
    "callback_opportunities": ["thing they mentioned you can reference", "shared interest to bring up"],
    "social_dynamics": {{
        "power_balance": "<they_leading|balanced|you_leading>",
        "attraction_indicators": ["indicator1", "indicator2"],
        "tension_level": <0.0-1.0>
    }},
    "strategic_insights": ["insight1", "insight2"],
    "warnings": ["warning if any"],
    "hidden_meanings": ["subtext they're communicating"]
}}

JSON only, no markdown:"""
        
        try:
            # Will be implemented when LLM integrated
            response = await self.llm_provider.generate(prompt, temperature=0.3)
            return self._parse_llm_insights(response)
        except Exception as e:
            logger.error(f"LLM insight extraction failed: {e}")
            return self._extract_insights_heuristic(messages)
    
    def _parse_llm_insights(self, response: str) -> Dict[str, Any]:
        """Parse LLM JSON response"""
        try:
            response = response.strip()
            if response.startswith("```"):
                response = response.split("```")[1]
                if response.startswith("json"):
                    response = response[4:]
            response = response.strip()
            return json.loads(response)
        except json.JSONDecodeError:
            logger.error("Failed to parse LLM insights")
            return self._get_default_insights()
    
    def _extract_insights_heuristic(self, messages: List[Dict[str, str]]) -> Dict[str, Any]:
        """Fallback heuristic extraction"""
        their_messages = [m['text'] for m in messages if m['sender'] == 'them']
        all_text = ' '.join(their_messages)
        
        # Extract topics (simple)
        topics = self._extract_topics_simple(all_text)
        
        # Find callback opportunities
        callbacks = self._find_callbacks(their_messages)
        
        return {
            "topics_discussed": topics,
            "callback_opportunities": callbacks,
            "social_dynamics": {
                "power_balance": "balanced",
                "attraction_indicators": [],
                "tension_level": 0.5,
            },
            "strategic_insights": [],
            "warnings": [],
            "hidden_meanings": [],
        }
    
    def _extract_topics_simple(self, text: str) -> List[str]:
        """Simple topic extraction"""
        text_lower = text.lower()
        
        topic_keywords = {
            "food": ["food", "eat", "restaurant", "lunch", "dinner", "hungry"],
            "movies": ["movie", "film", "watch", "netflix", "show"],
            "work": ["work", "job", "office", "boss", "meeting"],
            "weekend": ["weekend", "saturday", "sunday"],
            "gym": ["gym", "workout", "exercise", "fitness"],
            "music": ["music", "song", "concert", "band"],
            "travel": ["travel", "trip", "vacation", "visit"],
            "gaming": ["game", "gaming", "play", "xbox", "ps5"],
        }
        
        detected = []
        for topic, keywords in topic_keywords.items():
            if any(kw in text_lower for kw in keywords):
                detected.append(topic)
        
        return detected[:5]  # Max 5 topics
    
    def _find_callbacks(self, messages: List[str]) -> List[str]:
        """Find things they mentioned that can be referenced"""
        callbacks = []
        
        for msg in messages[-5:]:  # Last 5 messages
            # Look for specific mentions
            if "i" in msg.lower() or "my" in msg.lower():
                # They mentioned something about themselves
                callbacks.append(f"Reference: \"{msg[:50]}...\"")
        
        return callbacks[:3]  # Max 3 callbacks
    
    def _get_default_insights(self) -> Dict[str, Any]:
        """Default insights structure"""
        return {
            "topics_discussed": [],
            "callback_opportunities": [],
            "social_dynamics": {
                "power_balance": "balanced",
                "attraction_indicators": [],
                "tension_level": 0.5,
            },
            "strategic_insights": [],
            "warnings": [],
            "hidden_meanings": [],
        }


# ==================== MAIN CONVERSATION ANALYZER ====================

class ConversationAnalyzer:
    """
    Production-grade conversation analyzer.
    Orchestrates all analysis components with AI-level intelligence.
    """
    
    def __init__(self, llm_provider: Optional[Any] = None):
        """
        Initialize analyzer with all components.
        
        Args:
            llm_provider: Optional LLM provider for enhanced analysis
        """
        self.text_processor = TextProcessor(use_ai=True)
        self.sentiment_analyzer = SentimentAnalyzer(llm_provider=llm_provider)
        self.llm_enhancer = LLMConversationEnhancer(llm_provider=llm_provider)
        
        logger.info("ConversationAnalyzer initialized")
    
    def analyze_full_conversation(
        self,
        their_latest_message: str,
        conversation_history: str = "",
        relationship_type: str = "casual_friend",
        user_gender: str = "male",
        their_gender: str = "female",
        relationship_description: str = "",
    ) -> ConversationAnalysis:
        """
        Complete conversation analysis with AI-level intelligence.
        
        Args:
            their_latest_message: The message to respond to
            conversation_history: Previous messages
            relationship_type: Type of relationship
            user_gender: User's gender
            their_gender: Their gender
            relationship_description: Custom description of the person and context
            
        Returns:
            ConversationAnalysis object with comprehensive insights
        """
        logger.info(f"Analyzing conversation: {relationship_type}")
        
        # 1. Parse conversation
        parsed_messages = self._parse_and_prepare_messages(
            conversation_history,
            their_latest_message
        )
        
        # 2. Get relationship profile
        profile = RelationshipProfiles.get_profile(relationship_type)
        if not profile:
            logger.warning(f"Profile not found: {relationship_type}, using default")
            profile = RelationshipProfiles.get_profile("casual_friend")
        
        # 3. Build context
        context = self._build_context(
            parsed_messages,
            profile,
            user_gender,
            their_gender,
            relationship_description
        )
        
        # 4. Analyze their style
        their_messages = [m['text'] for m in parsed_messages if m['sender'] == 'them']
        their_style = self.text_processor.analyze_texting_style(their_messages)
        
        # 5. Analyze latest message
        latest_analysis = self.sentiment_analyzer.analyze_message(their_latest_message)
        
        # 6. Analyze trajectory
        trajectory = self.sentiment_analyzer.analyze_conversation_trajectory(
            parsed_messages,
            focus_on='them'
        )
        
        # 7. Calculate effort recommendation
        effort_rec = self._calculate_effort_recommendation(
            their_latest_message,
            parsed_messages,
            profile,
            their_style
        )
        
        # 8. Generate strategy
        strategy = self._generate_strategy(
            latest_analysis,
            trajectory,
            profile,
            their_style,
            effort_rec
        )
        
        # 9. Extract topics and callbacks (will use LLM when available)
        topics = self.llm_enhancer._extract_topics_simple(' '.join(their_messages))
        callbacks = self.llm_enhancer._find_callbacks(their_messages)
        
        # 10. Generate insights
        insights, warnings, positives = self._generate_insights(
            latest_analysis,
            trajectory,
            their_style,
            effort_rec,
            strategy
        )
        
        # 11. Compile final analysis
        analysis = ConversationAnalysis(
            context=context,
            their_style=their_style,
            their_latest_message=their_latest_message,
            latest_message_analysis=latest_analysis,
            trajectory=trajectory,
            effort_recommendation=effort_rec,
            strategy=strategy,
            key_insights=insights,
            critical_warnings=warnings,
            positive_signals=positives,
            detected_topics=topics,
            callback_opportunities=callbacks,
        )
        
        logger.info(f"Analysis complete: {analysis.get_summary()}")
        return analysis
    
    def _parse_and_prepare_messages(
        self,
        history: str,
        latest: str
    ) -> List[Dict[str, str]]:
        """Parse and prepare messages for analysis"""
        if history:
            parsed = self.text_processor.parse_conversation(history)
        else:
            parsed = []
        
        # Add latest message
        parsed.append({
            'sender': 'them',
            'text': latest
        })
        
        return parsed
    
    def _build_context(
        self,
        messages: List[Dict[str, str]],
        profile: RelationshipProfile,
        user_gender: str,
        their_gender: str,
        relationship_description: str = ""
    ) -> ConversationContext:
        """Build conversation context"""
        their_count = sum(1 for m in messages if m['sender'] == 'them')
        your_count = sum(1 for m in messages if m['sender'] == 'you')
        
        return ConversationContext(
            relationship_type=profile.id,
            relationship_profile=profile,
            user_gender=user_gender,
            their_gender=their_gender,
            relationship_description=relationship_description,
            total_messages=len(messages),
            their_message_count=their_count,
            your_message_count=your_count,
        )
    
    def _calculate_effort_recommendation(
        self,
        latest_message: str,
        all_messages: List[Dict[str, str]],
        profile: RelationshipProfile,
        their_style: TextStyle
    ) -> EffortRecommendation:
        """
        Calculate optimal effort investment using psychology principles.
        Key: Never over-invest vs their effort level.
        """
        # Calculate their effort on latest message
        latest_analysis = self.text_processor.analyze_single_message(latest_message)
        their_effort = latest_analysis['effort_score']
        
        # Calculate historical effort ratio
        your_messages = [m for m in all_messages if m['sender'] == 'you']
        their_messages = [m for m in all_messages if m['sender'] == 'them']
        
        if your_messages and their_messages:
            your_total_effort = sum(
                self.text_processor.analyze_single_message(m['text'])['effort_score']
                for m in your_messages
            )
            their_total_effort = sum(
                self.text_processor.analyze_single_message(m['text'])['effort_score']
                for m in their_messages
            )
            effort_ratio = your_total_effort / their_total_effort if their_total_effort > 0 else 1.0
        else:
            effort_ratio = 1.0
        
        # Determine target effort
        max_ratio = profile.behavior.max_effort_ratio
        min_ratio = profile.behavior.min_effort_ratio
        
        # Strategic effort calculation
        if effort_ratio > max_ratio:
            # Over-investing - pull back significantly
            target_effort = their_effort * 0.85
            reasoning = f"You're over-investing ({effort_ratio:.2f}x) - pull back to maintain attraction"
            should_decrease = True
            should_increase = False
        elif effort_ratio < min_ratio:
            # Under-investing - match them better
            target_effort = their_effort * 1.1
            reasoning = f"You're under-investing ({effort_ratio:.2f}x) - match their energy better"
            should_decrease = False
            should_increase = True
        else:
            # Good balance - maintain
            target_effort = their_effort * 1.0
            reasoning = f"Good effort balance ({effort_ratio:.2f}x) - maintain current level"
            should_decrease = False
            should_increase = False
        
        # Ensure we don't exceed max ratio
        target_effort = min(target_effort, their_effort * max_ratio)
        target_effort = max(target_effort, their_effort * min_ratio)
        
        # Determine length category and word targets
        if target_effort < 3:
            length = "short"
            words = (3, 8)
        elif target_effort < 6:
            length = "medium"
            words = (8, 20)
        else:
            length = "long"
            words = (20, 40)
        
        return EffortRecommendation(
            their_effort_score=their_effort,
            target_effort_score=target_effort,
            length_category=length,
            word_target_range=words,
            reasoning=reasoning,
            current_effort_ratio=effort_ratio,
            should_increase_investment=should_increase,
            should_decrease_investment=should_decrease,
        )
    
    def _generate_strategy(
        self,
        latest_analysis: SentimentAnalysis,
        trajectory: ConversationTrajectory,
        profile: RelationshipProfile,
        their_style: TextStyle,
        effort_rec: EffortRecommendation
    ) -> StrategyRecommendation:
        """
        Generate strategic recommendations using social psychology.
        """
        reasoning = []
        warnings = []
        
        # Base settings
        tone = "balanced"
        boldness = profile.behavior.boldness_default
        include_question = False
        inject_humor = False
        show_vulnerability = False
        create_callback = False
        use_push_pull = False
        create_intrigue = False
        establish_frame = False
        
        # 1. Analyze engagement level
        engagement_map = {
            "very_high": 0.9,
            "high": 0.7,
            "medium": 0.5,
            "low": 0.3,
            "very_low": 0.1,
        }
        engagement_score = engagement_map.get(latest_analysis.engagement_level.value, 0.5)
        
        if engagement_score >= 0.7:
            boldness += 0.2
            inject_humor = True
            reasoning.append("High engagement - safe to be bold and playful")
        elif engagement_score <= 0.3:
            boldness -= 0.2
            warnings.append("Low engagement - don't chase or over-invest")
            reasoning.append("Low engagement detected - pull back and maintain mystery")
        
        # 2. Analyze trajectory
        if trajectory.trajectory.value in ['warming', 'rapidly_warming']:
            boldness += 0.15
            use_push_pull = profile.flirtiness_allowed
            reasoning.append("Warming trajectory - increase boldness")
        elif trajectory.trajectory.value in ['cooling', 'rapidly_cooling']:
            boldness -= 0.2
            create_intrigue = True
            warnings.append("Cooling trajectory - create space and intrigue")
            reasoning.append("Interest declining - less is more")
        
        # 3. Phase-specific strategy
        phase = trajectory.phase.value
        
        if phase == 'initial_contact':
            include_question = True
            tone = "friendly"
            reasoning.append("Initial phase - build rapport with questions")
        
        elif phase == 'building_rapport':
            inject_humor = profile.communication.humor_style.value != 'none'
            create_callback = True
            reasoning.append("Building phase - be engaging and memorable")
        
        elif phase == 'established':
            boldness += 0.1
            if profile.flirtiness_allowed:
                use_push_pull = True
            reasoning.append("Established rapport - can escalate")
        
        elif phase == 'declining':
            boldness -= 0.3
            create_intrigue = True
            warnings.append("Interest declining - strategic distance needed")
        
        elif phase == 'dying':
            warnings.append("Conversation dying - consider letting it rest")
            reasoning.append("If responding, make it count - don't seem desperate")
        
        # 4. Question handling
        if latest_analysis.is_question:
            include_question = False  # Answer their question first
            reasoning.append("They asked a question - answer it well")
        else:
            # Decide if we should ask
            if phase in ['initial_contact', 'building_rapport']:
                include_question = True
            elif engagement_score >= 0.6:
                include_question = True
        
        # 5. Tone matching
        if their_style.formality_level > 0.7:
            tone = "formal"
        elif their_style.formality_level > 0.5:
            tone = "semi_formal"
        elif their_style.formality_level > 0.3:
            tone = "balanced"
        elif their_style.formality_level > 0.2:
            tone = "casual"
        else:
            tone = "very_casual"
        
        # 6. Humor injection
        if profile.communication.humor_style.value in ['playful', 'witty', 'sarcastic']:
            if their_style.enthusiasm_level > 0.5:
                inject_humor = True
        
        # 7. Vulnerability (for deepening phase)
        if phase == 'deepening' and profile.behavior.vulnerability_level in ['open', 'very_open']:
            show_vulnerability = True
        
        # 8. Relationship-specific adjustments
        if profile.flirtiness_allowed and engagement_score >= 0.6:
            use_push_pull = True
            reasoning.append("Flirty dynamic allowed - use push-pull tension")
        
        if profile.behavior.initiative_taking == 'proactive':
            establish_frame = True
            reasoning.append("Take initiative - lead the conversation")
        
        # Normalize boldness
        boldness = max(0.0, min(1.0, boldness))
        
        return StrategyRecommendation(
            tone=tone,
            boldness_level=boldness,
            include_question=include_question,
            inject_humor=inject_humor,
            show_vulnerability=show_vulnerability,
            create_callback=create_callback,
            use_push_pull=use_push_pull,
            create_intrigue=create_intrigue,
            establish_frame=establish_frame,
            reasoning=reasoning,
            warnings=warnings,
        )
    
    def _generate_insights(
        self,
        latest_analysis: SentimentAnalysis,
        trajectory: ConversationTrajectory,
        their_style: TextStyle,
        effort_rec: EffortRecommendation,
        strategy: StrategyRecommendation
    ) -> Tuple[List[str], List[str], List[str]]:
        """
        Generate key insights, warnings, and positive signals.
        Returns: (insights, warnings, positives)
        """
        insights = []
        warnings = []
        positives = []
        
        # Engagement insights
        if latest_analysis.engagement_level.value == 'very_high':
            positives.append("🔥 Very high engagement - they're really into this conversation")
            insights.append("Perfect timing to escalate or suggest plans")
        elif latest_analysis.engagement_level.value == 'high':
            positives.append("✅ Strong engagement detected")
        elif latest_analysis.engagement_level.value == 'low':
            warnings.append("⚠️ Low engagement - keep it casual, don't chase")
        elif latest_analysis.engagement_level.value == 'very_low':
            warnings.append("🚨 Very low engagement - this might be dying")
        
        # Sentiment insights
        dominant_emotion, score = latest_analysis.emotional_indicators.get_dominant_emotion()
        if score > 0.6:
            if dominant_emotion in ['excitement', 'enthusiasm', 'warmth']:
                positives.append(f"😊 Strong {dominant_emotion} detected ({score:.0%})")
            elif dominant_emotion == 'flirtiness':
                positives.append(f"😏 Flirty vibes detected ({score:.0%}) - they're interested!")
            elif dominant_emotion in ['boredom', 'disinterest']:
                warnings.append(f"📉 {dominant_emotion.title()} detected ({score:.0%})")
        
        # Trajectory insights
        if trajectory.trajectory.value == 'rapidly_warming':
            positives.append("📈 Rapidly warming - conversation heating up fast!")
            insights.append("Great momentum - capitalize on this energy")
        elif trajectory.trajectory.value == 'warming':
            positives.append("🌡️ Warming trend - building positive momentum")
        elif trajectory.trajectory.value == 'rapidly_cooling':
            warnings.append("❄️ Rapidly cooling - interest dropping fast")
            insights.append("Create distance to rebuild attraction")
        elif trajectory.trajectory.value == 'cooling':
            warnings.append("📉 Cooling trajectory detected")
        
        # Phase insights
        phase_insights = {
            'initial_contact': "🌱 Early stage - focus on rapport building",
            'building_rapport': "🔨 Building phase - establish connection",
            'established': "💬 Established rapport - steady conversation",
            'deepening': "❤️ Deepening connection - real chemistry",
            'maintaining': "⚖️ Maintenance phase - keep things interesting",
            'declining': "⚠️ Declining phase - needs revival strategy",
            'dying': "💀 Conversation dying - may need to let it rest",
        }
        insights.append(phase_insights.get(trajectory.phase.value, ""))
        
        # Effort balance insights
        if effort_rec.should_decrease_investment:
            warnings.append("⚖️ You're over-investing - pull back to maintain balance")
            insights.append("Less is more - let them invest more")
        elif effort_rec.should_increase_investment:
            insights.append("⬆️ Match their investment level better")
        else:
            positives.append("✅ Good effort balance maintained")
        
        # Style matching insights
        if their_style.emoji_usage in ['moderate', 'heavy']:
            insights.append(f"😊 They use emojis {their_style.emoji_usage}ly - mirror their style")
        
        if their_style.enthusiasm_level > 0.7:
            positives.append("⚡ High enthusiasm in their messages")
        
        # Question insights
        if latest_analysis.is_question:
            insights.append("❓ They asked a question - good sign of interest")
            positives.append("Questions show investment")
        
        return insights, warnings, positives


# ==================== CLI TESTING ====================

if __name__ == "__main__":
    print("=" * 80)
    print("🧠 AI-Powered Conversation Analyzer")
    print("=" * 80)
    
    analyzer = ConversationAnalyzer()
    
    # Example conversation
    conversation_history = """
    Them: hey what's up! 😊
    You: not much just chilling, wbu?
    Them: same lol, kinda bored tho
    You: wanna grab food or something?
    """
    
    their_latest = "omg yes!! where you thinking? 🤔"
    
    print("\n📝 Analyzing conversation...")
    analysis = analyzer.analyze_full_conversation(
        their_latest_message=their_latest,
        conversation_history=conversation_history,
        relationship_type="dating_interested",
        user_gender="male",
        their_gender="female"
    )
    
    print("\n" + "=" * 80)
    print("📊 ANALYSIS RESULTS")
    print("=" * 80)
    
    print(f"\n{analysis.get_summary()}\n")
    
    print("🎯 Key Insights:")
    for insight in analysis.key_insights:
        print(f"  {insight}")
    
    if analysis.positive_signals:
        print("\n✅ Positive Signals:")
        for signal in analysis.positive_signals:
            print(f"  {signal}")
    
    if analysis.critical_warnings:
        print("\n⚠️  Warnings:")
        for warning in analysis.critical_warnings:
            print(f"  {warning}")
    
    print("\n💬 Their Style:")
    print(f"  Formality: {analysis.their_style.formality_level:.2f}")
    print(f"  Emoji usage: {analysis.their_style.emoji_usage}")
    print(f"  Length: {analysis.their_style.length_category}")
    print(f"  Enthusiasm: {analysis.their_style.enthusiasm_level:.2f}")
    
    print("\n📏 Effort Recommendation:")
    print(f"  Their effort: {analysis.effort_recommendation.their_effort_score:.1f}/10")
    print(f"  Your target: {analysis.effort_recommendation.target_effort_score:.1f}/10")
    print(f"  Length: {analysis.effort_recommendation.length_category}")
    print(f"  Words: {analysis.effort_recommendation.word_target_range[0]}-{analysis.effort_recommendation.word_target_range[1]}")
    print(f"  💡 {analysis.effort_recommendation.reasoning}")
    
    print("\n🎯 Strategy:")
    print(f"  Tone: {analysis.strategy.tone}")
    print(f"  Boldness: {analysis.strategy.boldness_level:.2f}")
    print(f"  Include question: {analysis.strategy.include_question}")
    print(f"  Inject humor: {analysis.strategy.inject_humor}")
    print(f"  Push-pull dynamic: {analysis.strategy.use_push_pull}")
    
    if analysis.strategy.reasoning:
        print("\n  📋 Reasoning:")
        for reason in analysis.strategy.reasoning:
            print(f"    • {reason}")
    
    if analysis.strategy.warnings:
        print("\n  ⚠️  Strategy Warnings:")
        for warning in analysis.strategy.warnings:
            print(f"    • {warning}")
    
    if analysis.detected_topics:
        print(f"\n🏷️  Topics Discussed: {', '.join(analysis.detected_topics)}")
    
    if analysis.callback_opportunities:
        print("\n🔗 Callback Opportunities:")
        for callback in analysis.callback_opportunities:
            print(f"  • {callback}")
    
    print("\n" + "=" * 80)
    print("✅ Conversation Analyzer Ready for Production!")
    print("=" * 80)
    
    # Export analysis as JSON for testing
    print("\n📤 JSON Export Sample:")
    import json
    print(json.dumps(analysis.to_dict(), indent=2)[:500] + "...")