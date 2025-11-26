"""
Strategy Engine - AI-Powered Reply Strategy Generator
Uses conversation analysis to generate sophisticated reply strategies.
Author: ReplyGenius Team
Version: 2.0.0 - AI-Enhanced
"""

import sys
from pathlib import Path
from typing import Dict, List, Optional, Any, Tuple
from dataclasses import dataclass
from enum import Enum
import logging

sys.path.append(str(Path(__file__).parent.parent))

from config.relationship_profiles import RelationshipProfiles, RelationshipProfile

logger = logging.getLogger(__name__)


# ==================== ENUMS ====================

class VariantType(str, Enum):
    """Reply variant types"""
    SAFE = "safe"
    BALANCED = "balanced"
    BOLD = "bold"


class ToneType(str, Enum):
    """Tone categories"""
    VERY_CASUAL = "very_casual"
    CASUAL = "casual"
    FRIENDLY = "friendly"
    BALANCED = "balanced"
    CONFIDENT = "confident"
    SEMI_FORMAL = "semi_formal"
    FORMAL = "formal"
    PLAYFUL = "playful"
    FLIRTY = "flirty"


class HumorLevel(str, Enum):
    """Humor intensity"""
    NONE = "none"
    SUBTLE = "subtle"
    MODERATE = "moderate"
    PLAYFUL = "playful"
    WITTY = "witty"


# ==================== DATA MODELS ====================

@dataclass
class ReplyStrategy:
    """Complete strategy for reply generation"""
    # Core parameters
    variant_type: VariantType
    tone: ToneType
    boldness_level: float  # 0.0-1.0
    formality_level: float  # 0.0-1.0
    
    # Length guidance
    length_category: str  # short, medium, long
    word_min: int
    word_max: int
    
    # Style parameters
    emoji_usage: str  # none, minimal, moderate, heavy
    humor_level: HumorLevel
    
    # Content directives
    include_question: bool
    answer_their_question: bool
    create_callback: bool
    suggest_activity: bool
    use_flirting: bool
    show_vulnerability: bool
    
    # Advanced tactics
    use_push_pull: bool
    create_intrigue: bool
    establish_frame: bool
    add_playful_challenge: bool
    
    # Response elements (ordered list of what to include)
    response_elements: List[str]
    
    # Strategic guidance
    key_focus: str  # What's the main goal of this reply
    avoid_topics: List[str]
    strategic_notes: List[str]
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary"""
        return {
            "variant": self.variant_type.value,
            "tone": self.tone.value,
            "boldness": self.boldness_level,
            "formality": self.formality_level,
            "length": {
                "category": self.length_category,
                "words": f"{self.word_min}-{self.word_max}"
            },
            "emoji": self.emoji_usage,
            "humor": self.humor_level.value,
            "directives": {
                "question": self.include_question,
                "answer": self.answer_their_question,
                "callback": self.create_callback,
                "activity": self.suggest_activity,
                "flirt": self.use_flirting,
                "vulnerable": self.show_vulnerability,
            },
            "tactics": {
                "push_pull": self.use_push_pull,
                "intrigue": self.create_intrigue,
                "frame": self.establish_frame,
                "challenge": self.add_playful_challenge,
            },
            "elements": self.response_elements,
            "focus": self.key_focus,
            "avoid": self.avoid_topics,
            "notes": self.strategic_notes,
        }
    
    def get_summary(self) -> str:
        """Get human-readable summary"""
        return (
            f"{self.variant_type.value.upper()}: {self.tone.value} tone, "
            f"{self.length_category} length ({self.word_min}-{self.word_max} words), "
            f"boldness {self.boldness_level:.2f}"
        )


# ==================== STRATEGY ENGINE ====================

class StrategyEngine:
    """
    Production-grade strategy engine with psychological intelligence.
    Generates optimal reply strategies based on deep conversation analysis.
    """
    
    def __init__(self):
        """Initialize strategy engine"""
        logger.info("StrategyEngine initialized")
    
    def generate_reply_strategy(
        self,
        analysis: Any,  # ConversationAnalysis object
        variant_type: VariantType = VariantType.BALANCED
    ) -> ReplyStrategy:
        """
        Generate comprehensive reply strategy.
        
        Args:
            analysis: ConversationAnalysis from ConversationAnalyzer
            variant_type: Type of reply variant to generate
            
        Returns:
            ReplyStrategy object with complete instructions
        """
        logger.info(f"Generating {variant_type.value} strategy")
        
        # Extract key components from analysis
        profile = analysis.context.relationship_profile
        their_style = analysis.their_style
        latest_analysis = analysis.latest_message_analysis
        trajectory = analysis.trajectory
        effort_rec = analysis.effort_recommendation
        strategy_rec = analysis.strategy
        
        # 1. Determine tone
        tone = self._determine_tone(
            variant_type,
            strategy_rec.tone,
            profile,
            latest_analysis,
            trajectory
        )
        
        # 2. Calculate boldness
        boldness = self._calculate_boldness(
            variant_type,
            profile,
            strategy_rec.boldness_level,
            trajectory,
            latest_analysis
        )
        
        # 3. Determine formality
        formality = self._calculate_formality(
            their_style.formality_level,
            profile,
            variant_type
        )
        
        # 4. Calculate length
        length_cat, word_min, word_max = self._calculate_length(
            variant_type,
            effort_rec
        )
        
        # 5. Determine emoji usage
        emoji = self._determine_emoji_usage(
            variant_type,
            their_style.emoji_usage,
            profile
        )
        
        # 6. Determine humor level
        humor = self._determine_humor_level(
            variant_type,
            profile,
            strategy_rec.inject_humor,
            trajectory
        )
        
        # 7. Content directives
        directives = self._generate_content_directives(
            analysis,
            variant_type,
            strategy_rec
        )
        
        # 8. Advanced tactics
        tactics = self._generate_advanced_tactics(
            analysis,
            variant_type,
            profile,
            boldness
        )
        
        # 9. Response elements (ordered list)
        elements = self._generate_response_elements(
            analysis,
            variant_type,
            directives,
            tactics
        )
        
        # 10. Strategic guidance
        key_focus = self._determine_key_focus(
            analysis,
            variant_type,
            trajectory
        )
        
        avoid_topics = self._get_avoid_topics(profile, trajectory)
        strategic_notes = self._generate_strategic_notes(
            analysis,
            variant_type,
            boldness
        )
        
        # Compile strategy
        strategy = ReplyStrategy(
            variant_type=variant_type,
            tone=tone,
            boldness_level=boldness,
            formality_level=formality,
            length_category=length_cat,
            word_min=word_min,
            word_max=word_max,
            emoji_usage=emoji,
            humor_level=humor,
            include_question=directives['include_question'],
            answer_their_question=directives['answer_their_question'],
            create_callback=directives['create_callback'],
            suggest_activity=directives['suggest_activity'],
            use_flirting=directives['use_flirting'],
            show_vulnerability=directives['show_vulnerability'],
            use_push_pull=tactics['use_push_pull'],
            create_intrigue=tactics['create_intrigue'],
            establish_frame=tactics['establish_frame'],
            add_playful_challenge=tactics['add_playful_challenge'],
            response_elements=elements,
            key_focus=key_focus,
            avoid_topics=avoid_topics,
            strategic_notes=strategic_notes,
        )
        
        logger.info(f"Strategy generated: {strategy.get_summary()}")
        return strategy
    
    def _determine_tone(
        self,
        variant: VariantType,
        base_tone: str,
        profile: RelationshipProfile,
        latest_analysis: Any,
        trajectory: Any
    ) -> ToneType:
        """Determine optimal tone"""
        
        # Map base tone to ToneType
        tone_map = {
            "very_casual": ToneType.VERY_CASUAL,
            "casual": ToneType.CASUAL,
            "friendly": ToneType.FRIENDLY,
            "balanced": ToneType.BALANCED,
            "semi_formal": ToneType.SEMI_FORMAL,
            "formal": ToneType.FORMAL,
        }
        
        tone = tone_map.get(base_tone, ToneType.BALANCED)
        
        # Adjust for variant
        if variant == VariantType.SAFE:
            # Safe stays friendly/casual
            if tone in [ToneType.VERY_CASUAL, ToneType.CASUAL]:
                return ToneType.FRIENDLY
            return tone
        
        elif variant == VariantType.BOLD:
            # Bold can be more confident/playful
            if tone == ToneType.FORMAL:
                return ToneType.SEMI_FORMAL  # Can't be too bold with formal
            
            # Check if flirting appropriate
            if profile.flirtiness_allowed:
                flirt_score = latest_analysis.emotional_indicators.flirtiness
                if flirt_score > 0.5 and trajectory.trajectory.value in ['warming', 'rapidly_warming']:
                    return ToneType.FLIRTY
            
            # Otherwise confident/playful
            if tone in [ToneType.CASUAL, ToneType.FRIENDLY]:
                return ToneType.PLAYFUL
            return ToneType.CONFIDENT
        
        return tone
    
    def _calculate_boldness(
        self,
        variant: VariantType,
        profile: RelationshipProfile,
        strategy_boldness: float,
        trajectory: Any,
        latest_analysis: Any
    ) -> float:
        """Calculate boldness level"""
        
        # Start with strategy recommendation
        boldness = strategy_boldness
        
        # Variant adjustments
        if variant == VariantType.SAFE:
            boldness *= 0.6
        elif variant == VariantType.BOLD:
            boldness *= 1.4
        
        # Trajectory adjustments
        if trajectory.trajectory.value in ['warming', 'rapidly_warming']:
            boldness *= 1.15
        elif trajectory.trajectory.value in ['cooling', 'rapidly_cooling']:
            boldness *= 0.8
        
        # Engagement adjustments
        engagement_map = {
            "very_high": 1.2,
            "high": 1.1,
            "medium": 1.0,
            "low": 0.85,
            "very_low": 0.7,
        }
        engagement_mult = engagement_map.get(latest_analysis.engagement_level.value, 1.0)
        boldness *= engagement_mult
        
        return max(0.0, min(1.0, boldness))
    
    def _calculate_formality(
        self,
        their_formality: float,
        profile: RelationshipProfile,
        variant: VariantType
    ) -> float:
        """Calculate formality level"""
        
        # Blend their style with profile expectations
        profile_formality = profile.communication.formality_level.value
        formality = (their_formality * 0.7) + (profile_formality * 0.3)
        
        # Variant adjustments
        if variant == VariantType.SAFE:
            formality += 0.05  # Slightly more formal when safe
        elif variant == VariantType.BOLD:
            formality -= 0.1  # Slightly less formal when bold
        
        return max(0.0, min(1.0, formality))
    
    def _calculate_length(
        self,
        variant: VariantType,
        effort_rec: Any
    ) -> Tuple[str, int, int]:
        """Calculate length parameters"""
        
        base_category = effort_rec.length_category
        base_min, base_max = effort_rec.word_target_range
        
        # Variant adjustments
        if variant == VariantType.SAFE:
            # Safe: shorter
            if base_category == "long":
                return "medium", base_min - 5, base_max - 10
            elif base_category == "medium":
                return "short", base_min - 3, base_max - 5
            else:
                return "short", max(3, base_min - 2), base_max - 3
        
        elif variant == VariantType.BOLD:
            # Bold: longer, more to say
            if base_category == "short":
                return "medium", base_min + 5, base_max + 10
            elif base_category == "medium":
                return "medium", base_min + 3, base_max + 8
            else:
                return "long", base_min + 5, min(50, base_max + 15)
        
        else:
            # Balanced: use base
            return base_category, base_min, base_max
    
    def _determine_emoji_usage(
        self,
        variant: VariantType,
        their_usage: str,
        profile: RelationshipProfile
    ) -> str:
        """Determine emoji usage"""
        
        # Never use emojis if they don't
        if their_usage == "none":
            return "none"
        
        # Professional contexts
        if profile.communication.emoji_usage.value == "none":
            return "none"
        
        # Match their style with variant adjustment
        usage_levels = ["none", "minimal", "moderate", "heavy"]
        their_index = usage_levels.index(their_usage) if their_usage in usage_levels else 1
        
        if variant == VariantType.SAFE:
            # Use less
            target_index = max(0, their_index - 1)
        elif variant == VariantType.BOLD:
            # Can use more, but not excessive
            target_index = min(2, their_index)  # Cap at moderate
        else:
            # Match them
            target_index = their_index
        
        return usage_levels[target_index]
    
    def _determine_humor_level(
        self,
        variant: VariantType,
        profile: RelationshipProfile,
        inject_humor: bool,
        trajectory: Any
    ) -> HumorLevel:
        """Determine humor level"""
        
        humor_style = profile.communication.humor_style.value
        
        # No humor if profile says no or not recommended
        if humor_style == "none" or not inject_humor:
            return HumorLevel.NONE
        
        # Check trajectory - don't joke if cooling
        if trajectory.trajectory.value in ['cooling', 'rapidly_cooling']:
            return HumorLevel.SUBTLE
        
        # Map based on variant and profile
        if variant == VariantType.SAFE:
            return HumorLevel.SUBTLE
        elif variant == VariantType.BOLD:
            if humor_style in ["playful", "sarcastic"]:
                return HumorLevel.PLAYFUL
            elif humor_style == "witty":
                return HumorLevel.WITTY
            else:
                return HumorLevel.MODERATE
        else:
            # Balanced
            return HumorLevel.MODERATE
    
    def _generate_content_directives(
        self,
        analysis: Any,
        variant: VariantType,
        strategy_rec: Any
    ) -> Dict[str, bool]:
        """Generate what content to include"""
        
        latest = analysis.latest_message_analysis
        phase = analysis.trajectory.phase.value
        profile = analysis.context.relationship_profile
        
        directives = {
            'include_question': False,
            'answer_their_question': False,
            'create_callback': False,
            'suggest_activity': False,
            'use_flirting': False,
            'show_vulnerability': False,
        }
        
        # Answer if they asked
        if latest.is_question:
            directives['answer_their_question'] = True
            # Bold might also ask follow-up
            directives['include_question'] = (variant == VariantType.BOLD)
        else:
            # Include question based on phase and variant
            if phase in ['initial_contact', 'building_rapport']:
                directives['include_question'] = True
            elif variant == VariantType.BOLD:
                directives['include_question'] = True
            elif variant == VariantType.BALANCED:
                directives['include_question'] = (latest.engagement_level.value in ['high', 'very_high'])
        
        # Callback if history exists
        if analysis.context.total_messages > 3:
            directives['create_callback'] = (variant != VariantType.SAFE)
        
        # Suggest activity (bold in right phase)
        if variant == VariantType.BOLD:
            if phase in ['building_rapport', 'established', 'maintaining']:
                if latest.engagement_level.value in ['high', 'very_high']:
                    directives['suggest_activity'] = True
        
        # Flirting
        if profile.flirtiness_allowed:
            if variant == VariantType.BOLD:
                if analysis.trajectory.trajectory.value in ['warming', 'rapidly_warming']:
                    if latest.emotional_indicators.flirtiness > 0.4:
                        directives['use_flirting'] = True
        
        # Vulnerability (deepening phase only)
        if phase == 'deepening':
            if variant != VariantType.SAFE:
                directives['show_vulnerability'] = strategy_rec.show_vulnerability
        
        return directives
    
    def _generate_advanced_tactics(
        self,
        analysis: Any,
        variant: VariantType,
        profile: RelationshipProfile,
        boldness: float
    ) -> Dict[str, bool]:
        """Generate advanced tactical directives"""
        
        tactics = {
            'use_push_pull': False,
            'create_intrigue': False,
            'establish_frame': False,
            'add_playful_challenge': False,
        }
        
        # Only use advanced tactics with bold variant and appropriate relationships
        if variant != VariantType.BOLD:
            return tactics
        
        # Push-pull (romantic contexts with high engagement)
        if profile.flirtiness_allowed:
            if analysis.latest_message_analysis.engagement_level.value in ['high', 'very_high']:
                if analysis.trajectory.trajectory.value == 'warming':
                    tactics['use_push_pull'] = True
        
        # Create intrigue (when cooling or maintaining)
        if analysis.trajectory.trajectory.value in ['cooling', 'stable']:
            tactics['create_intrigue'] = True
        
        # Establish frame (proactive relationships)
        if profile.behavior.initiative_taking == 'proactive':
            if boldness > 0.7:
                tactics['establish_frame'] = True
        
        # Playful challenge (playful contexts with high engagement)
        if profile.communication.humor_style.value == 'playful':
            if analysis.latest_message_analysis.engagement_level.value == 'very_high':
                tactics['add_playful_challenge'] = True
        
        return tactics
    
    def _generate_response_elements(
        self,
        analysis: Any,
        variant: VariantType,
        directives: Dict[str, bool],
        tactics: Dict[str, bool]
    ) -> List[str]:
        """Generate ordered list of response elements"""
        
        elements = []
        
        # Order matters - this is the structure of the reply
        
        # 1. Answer their question first if they asked
        if directives['answer_their_question']:
            elements.append('answer_question')
        
        # 2. Create callback to earlier conversation
        if directives['create_callback']:
            elements.append('callback_reference')
        
        # 3. Show interest/engagement
        if analysis.latest_message_analysis.engagement_level.value in ['high', 'very_high']:
            elements.append('show_enthusiasm')
        
        # 4. Add humor
        if directives.get('humor_level', 'none') != 'none':
            elements.append('inject_humor')
        
        # 5. Push-pull dynamic
        if tactics['use_push_pull']:
            elements.append('push_pull_tension')
        
        # 6. Playful challenge
        if tactics['add_playful_challenge']:
            elements.append('playful_challenge')
        
        # 7. Flirting
        if directives['use_flirting']:
            elements.append('light_flirting')
        
        # 8. Suggest activity
        if directives['suggest_activity']:
            elements.append('suggest_meetup')
        
        # 9. Create intrigue
        if tactics['create_intrigue']:
            elements.append('leave_intrigue')
        
        # 10. Ask question (usually near end)
        if directives['include_question']:
            elements.append('ask_question')
        
        # 11. Establish frame
        if tactics['establish_frame']:
            elements.append('set_frame')
        
        # Variant-specific additions
        if variant == VariantType.SAFE:
            elements.append('friendly_closing')
        
        return elements
    
    def _determine_key_focus(
        self,
        analysis: Any,
        variant: VariantType,
        trajectory: Any
    ) -> str:
        """Determine main goal of this reply"""
        
        phase = trajectory.phase.value
        trajectory_dir = trajectory.trajectory.value
        engagement = analysis.latest_message_analysis.engagement_level.value
        
        if variant == VariantType.SAFE:
            return "Keep conversation flowing naturally without risk"
        
        elif variant == VariantType.BOLD:
            if phase in ['initial_contact', 'building_rapport']:
                return "Stand out and build attraction"
            elif phase == 'established':
                return "Escalate toward concrete plans/meetup"
            elif trajectory_dir in ['cooling', 'rapidly_cooling']:
                return "Re-engage and rebuild interest"
            else:
                return "Deepen connection and increase investment"
        
        else:  # Balanced
            if engagement in ['low', 'very_low']:
                return "Maintain conversation without chasing"
            elif engagement in ['high', 'very_high']:
                return "Capitalize on high engagement"
            else:
                return "Keep balanced flow and build rapport"
    
    def _get_avoid_topics(
        self,
        profile: RelationshipProfile,
        trajectory: Any
    ) -> List[str]:
        """Get topics to avoid"""
        
        avoid = []
        
        # From profile
        avoid.extend(profile.strategy.avoid_topics)
        
        # Based on trajectory
        if trajectory.trajectory.value in ['cooling', 'rapidly_cooling']:
            avoid.append("Don't bring up heavy/serious topics")
        
        if trajectory.phase.value == 'dying':
            avoid.append("Don't reference the conversation gap")
        
        return avoid
    
    def _generate_strategic_notes(
        self,
        analysis: Any,
        variant: VariantType,
        boldness: float
    ) -> List[str]:
        """Generate strategic notes for reply generation"""
        
        notes = []
        
        # Effort balance note
        if analysis.effort_recommendation.should_decrease_investment:
            notes.append("⚠️ Pull back on investment - you're over-investing")
        elif analysis.effort_recommendation.should_increase_investment:
            notes.append("⬆️ Match their investment level better")
        
        # Engagement notes
        engagement = analysis.latest_message_analysis.engagement_level.value
        if engagement == 'very_low':
            notes.append("⚠️ Very low engagement - keep it casual, prepare to let go")
        elif engagement == 'very_high':
            notes.append("🔥 Very high engagement - perfect time to escalate")
        
        # Trajectory notes
        if analysis.trajectory.trajectory.value == 'rapidly_warming':
            notes.append("📈 Rapidly warming - strike while iron is hot")
        elif analysis.trajectory.trajectory.value == 'rapidly_cooling':
            notes.append("❄️ Rapidly cooling - create space and mystery")
        
        # Boldness notes
        if boldness > 0.8:
            notes.append("🎯 High boldness - be confident and direct")
        elif boldness < 0.3:
            notes.append("🛡️ Low boldness - play it safe and friendly")
        
        # Variant-specific notes
        if variant == VariantType.SAFE:
            notes.append("Safe variant: Minimize risk, prioritize natural flow")
        elif variant == VariantType.BOLD:
            notes.append("Bold variant: Take calculated risks, show confidence")
        
        return notes
    
    def generate_all_variants(self, analysis: Any) -> Dict[str, ReplyStrategy]:
        """Generate strategies for all three variants"""
        
        return {
            'safe': self.generate_reply_strategy(analysis, VariantType.SAFE),
            'balanced': self.generate_reply_strategy(analysis, VariantType.BALANCED),
            'bold': self.generate_reply_strategy(analysis, VariantType.BOLD),
        }


# ==================== CLI TESTING ====================

if __name__ == "__main__":
    print("=" * 80)
    print("🎯 AI-Enhanced Strategy Engine")
    print("=" * 80)
    
    # Note: This would normally receive ConversationAnalysis object
    # For testing, we'd need to import and run the analyzer first
    
    print("\n✅ Strategy Engine ready for production!")
    print("\nFeatures:")
    print("  • AI-powered strategy generation")
    print("  • Psychology-based tactics")
    print("  • Multi-variant support")
    print("  • Comprehensive directives")
    print("  • Advanced relationship dynamics")
    
    print("\n" + "=" * 80)