"""
Timing Calculator - Psychological Response Timing Engine
AI-enhanced timing calculations based on social psychology research.
Author: ReplyGenius Team
Version: 2.0.0 - Psychology-Driven
"""

from typing import Dict, Optional, Tuple, List, Any
from dataclasses import dataclass
from datetime import datetime, timedelta, time
from enum import Enum
import math
import logging

logger = logging.getLogger(__name__)


# ==================== ENUMS ====================

class TimeOfDay(str, Enum):
    """Time of day categories"""
    LATE_NIGHT = "late_night"      # 11pm-5am
    EARLY_MORNING = "early_morning" # 5am-9am
    MORNING = "morning"             # 9am-12pm
    AFTERNOON = "afternoon"         # 12pm-5pm
    EVENING = "evening"             # 5pm-9pm
    NIGHT = "night"                 # 9pm-11pm


class DoubleTextStrategy(str, Enum):
    """Double texting approach"""
    NEVER = "never"
    CAUTIOUS = "cautious"
    MODERATE = "moderate"
    FLEXIBLE = "flexible"


# ==================== DATA MODELS ====================

@dataclass
class TimingRecommendation:
    """Comprehensive timing recommendation"""
    min_seconds: int
    max_seconds: int
    optimal_seconds: int
    
    # User-friendly display
    display_text: str
    reasoning: str
    
    # Strategic context
    urgency_level: str  # relaxed, normal, responsive, immediate
    confidence: float = 0.8
    
    # Additional metadata
    factors_considered: List[str] = None
    
    def __post_init__(self):
        if self.factors_considered is None:
            self.factors_considered = []
    
    def get_minutes_range(self) -> Tuple[int, int]:
        """Get timing in minutes"""
        return (self.min_seconds // 60, self.max_seconds // 60)
    
    def get_formatted_time(self) -> str:
        """Get human-readable time"""
        min_min = self.min_seconds // 60
        max_min = self.max_seconds // 60
        
        if min_min < 1:
            return "within 1 minute"
        elif min_min == max_min:
            return f"{min_min} minute{'s' if min_min != 1 else ''}"
        else:
            return f"{min_min}-{max_min} minutes"
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary"""
        return {
            "min_seconds": self.min_seconds,
            "max_seconds": self.max_seconds,
            "optimal_seconds": self.optimal_seconds,
            "display": self.display_text,
            "reasoning": self.reasoning,
            "urgency": self.urgency_level,
            "confidence": self.confidence,
        }


@dataclass
class DoubleTextAnalysis:
    """Analysis of double texting situation"""
    should_double_text: bool
    confidence: float
    reasoning: str
    
    # Timing details
    hours_since_last: float
    recommended_wait_hours: float
    
    # Strategy
    approach: Optional[str] = None  # casual, acknowledge_gap, genuine_reason
    example_openers: List[str] = None
    
    def __post_init__(self):
        if self.example_openers is None:
            self.example_openers = []
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary"""
        return {
            "should_double_text": self.should_double_text,
            "confidence": self.confidence,
            "reasoning": self.reasoning,
            "hours_since": round(self.hours_since_last, 1),
            "wait_hours": round(self.recommended_wait_hours, 1),
            "approach": self.approach,
            "examples": self.example_openers,
        }


@dataclass
class OptimalSendTime:
    """Optimal time analysis"""
    send_now: bool
    reasoning: str
    
    # Time context
    current_time: datetime
    their_local_time: datetime
    time_of_day: TimeOfDay
    
    # Recommendations
    suggested_delay_minutes: int = 0
    optimal_send_window: Optional[Tuple[time, time]] = None
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary"""
        return {
            "send_now": self.send_now,
            "reasoning": self.reasoning,
            "their_time": self.their_local_time.strftime("%I:%M %p"),
            "time_of_day": self.time_of_day.value,
            "delay_minutes": self.suggested_delay_minutes,
        }


# ==================== TIMING PSYCHOLOGY ENGINE ====================

class TimingPsychology:
    """
    Psychology-based timing calculations.
    Based on research in social dynamics and texting behavior.
    """
    
    # Base timing ranges (seconds) for different strategies
    BASE_TIMING_SECONDS = {
        'safe': {'min': 120, 'max': 240},      # 2-4 minutes
        'balanced': {'min': 180, 'max': 300},  # 3-5 minutes
        'bold': {'min': 240, 'max': 360},      # 4-6 minutes
    }
    
    @staticmethod
    def calculate_base_timing(variant_type: str) -> Tuple[int, int, int]:
        """
        Get base timing range in seconds.
        Returns: (min_seconds, max_seconds, optimal_seconds)
        """
        timing = TimingPsychology.BASE_TIMING_SECONDS.get(
            variant_type,
            {'min': 180, 'max': 300}
        )
        
        min_sec = timing['min']
        max_sec = timing['max']
        optimal_sec = (min_sec + max_sec) // 2
        
        return min_sec, max_sec, optimal_sec
    
    @staticmethod
    def apply_relationship_modifier(
        base_seconds: int,
        relationship_type: str,
        is_romantic: bool = False
    ) -> Tuple[float, str]:
        """
        Apply relationship-based timing modifier.
        Returns: (multiplier, reasoning)
        """
        # Romantic relationships need careful timing
        if is_romantic or relationship_type in ['dating_interested', 'online_dating_match']:
            if relationship_type == 'online_dating_match':
                return 0.7, "Dating apps require faster responses to maintain interest"
            else:
                return 1.2, "Building romantic interest requires strategic timing"
        
        # Professional relationships
        if relationship_type in ['boss', 'coworker']:
            return 0.5, "Professional context requires prompt responses"
        
        # Close relationships
        if relationship_type in ['close_friend', 'family']:
            return 0.7, "Close relationships allow more natural, quicker responses"
        
        # Careful relationships
        if relationship_type == 'ex_friendly':
            return 1.5, "Maintain healthy boundaries with appropriate distance"
        
        # Default
        return 1.0, "Standard timing for this relationship type"
    
    @staticmethod
    def apply_engagement_modifier(
        base_seconds: int,
        engagement_level: str,
        sentiment: str = "neutral"
    ) -> Tuple[float, str]:
        """
        Adjust timing based on their engagement level.
        Returns: (multiplier, reasoning)
        """
        engagement_map = {
            'very_high': (0.8, "High engagement allows quicker responses"),
            'high': (0.9, "Strong engagement supports natural flow"),
            'medium': (1.0, "Moderate engagement suggests standard timing"),
            'low': (1.3, "Low engagement requires pulling back slightly"),
            'very_low': (1.5, "Very low engagement - don't chase"),
        }
        
        multiplier, reason = engagement_map.get(
            engagement_level,
            (1.0, "Standard timing")
        )
        
        # If sentiment is negative and engagement is low, wait even longer
        if engagement_level in ['low', 'very_low'] and sentiment in ['negative', 'very_negative']:
            multiplier *= 1.2
            reason += " (negative sentiment detected)"
        
        return multiplier, reason
    
    @staticmethod
    def apply_phase_modifier(
        base_seconds: int,
        conversation_phase: str,
        trajectory: str = "stable"
    ) -> Tuple[float, str]:
        """
        Adjust timing based on conversation phase and trajectory.
        Returns: (multiplier, reasoning)
        """
        phase_map = {
            'initial_contact': (1.1, "Initial contact requires measured pacing"),
            'building_rapport': (0.9, "Building phase benefits from momentum"),
            'established': (1.0, "Established rapport allows natural timing"),
            'deepening': (0.95, "Deepening connection supports steady flow"),
            'maintaining': (1.0, "Maintaining phase uses standard timing"),
            'declining': (1.3, "Declining interest requires strategic distance"),
            'dying': (1.5, "Dying conversation needs space, not desperation"),
        }
        
        multiplier, reason = phase_map.get(
            conversation_phase,
            (1.0, "Standard phase timing")
        )
        
        # Trajectory adjustments
        if trajectory == 'rapidly_warming':
            multiplier *= 0.9
            reason += " (warming trajectory detected)"
        elif trajectory == 'rapidly_cooling':
            multiplier *= 1.2
            reason += " (cooling trajectory - create space)"
        
        return multiplier, reason
    
    @staticmethod
    def apply_response_time_matching(
        base_seconds: int,
        their_response_seconds: Optional[int]
    ) -> Tuple[float, str]:
        """
        Match their response pattern (investment matching).
        Returns: (multiplier, reasoning)
        """
        if their_response_seconds is None:
            return 1.0, "No previous response time to match"
        
        their_minutes = their_response_seconds / 60
        
        # Instant responses (< 2 minutes)
        if their_response_seconds < 120:
            return 0.8, f"They responded quickly ({their_minutes:.1f}m) - you can too"
        
        # Very fast (2-5 minutes)
        elif their_response_seconds < 300:
            return 0.9, f"Fast response ({their_minutes:.1f}m) shows engagement"
        
        # Normal (5-15 minutes)
        elif their_response_seconds < 900:
            return 1.0, f"Normal pacing ({their_minutes:.1f}m)"
        
        # Slow (15-30 minutes)
        elif their_response_seconds < 1800:
            return 1.2, f"Slower response ({their_minutes:.1f}m) suggests measured pace"
        
        # Very slow (30+ minutes)
        else:
            hours = their_response_seconds / 3600
            if hours >= 1:
                return 1.5, f"Delayed response ({hours:.1f}h) - don't appear too available"
            else:
                return 1.4, f"Slow response ({their_minutes:.0f}m) - match their investment"


# ==================== MAIN TIMING CALCULATOR ====================

class TimingCalculator:
    """
    Production-grade timing calculator with psychological intelligence.
    Calculates optimal response timing based on multiple factors.
    """
    
    def __init__(self):
        """Initialize calculator"""
        self.psychology = TimingPsychology()
    
    def calculate_reply_timing(
        self,
        variant_type: str = 'balanced',
        relationship_type: str = 'casual_friend',
        conversation_phase: str = 'maintaining',
        engagement_level: str = 'medium',
        sentiment: str = 'neutral',
        trajectory: str = 'stable',
        their_response_seconds: Optional[int] = None,
        is_romantic: bool = False,
    ) -> TimingRecommendation:
        """
        Calculate comprehensive timing recommendation.
        
        Args:
            variant_type: Reply variant (safe, balanced, bold)
            relationship_type: Type of relationship
            conversation_phase: Current conversation phase
            engagement_level: Their engagement level
            sentiment: Their sentiment
            trajectory: Conversation trajectory
            their_response_seconds: How long they took to respond
            is_romantic: Whether this is a romantic context
            
        Returns:
            TimingRecommendation object
        """
        # Get base timing
        min_sec, max_sec, optimal_sec = self.psychology.calculate_base_timing(variant_type)
        
        # Track all modifiers for transparency
        factors = []
        total_multiplier = 1.0
        
        # Apply relationship modifier
        rel_mult, rel_reason = self.psychology.apply_relationship_modifier(
            optimal_sec, relationship_type, is_romantic
        )
        total_multiplier *= rel_mult
        factors.append(rel_reason)
        
        # Apply engagement modifier
        eng_mult, eng_reason = self.psychology.apply_engagement_modifier(
            optimal_sec, engagement_level, sentiment
        )
        total_multiplier *= eng_mult
        factors.append(eng_reason)
        
        # Apply phase modifier
        phase_mult, phase_reason = self.psychology.apply_phase_modifier(
            optimal_sec, conversation_phase, trajectory
        )
        total_multiplier *= phase_mult
        factors.append(phase_reason)
        
        # Apply response time matching
        if their_response_seconds:
            match_mult, match_reason = self.psychology.apply_response_time_matching(
                optimal_sec, their_response_seconds
            )
            total_multiplier *= match_mult
            factors.append(match_reason)
        
        # Apply multiplier
        min_sec = int(min_sec * total_multiplier)
        max_sec = int(max_sec * total_multiplier)
        optimal_sec = int(optimal_sec * total_multiplier)
        
        # Ensure minimum bounds (never less than 30 seconds for non-professional)
        if relationship_type not in ['boss', 'coworker']:
            min_sec = max(30, min_sec)
        else:
            min_sec = max(15, min_sec)
        
        # Ensure max is greater than min
        max_sec = max(min_sec + 30, max_sec)
        optimal_sec = (min_sec + max_sec) // 2
        
        # Determine urgency level
        if optimal_sec < 120:
            urgency = "immediate"
        elif optimal_sec < 240:
            urgency = "responsive"
        elif optimal_sec < 480:
            urgency = "normal"
        else:
            urgency = "relaxed"
        
        # Generate display text
        min_min = min_sec // 60
        max_min = max_sec // 60
        
        if min_min == 0:
            if max_min == 0:
                display = "within 1 minute"
            else:
                display = f"within {max_min} minute{'s' if max_min != 1 else ''}"
        elif min_min == max_min:
            display = f"{min_min} minute{'s' if min_min != 1 else ''}"
        else:
            display = f"{min_min}-{max_min} minutes"
        
        # Generate reasoning
        reasoning = f"Optimal timing based on {len(factors)} factors"
        
        return TimingRecommendation(
            min_seconds=min_sec,
            max_seconds=max_sec,
            optimal_seconds=optimal_sec,
            display_text=display,
            reasoning=reasoning,
            urgency_level=urgency,
            confidence=0.85,
            factors_considered=factors,
        )
    
    def analyze_double_text_situation(
        self,
        hours_since_last: float,
        relationship_type: str,
        conversation_phase: str,
        last_conversation_quality: str = "neutral",
        their_typical_response_time: Optional[float] = None,
    ) -> DoubleTextAnalysis:
        """
        Analyze whether to send another message (double text).
        
        Args:
            hours_since_last: Hours since your last message
            relationship_type: Type of relationship
            conversation_phase: Current phase
            last_conversation_quality: Quality of last exchange
            their_typical_response_time: Their usual response time (hours)
            
        Returns:
            DoubleTextAnalysis object
        """
        # Define thresholds by relationship type
        thresholds = {
            'boss': {'never': True},
            'coworker': {'min': 4, 'optimal': 8},
            'ex_friendly': {'never': True},
            'dating_interested': {'min': 12, 'optimal': 24},
            'online_dating_match': {'min': 24, 'optimal': 48},
            'close_friend': {'min': 4, 'optimal': 8},
            'casual_friend': {'min': 8, 'optimal': 16},
            'family': {'min': 2, 'optimal': 6},
        }
        
        threshold = thresholds.get(
            relationship_type,
            {'min': 12, 'optimal': 24}
        )
        
        # Never double text in certain relationships
        if threshold.get('never', False):
            return DoubleTextAnalysis(
                should_double_text=False,
                confidence=1.0,
                reasoning=f"Never double text with {relationship_type}",
                hours_since_last=hours_since_last,
                recommended_wait_hours=float('inf'),
            )
        
        min_hours = threshold['min']
        optimal_hours = threshold['optimal']
        
        # Too soon
        if hours_since_last < min_hours:
            return DoubleTextAnalysis(
                should_double_text=False,
                confidence=0.95,
                reasoning=f"Too soon - wait at least {min_hours} hours",
                hours_since_last=hours_since_last,
                recommended_wait_hours=min_hours - hours_since_last,
            )
        
        # Consider their typical response time
        if their_typical_response_time:
            # If they usually respond in X hours, give them 2X before double texting
            adjusted_threshold = their_typical_response_time * 2
            
            if hours_since_last < adjusted_threshold:
                return DoubleTextAnalysis(
                    should_double_text=False,
                    confidence=0.8,
                    reasoning=f"They usually respond in {their_typical_response_time:.1f}h - give them time",
                    hours_since_last=hours_since_last,
                    recommended_wait_hours=adjusted_threshold - hours_since_last,
                )
        
        # Good timing window
        if min_hours <= hours_since_last <= optimal_hours * 1.5:
            approach = "casual"
            examples = [
                "Share something interesting or funny",
                "Ask about something they mentioned before",
                "Send relevant content (meme, article, etc.)",
            ]
            
            return DoubleTextAnalysis(
                should_double_text=True,
                confidence=0.8,
                reasoning=f"Good timing ({hours_since_last:.1f}h) - reach out naturally",
                hours_since_last=hours_since_last,
                recommended_wait_hours=0,
                approach=approach,
                example_openers=examples,
            )
        
        # Long gap - need to acknowledge it
        elif optimal_hours * 1.5 < hours_since_last <= optimal_hours * 3:
            approach = "acknowledge_gap"
            examples = [
                "Hey! Been a minute, how you been?",
                "Yo, realized we haven't talked in a bit. What's up?",
                "Long time no talk! [reference something relevant]",
            ]
            
            return DoubleTextAnalysis(
                should_double_text=True,
                confidence=0.7,
                reasoning=f"Been a while ({hours_since_last:.1f}h) - acknowledge the gap",
                hours_since_last=hours_since_last,
                recommended_wait_hours=0,
                approach=approach,
                example_openers=examples,
            )
        
        # Very long gap - needs strong reason
        else:
            if last_conversation_quality == "bad":
                return DoubleTextAnalysis(
                    should_double_text=False,
                    confidence=0.85,
                    reasoning=f"Too long ({hours_since_last:.1f}h) + bad last conversation",
                    hours_since_last=hours_since_last,
                    recommended_wait_hours=float('inf'),
                )
            
            approach = "genuine_reason"
            examples = [
                "Something reminded me of you [specific thing]",
                "Saw this and thought of you [share content]",
                "Random but - [genuine question or reference]",
            ]
            
            return DoubleTextAnalysis(
                should_double_text=True,
                confidence=0.6,
                reasoning=f"Very long gap ({hours_since_last:.1f}h) - need genuine reason",
                hours_since_last=hours_since_last,
                recommended_wait_hours=0,
                approach=approach,
                example_openers=examples,
            )
    
    def get_optimal_send_time(
        self,
        current_time: Optional[datetime] = None,
        timezone_offset_hours: int = 0,
    ) -> OptimalSendTime:
        """
        Determine optimal time to send message.
        
        Args:
            current_time: Current time (defaults to now)
            timezone_offset_hours: Their timezone offset from you
            
        Returns:
            OptimalSendTime object
        """
        if current_time is None:
            current_time = datetime.now()
        
        # Calculate their local time
        their_time = current_time + timedelta(hours=timezone_offset_hours)
        hour = their_time.hour
        
        # Determine time of day
        if 23 <= hour or hour < 5:
            time_of_day = TimeOfDay.LATE_NIGHT
        elif 5 <= hour < 9:
            time_of_day = TimeOfDay.EARLY_MORNING
        elif 9 <= hour < 12:
            time_of_day = TimeOfDay.MORNING
        elif 12 <= hour < 17:
            time_of_day = TimeOfDay.AFTERNOON
        elif 17 <= hour < 21:
            time_of_day = TimeOfDay.EVENING
        else:
            time_of_day = TimeOfDay.NIGHT
        
        # Analyze based on time
        if time_of_day == TimeOfDay.LATE_NIGHT:
            return OptimalSendTime(
                send_now=False,
                reasoning="Too late - might wake them or seem desperate/drunk texting",
                current_time=current_time,
                their_local_time=their_time,
                time_of_day=time_of_day,
                suggested_delay_minutes=self._calculate_delay_until_morning(their_time),
                optimal_send_window=(time(9, 0), time(22, 0)),
            )
        
        elif time_of_day == TimeOfDay.EARLY_MORNING:
            return OptimalSendTime(
                send_now=True,
                reasoning="Early morning - good for 'just woke up' vibes or morning messages",
                current_time=current_time,
                their_local_time=their_time,
                time_of_day=time_of_day,
            )
        
        elif time_of_day == TimeOfDay.MORNING:
            return OptimalSendTime(
                send_now=True,
                reasoning="Mid-morning - people are awake and checking phones",
                current_time=current_time,
                their_local_time=their_time,
                time_of_day=time_of_day,
            )
        
        elif time_of_day == TimeOfDay.AFTERNOON:
            return OptimalSendTime(
                send_now=True,
                reasoning="Afternoon - lunch break time, good for casual messages",
                current_time=current_time,
                their_local_time=their_time,
                time_of_day=time_of_day,
            )
        
        elif time_of_day == TimeOfDay.EVENING:
            return OptimalSendTime(
                send_now=True,
                reasoning="Evening - PRIME texting hours, highest engagement",
                current_time=current_time,
                their_local_time=their_time,
                time_of_day=time_of_day,
            )
        
        else:  # NIGHT
            return OptimalSendTime(
                send_now=True,
                reasoning="Night time - still acceptable for casual texting",
                current_time=current_time,
                their_local_time=their_time,
                time_of_day=time_of_day,
            )
    
    def _calculate_delay_until_morning(self, their_time: datetime) -> int:
        """Calculate minutes to wait until morning (9 AM)"""
        target_time = their_time.replace(hour=9, minute=0, second=0, microsecond=0)
        
        # If past 9 AM, target tomorrow
        if their_time.hour >= 9:
            target_time += timedelta(days=1)
        
        delta = target_time - their_time
        return int(delta.total_seconds() / 60)


# ==================== CLI TESTING ====================

if __name__ == "__main__":
    print("=" * 80)
    print("⏱️  AI-Enhanced Timing Calculator")
    print("=" * 80)
    
    calc = TimingCalculator()
    
    # Test scenarios
    scenarios = [
        {
            'name': "Dating - High Engagement",
            'variant': 'balanced',
            'relationship': 'dating_interested',
            'phase': 'building_rapport',
            'engagement': 'high',
            'is_romantic': True,
        },
        {
            'name': "Boss - Professional",
            'variant': 'safe',
            'relationship': 'boss',
            'phase': 'maintaining',
            'engagement': 'medium',
        },
        {
            'name': "Online Dating - Opening",
            'variant': 'bold',
            'relationship': 'online_dating_match',
            'phase': 'initial_contact',
            'engagement': 'medium',
            'is_romantic': True,
        },
        {
            'name': "Friend - Low Engagement",
            'variant': 'balanced',
            'relationship': 'close_friend',
            'phase': 'declining',
            'engagement': 'low',
        },
    ]
    
    print("\n📊 Timing Calculations:")
    print("-" * 80)
    
    for scenario in scenarios:
        timing = calc.calculate_reply_timing(
            variant_type=scenario['variant'],
            relationship_type=scenario['relationship'],
            conversation_phase=scenario['phase'],
            engagement_level=scenario['engagement'],
            is_romantic=scenario.get('is_romantic', False),
        )
        
        print(f"\n{scenario['name']}:")
        print(f"  ⏱️  {timing.display_text}")
        print(f"  📈 Urgency: {timing.urgency_level}")
        print(f"  💭 {timing.reasoning}")
        if timing.factors_considered:
            print(f"  📋 Factors: {len(timing.factors_considered)}")
    
    # Test double texting
    print("\n" + "=" * 80)
    print("💬 Double Text Analysis:")
    print("-" * 80)
    
    double_text_scenarios = [
        {'hours': 6, 'relationship': 'dating_interested', 'phase': 'building_rapport'},
        {'hours': 24, 'relationship': 'online_dating_match', 'phase': 'initial_contact'},
        {'hours': 2, 'relationship': 'close_friend', 'phase': 'maintaining'},
    ]
    
    for scenario in double_text_scenarios:
        analysis = calc.analyze_double_text_situation(
            hours_since_last=scenario['hours'],
            relationship_type=scenario['relationship'],
            conversation_phase=scenario['phase'],
        )
        
        print(f"\n{scenario['relationship']} - {scenario['hours']}h since last message:")
        print(f"  {'✅' if analysis.should_double_text else '❌'} {analysis.reasoning}")
        if analysis.approach:
            print(f"  📝 Approach: {analysis.approach}")
    
    print("\n" + "=" * 80)
    print("✅ Timing Calculator Ready for Production!")
    print("=" * 80)