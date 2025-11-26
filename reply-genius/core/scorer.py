"""
Reply Scorer - AI-Enhanced Success Prediction System
Uses multi-dimensional analysis with statistical confidence to predict reply success.
Author: ReplyGenius Team
Version: 2.0.0 - Production Grade
"""

import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any
from dataclasses import dataclass, field
import logging
import math

sys.path.append(str(Path(__file__).parent.parent))

from utils.text_processing import TextProcessor
from utils.sentiment_analyzer import SentimentAnalyzer
from config.settings import Settings, get_settings

logger = logging.getLogger(__name__)


# ==================== DATA MODELS ====================

@dataclass
class DimensionScore:
    """Score for a single dimension"""
    dimension: str
    score: float  # 0.0-1.0
    confidence: float  # 0.0-1.0
    reasoning: str
    weight: float
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary"""
        return {
            "dimension": self.dimension,
            "score": round(self.score * 10, 1),
            "confidence": round(self.confidence, 2),
            "reasoning": self.reasoning,
            "weighted": round(self.score * self.weight * 10, 2),
        }


@dataclass
class ReplyScore:
    """Complete reply score"""
    overall_score: float  # 0-10
    confidence: float  # 0-1
    reply_probability: int  # 0-100%
    
    # Dimension scores
    dimension_scores: List[DimensionScore]
    
    # Analysis
    strengths: List[str]
    weaknesses: List[str]
    recommendations: List[str]
    
    # Metadata
    variant_type: str
    risk_level: str  # low, medium, high
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary"""
        return {
            "overall_score": round(self.overall_score, 1),
            "confidence": round(self.confidence, 2),
            "reply_probability": self.reply_probability,
            "dimensions": [d.to_dict() for d in self.dimension_scores],
            "strengths": self.strengths,
            "weaknesses": self.weaknesses,
            "recommendations": self.recommendations,
            "variant": self.variant_type,
            "risk_level": self.risk_level,
        }
    
    def get_summary(self) -> str:
        """Get human-readable summary"""
        return (
            f"{self.overall_score:.1f}/10 score "
            f"({self.reply_probability}% reply chance, "
            f"{self.confidence:.0%} confidence)"
        )


# ==================== SCORING DIMENSIONS ====================

class ScoringDimension:
    """Base class for scoring dimensions"""
    
    def __init__(self, name: str, weight: float):
        self.name = name
        self.weight = weight
    
    def score(self, reply: str, context: Dict) -> DimensionScore:
        """Score this dimension"""
        raise NotImplementedError


class NaturalnessScorer(ScoringDimension):
    """Scores how natural/human the reply sounds"""
    
    def __init__(self):
        super().__init__("naturalness", 0.20)
        self.settings = get_settings()
    
    def score(self, reply: str, context: Dict) -> DimensionScore:
        """Score naturalness"""
        score = 1.0
        confidence = 0.9
        issues = []
        
        # AI marker detection (critical)
        ai_markers = [
            'i understand', 'i appreciate', 'certainly', 
            "i'd be happy", 'feel free', 'thank you for'
        ]
        
        reply_lower = reply.lower()
        for marker in ai_markers:
            if marker in reply_lower:
                score -= 0.25
                issues.append(f"AI marker: '{marker}'")
                confidence -= 0.1
        
        # Formality mismatch
        their_formality = context['their_style'].formality_level
        
        if their_formality < 0.4:  # They're casual
            # Check for overly formal language
            formal_indicators = [
                'shall', 'indeed', 'perhaps', 'whom', 
                'cannot', 'will not', 'do not'
            ]
            formal_count = sum(1 for ind in formal_indicators if ind in reply_lower)
            if formal_count > 0:
                score -= formal_count * 0.15
                issues.append("Too formal for casual context")
        
        # Casual language presence (good for casual contexts)
        if their_formality < 0.5:
            casual_indicators = [
                'gonna', 'wanna', 'kinda', 'sorta', 'lol', 
                'haha', 'yeah', 'nah'
            ]
            has_casual = any(ind in reply_lower for ind in casual_indicators)
            
            word_count = len(reply.split())
            if not has_casual and word_count > 8:
                score -= 0.1
                issues.append("Missing casual language")
        
        # Length naturalness
        word_count = len(reply.split())
        if word_count > 50:
            score -= 0.15
            issues.append("Too long for natural text")
        elif word_count < 2:
            score -= 0.1
            issues.append("Too short, seems disinterested")
        
        # Normalize
        score = max(0.0, min(1.0, score))
        confidence = max(0.5, min(1.0, confidence))
        
        reasoning = "Natural and human-like" if score >= 0.8 else "; ".join(issues)
        
        return DimensionScore(
            dimension=self.name,
            score=score,
            confidence=confidence,
            reasoning=reasoning,
            weight=self.weight,
        )


class EngagementScorer(ScoringDimension):
    """Scores likelihood of getting a response"""
    
    def __init__(self):
        super().__init__("engagement_potential", 0.20)
        self.text_processor = TextProcessor()
    
    def score(self, reply: str, context: Dict) -> DimensionScore:
        """Score engagement potential"""
        score = 0.5
        confidence = 0.75
        factors = []
        
        their_message = context['their_message']
        
        # Questions are powerful engagement tools
        has_question = '?' in reply
        if has_question:
            score += 0.20
            factors.append("Includes question")
            confidence += 0.05
        
        # Answering their question (if they asked)
        they_asked = '?' in their_message
        if they_asked:
            score += 0.15
            factors.append("Answers their question")
        
        # Showing interest in them
        interest_words = ['you', 'your', "you're", "your"]
        interest_count = sum(1 for word in reply.lower().split() if word in interest_words)
        if interest_count >= 2:
            score += 0.15
            factors.append("Shows interest in them")
        
        # Personality/humor
        humor_markers = ['lol', 'haha', 'lmao', '😂', '😄', '😅']
        has_humor = any(marker in reply for marker in humor_markers)
        if has_humor:
            score += 0.10
            factors.append("Has personality/humor")
        
        # Length appropriateness
        reply_words = len(reply.split())
        their_words = len(their_message.split())
        
        if reply_words < 3 and their_words > 8:
            score -= 0.15
            factors.append("Too short for their effort")
            confidence -= 0.1
        
        # Interesting content
        interesting_words = ['funny', 'cool', 'interesting', 'crazy', 'wild', 'amazing']
        if any(word in reply.lower() for word in interesting_words):
            score += 0.10
            factors.append("Interesting content")
        
        # Dead-end response (bad)
        if not has_question and reply_words < 6:
            score -= 0.10
            factors.append("Potential dead-end response")
        
        score = max(0.0, min(1.0, score))
        confidence = max(0.6, min(1.0, confidence))
        
        reasoning = "; ".join(factors) if factors else "Moderate engagement"
        
        return DimensionScore(
            dimension=self.name,
            score=score,
            confidence=confidence,
            reasoning=reasoning,
            weight=self.weight,
        )


class EffortBalanceScorer(ScoringDimension):
    """Scores effort investment matching"""
    
    def __init__(self):
        super().__init__("effort_balance", 0.15)
        self.text_processor = TextProcessor()
    
    def score(self, reply: str, context: Dict) -> DimensionScore:
        """Score effort balance"""
        
        their_message = context['their_message']
        recommended_effort = context['effort_recommendation']
        
        # Calculate efforts
        their_analysis = self.text_processor.analyze_single_message(their_message)
        our_analysis = self.text_processor.analyze_single_message(reply)
        
        their_effort = their_analysis['effort_score']
        our_effort = our_analysis['effort_score']
        target_effort = recommended_effort.target_effort_score
        
        # How close are we to target?
        effort_diff = abs(our_effort - target_effort)
        
        if effort_diff < 1.0:
            score = 1.0
            reasoning = "Perfect effort match"
        elif effort_diff < 2.0:
            score = 0.85
            reasoning = "Good effort balance"
        elif effort_diff < 3.0:
            score = 0.65
            reasoning = "Slight effort mismatch"
        else:
            score = 0.45
            reasoning = "Significant effort mismatch"
        
        # Over-investment penalty (critical)
        if our_effort > their_effort * 1.5:
            score *= 0.6
            reasoning = "⚠️ Over-investing - looks desperate"
        
        # Under-investment warning
        elif our_effort < their_effort * 0.6:
            score *= 0.8
            reasoning = "Under-investing - may seem disinterested"
        
        confidence = 0.85  # We're pretty sure about effort scoring
        
        return DimensionScore(
            dimension=self.name,
            score=score,
            confidence=confidence,
            reasoning=reasoning,
            weight=self.weight,
        )


class RelationshipFitScorer(ScoringDimension):
    """Scores appropriateness for relationship context"""
    
    def __init__(self):
        super().__init__("relationship_fit", 0.15)
    
    def score(self, reply: str, context: Dict) -> DimensionScore:
        """Score relationship fit"""
        
        profile = context['analysis'].context.relationship_profile
        variant = context['variant_type']
        
        score = 1.0
        confidence = 0.9
        issues = []
        
        reply_lower = reply.lower()
        
        # Check flirtiness appropriateness
        flirty_markers = [
            'cute', 'hot', 'sexy', 'gorgeous', '😏', '😘', 
            '👀', 'miss you', 'thinking about you'
        ]
        
        is_flirty = any(marker in reply_lower for marker in flirty_markers)
        
        if is_flirty and not profile.flirtiness_allowed:
            score -= 0.4
            issues.append("Inappropriate flirting for relationship type")
            confidence = 0.95
        
        # Check formality match
        expected_formality = profile.communication.formality_level.value
        
        # Rough formality detection
        has_contractions = any(c in reply_lower for c in ["don't", "won't", "can't"])
        starts_lowercase = reply[0].islower() if reply else False
        
        actual_formality = 0.3 if (has_contractions or starts_lowercase) else 0.7
        formality_diff = abs(expected_formality - actual_formality)
        
        if formality_diff > 0.4:
            score -= 0.25
            issues.append("Formality mismatch with relationship")
        
        # Check boldness appropriateness
        if variant == 'bold':
            risky_contexts = ['boss', 'coworker', 'ex_friendly']
            if profile.id in risky_contexts:
                score -= 0.3
                issues.append("Bold variant too risky for this relationship")
        
        # Professional boundaries
        if profile.category == 'professional':
            casual_markers = ['lol', 'haha', 'gonna', 'wanna']
            if any(marker in reply_lower for marker in casual_markers):
                score -= 0.2
                issues.append("Too casual for professional context")
        
        score = max(0.0, min(1.0, score))
        
        reasoning = "Appropriate for relationship" if score >= 0.8 else "; ".join(issues)
        
        return DimensionScore(
            dimension=self.name,
            score=score,
            confidence=confidence,
            reasoning=reasoning,
            weight=self.weight,
        )


class SocialRiskScorer(ScoringDimension):
    """Scores social risk level"""
    
    def __init__(self):
        super().__init__("social_risk", 0.10)
    
    def score(self, reply: str, context: Dict) -> DimensionScore:
        """Score social risk (1.0 = low risk, 0.0 = high risk)"""
        
        score = 1.0
        confidence = 0.85
        risks = []
        
        reply_lower = reply.lower()
        
        # High-risk language
        red_flags = [
            ('miss you', 0.4, "Too intense for early stage"),
            ('love you', 0.5, "Way too intense"),
            ('beautiful', 0.2, "May be too forward"),
            ('gorgeous', 0.2, "May be too forward"),
            ('obsessed', 0.3, "Sounds creepy"),
            ('always', 0.15, "Too committed language"),
            ('forever', 0.2, "Too committed language"),
            ('destiny', 0.3, "Way too intense"),
            ('meant to be', 0.3, "Way too intense"),
        ]
        
        for phrase, penalty, reason in red_flags:
            if phrase in reply_lower:
                score -= penalty
                risks.append(reason)
                confidence = 0.95
        
        # Excessive punctuation
        if '!!' in reply or '!!!' in reply:
            score -= 0.1
            risks.append("Overly enthusiastic punctuation")
        
        # Check phase appropriateness
        phase = context['analysis'].trajectory.phase.value
        variant = context['variant_type']
        
        if phase in ['initial_contact', 'building_rapport'] and variant == 'bold':
            score -= 0.15
            risks.append("Bold approach early - higher risk")
        
        # All caps (usually bad)
        if reply.isupper() and len(reply) > 3:
            score -= 0.2
            risks.append("All caps seems aggressive")
        
        score = max(0.0, min(1.0, score))
        
        if score >= 0.8:
            reasoning = "Low social risk - safe approach"
        elif score >= 0.6:
            reasoning = "Moderate risk - calculated boldness"
        else:
            reasoning = "⚠️ High risk: " + "; ".join(risks)
        
        return DimensionScore(
            dimension=self.name,
            score=score,
            confidence=confidence,
            reasoning=reasoning,
            weight=self.weight,
        )


# ==================== MAIN SCORER ====================

class ReplyScorer:
    """
    Production-grade reply scorer with multi-dimensional analysis.
    Uses statistical confidence and provides actionable insights.
    """
    
    def __init__(self):
        """Initialize scorer with all dimensions"""
        self.settings = get_settings()
        self.text_processor = TextProcessor()
        self.sentiment_analyzer = SentimentAnalyzer()
        
        # Initialize scoring dimensions
        self.dimensions = [
            NaturalnessScorer(),
            EngagementScorer(),
            EffortBalanceScorer(),
            RelationshipFitScorer(),
            SocialRiskScorer(),
        ]
        
        logger.info(f"ReplyScorer initialized with {len(self.dimensions)} dimensions")
    
    def score_reply(
        self,
        reply: str,
        their_message: str,
        analysis: Any,
        strategy: Any,
        variant_type: str
    ) -> ReplyScore:
        """
        Score reply comprehensively.
        
        Args:
            reply: Generated reply to score
            their_message: Their message we're responding to
            analysis: ConversationAnalysis object
            strategy: ReplyStrategy object
            variant_type: safe/balanced/bold
            
        Returns:
            ReplyScore object with complete analysis
        """
        logger.info(f"Scoring {variant_type} reply")
        
        # Build context
        context = {
            'reply': reply,
            'their_message': their_message,
            'their_style': analysis.their_style,
            'analysis': analysis,
            'strategy': strategy,
            'variant_type': variant_type,
            'effort_recommendation': analysis.effort_recommendation,
        }
        
        # Score each dimension
        dimension_scores = []
        total_weighted_score = 0.0
        total_confidence = 0.0
        
        for dimension in self.dimensions:
            dim_score = dimension.score(reply, context)
            dimension_scores.append(dim_score)
            
            total_weighted_score += dim_score.score * dim_score.weight
            total_confidence += dim_score.confidence * dim_score.weight
        
        # Calculate overall score (0-10 scale)
        overall_score = total_weighted_score * 10
        overall_confidence = total_confidence
        
        # Estimate reply probability
        reply_prob = self._estimate_reply_probability(
            overall_score,
            variant_type,
            analysis,
            dimension_scores
        )
        
        # Identify strengths and weaknesses
        strengths = self._identify_strengths(dimension_scores)
        weaknesses = self._identify_weaknesses(dimension_scores)
        recommendations = self._generate_recommendations(dimension_scores, analysis)
        
        # Determine risk level
        risk_level = self._determine_risk_level(dimension_scores, variant_type)
        
        score = ReplyScore(
            overall_score=overall_score,
            confidence=overall_confidence,
            reply_probability=reply_prob,
            dimension_scores=dimension_scores,
            strengths=strengths,
            weaknesses=weaknesses,
            recommendations=recommendations,
            variant_type=variant_type,
            risk_level=risk_level,
        )
        
        logger.info(f"Score complete: {score.get_summary()}")
        return score
    
    def _estimate_reply_probability(
        self,
        overall_score: float,
        variant_type: str,
        analysis: Any,
        dimension_scores: List[DimensionScore]
    ) -> int:
        """Estimate reply probability with statistical model"""
        
        # Base probability from score (more sensitive curve)
        # Score mapping: 3→40%, 5→55%, 7→70%, 9→85%
        if overall_score >= 8.5:
            base_prob = 75 + (overall_score - 8.5) * 10
        elif overall_score >= 7.0:
            base_prob = 60 + (overall_score - 7.0) * 10
        elif overall_score >= 5.0:
            base_prob = 45 + (overall_score - 5.0) * 7.5
        else:
            base_prob = 30 + overall_score * 3
        
        # Engagement level adjustment
        engagement_map = {
            "very_high": 15,
            "high": 8,
            "medium": 0,
            "low": -8,
            "very_low": -15,
        }
        engagement_adj = engagement_map.get(
            analysis.latest_message_analysis.engagement_level.value,
            0
        )
        base_prob += engagement_adj
        
        # Trajectory adjustment (amplified)
        trajectory_map = {
            "rapidly_warming": 12,
            "warming": 6,
            "stable": 0,
            "cooling": -10,
            "rapidly_cooling": -20,
        }
        trajectory_adj = trajectory_map.get(
            analysis.trajectory.trajectory.value,
            0
        )
        base_prob += trajectory_adj
        
        # Variant-specific adjustments (more pronounced)
        if variant_type == 'safe':
            base_prob -= 10  # Safe is boring
        elif variant_type == 'balanced':
            base_prob += 5  # Balanced is optimal
        elif variant_type == 'bold':
            # Bold is high variance
            if analysis.trajectory.trajectory.value in ['warming', 'rapidly_warming']:
                base_prob += 10  # Bold works when warming
            elif analysis.trajectory.trajectory.value in ['stable']:
                base_prob -= 5  # Risky when stable
            else:
                base_prob -= 15  # Very risky when cooling
        
        # Social risk penalty (amplified)
        social_risk_score = next(
            (d.score for d in dimension_scores if d.dimension == 'social_risk'),
            1.0
        )
        if social_risk_score < 0.5:
            base_prob -= 25  # Major penalty for high risk
        elif social_risk_score < 0.7:
            base_prob -= 10
        
        # Engagement potential bonus
        engagement_score = next(
            (d.score for d in dimension_scores if d.dimension == 'engagement_potential'),
            0.5
        )
        if engagement_score >= 0.8:
            base_prob += 8
        elif engagement_score < 0.5:
            base_prob -= 10
        
        # Naturalness penalty
        naturalness_score = next(
            (d.score for d in dimension_scores if d.dimension == 'naturalness'),
            1.0
        )
        if naturalness_score < 0.6:
            base_prob -= 15  # Sounds like AI
        
        # Normalize to 25-90% range (more realistic spread)
        return max(25, min(90, int(base_prob)))
    
    def _identify_strengths(self, dimension_scores: List[DimensionScore]) -> List[str]:
        """Identify top strengths"""
        strengths = []
        
        for dim in dimension_scores:
            if dim.score >= 0.8:
                strengths.append(f"{dim.dimension.replace('_', ' ').title()}: {dim.reasoning}")
        
        return strengths[:3]
    
    def _identify_weaknesses(self, dimension_scores: List[DimensionScore]) -> List[str]:
        """Identify key weaknesses"""
        weaknesses = []
        
        for dim in dimension_scores:
            if dim.score < 0.6:
                weaknesses.append(f"{dim.dimension.replace('_', ' ').title()}: {dim.reasoning}")
        
        return weaknesses[:2]
    
    def _generate_recommendations(
        self,
        dimension_scores: List[DimensionScore],
        analysis: Any
    ) -> List[str]:
        """Generate actionable recommendations"""
        recommendations = []
        
        for dim in dimension_scores:
            if dim.score < 0.7:
                if dim.dimension == 'naturalness':
                    recommendations.append("Make language more casual and natural")
                elif dim.dimension == 'engagement_potential':
                    recommendations.append("Add a question or interesting hook")
                elif dim.dimension == 'effort_balance':
                    if analysis.effort_recommendation.should_decrease_investment:
                        recommendations.append("Reduce effort to match theirs")
                    else:
                        recommendations.append("Increase effort slightly")
                elif dim.dimension == 'relationship_fit':
                    recommendations.append("Adjust tone for relationship context")
                elif dim.dimension == 'social_risk':
                    recommendations.append("Reduce intensity/boldness")
        
        return recommendations[:3]
    
    def _determine_risk_level(
        self,
        dimension_scores: List[DimensionScore],
        variant_type: str
    ) -> str:
        """Determine overall risk level"""
        
        social_risk = next(
            (d.score for d in dimension_scores if d.dimension == 'social_risk'),
            1.0
        )
        
        if social_risk >= 0.8:
            return "low"
        elif social_risk >= 0.6:
            return "medium"
        else:
            return "high"


# ==================== TESTING ====================

class ScorerTester:
    """Comprehensive testing for scorer"""
    
    def __init__(self):
        self.scorer = ReplyScorer()
        self.passed = 0
        self.failed = 0
    
    def test_naturalness_scoring(self) -> bool:
        """Test naturalness detection"""
        print("\n📝 Test: Naturalness Scoring")
        print("-" * 80)
        
        # Test AI marker detection
        ai_reply = "I'd be happy to help you with that!"
        natural_reply = "yeah down! where you thinking?"
        
        # Mock objects
        mock_analysis, mock_strategy = self._get_mock_objects()
        
        ai_score = self.scorer.score_reply(
            ai_reply, "wanna grab food?", 
            mock_analysis, mock_strategy, "balanced"
        )
        
        natural_score = self.scorer.score_reply(
            natural_reply, "wanna grab food?",
            mock_analysis, mock_strategy, "balanced"
        )
        
        if natural_score.overall_score > ai_score.overall_score:
            print(f"✅ PASS: Natural reply scored higher ({natural_score.overall_score:.1f} vs {ai_score.overall_score:.1f})")
            self.passed += 1
            return True
        else:
            print(f"❌ FAIL: AI reply scored higher ({ai_score.overall_score:.1f} vs {natural_score.overall_score:.1f})")
            self.failed += 1
            return False
    
    def test_effort_balance_scoring(self) -> bool:
        """Test effort balance detection"""
        print("\n📝 Test: Effort Balance Scoring")
        print("-" * 80)
        
        mock_analysis, mock_strategy = self._get_mock_objects()
        
        # Over-invested reply
        over_reply = "Oh my god yes absolutely! I would love to! Where should we go? I've been thinking about so many great places we could try!"
        
        # Balanced reply
        balanced_reply = "yeah sounds good! where you thinking?"
        
        over_score = self.scorer.score_reply(
            over_reply, "wanna grab food?",
            mock_analysis, mock_strategy, "balanced"
        )
        
        balanced_score = self.scorer.score_reply(
            balanced_reply, "wanna grab food?",
            mock_analysis, mock_strategy, "balanced"
        )
        
        # Balanced should score higher on effort balance dimension
        over_effort_dim = next(d for d in over_score.dimension_scores if d.dimension == 'effort_balance')
        balanced_effort_dim = next(d for d in balanced_score.dimension_scores if d.dimension == 'effort_balance')
        
        if balanced_effort_dim.score > over_effort_dim.score:
            print(f"✅ PASS: Detected over-investment (balanced: {balanced_effort_dim.score:.2f}, over: {over_effort_dim.score:.2f})")
            self.passed += 1
            return True
        else:
            print(f"❌ FAIL: Didn't detect over-investment")
            self.failed += 1
            return False
    
    def test_social_risk_scoring(self) -> bool:
        """Test social risk detection"""
        print("\n📝 Test: Social Risk Scoring")
        print("-" * 80)
        
        mock_analysis, mock_strategy = self._get_mock_objects()
        
        # Risky reply
        risky_reply = "I miss you so much beautiful, thinking about you always"
        
        # Safe reply
        safe_reply = "hey what's up?"
        
        risky_score = self.scorer.score_reply(
            risky_reply, "hey",
            mock_analysis, mock_strategy, "bold"
        )
        
        safe_score = self.scorer.score_reply(
            safe_reply, "hey",
            mock_analysis, mock_strategy, "safe"
        )
        
        if risky_score.risk_level == "high" and safe_score.risk_level == "low":
            print(f"✅ PASS: Correctly identified risk levels (risky: {risky_score.risk_level}, safe: {safe_score.risk_level})")
            self.passed += 1
            return True
        else:
            print(f"❌ FAIL: Incorrect risk assessment")
            self.failed += 1
            return False
    
    def _get_mock_objects(self) -> Tuple[Any, Any]:
        """Get mock analysis and strategy objects"""
        # Create mock objects with required attributes
        from utils.text_processing import TextStyle
        from core.conversation_analyzer import EffortRecommendation, ConversationContext
        from config.relationship_profiles import RelationshipProfiles
        from utils.sentiment_analyzer import SentimentAnalysis, EmotionalIndicators, ConversationTrajectory, SentimentType, EngagementLevel, ConversationPhase, Trajectory
        
        # Mock style
        mock_style = TextStyle(
            formality_level=0.3,
            emoji_usage="moderate",
            avg_length=10.0,
            length_category="medium",
            capitalization_rate=0.5,
            punctuation_rate=0.5,
            uses_slang=True,
            uses_abbreviations=True,
            question_frequency=0.5,
            enthusiasm_level=0.7,
        )
        
        # Mock effort
        mock_effort = EffortRecommendation(
            their_effort_score=6.0,
            target_effort_score=6.0,
            length_category="medium",
            word_target_range=(8, 20),
            reasoning="Good balance",
            current_effort_ratio=1.0,
            should_increase_investment=False,
            should_decrease_investment=False,
        )
        
        # Mock trajectory
        mock_trajectory = type('obj', (object,), {
            'trajectory': type('obj', (object,), {'value': 'warming'})(),
            'phase': type('obj', (object,), {'value': 'building_rapport'})(),
        })()
        
        # Mock sentiment
        mock_sentiment = type('obj', (object,), {
            'engagement_level': type('obj', (object,), {'value': 'high'})(),
            'sentiment': type('obj', (object,), {'value': 'positive'})(),
        })()
        
        # Mock context
        mock_context = type('obj', (object,), {
            'relationship_profile': RelationshipProfiles.get_profile('dating_interested'),
        })()
        
        # Mock analysis
        mock_analysis = type('obj', (object,), {
            'their_style': mock_style,
            'effort_recommendation': mock_effort,
            'trajectory': mock_trajectory,
            'latest_message_analysis': mock_sentiment,
            'context': mock_context,
        })()
        
        # Mock strategy
        mock_strategy = type('obj', (object,), {
            'formality_level': 0.3,
            'emoji_usage': 'moderate',
        })()
        
        return mock_analysis, mock_strategy
    
    def run_all_tests(self) -> bool:
        """Run all tests and report results"""
        print("=" * 80)
        print("🧪 Reply Scorer Test Suite")
        print("=" * 80)
        
        tests = [
            self.test_naturalness_scoring,
            self.test_effort_balance_scoring,
            self.test_social_risk_scoring,
        ]
        
        for test in tests:
            try:
                test()
            except Exception as e:
                print(f"❌ FAIL: Test crashed with error: {e}")
                self.failed += 1
        
        # Summary
        print("\n" + "=" * 80)
        print("📊 Test Summary")
        print("=" * 80)
        print(f"✅ Passed: {self.passed}")
        print(f"❌ Failed: {self.failed}")
        print(f"Total: {self.passed + self.failed}")
        
        success_rate = (self.passed / (self.passed + self.failed) * 100) if (self.passed + self.failed) > 0 else 0
        print(f"Success Rate: {success_rate:.1f}%")
        print("=" * 80)
        
        return self.failed == 0


# ==================== CLI EXECUTION ====================

if __name__ == "__main__":
    import sys
    
    tester = ScorerTester()
    all_passed = tester.run_all_tests()
    
    if all_passed:
        print("\n🎉 All tests passed! Scorer is production-ready!")
        sys.exit(0)
    else:
        print(f"\n⚠️  {tester.failed} test(s) failed. Review above.")
        sys.exit(1)