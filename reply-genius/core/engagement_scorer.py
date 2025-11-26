"""
Engagement Scorer - Predict Response Probability
Ensures messages actually get responses from real people
"""

import re
from typing import Dict, List, Tuple, Any
from dataclasses import dataclass
import logging

logger = logging.getLogger(__name__)


@dataclass
class EngagementScore:
    """Engagement scoring result"""
    response_probability: int  # 0-100%
    engagement_score: float  # 0-10
    hooks: List[str]
    red_flags: List[str]
    suggestions: List[str]
    breakdown: Dict[str, float]


class EngagementScorer:
    """
    Score messages for engagement and response probability.
    Research-backed scoring to predict if message will get a response.
    """
    
    def __init__(self):
        # Patterns that kill engagement
        self.generic_greetings = [
            r'^hey+\s*$',
            r'^hi+\s*$',
            r'^hello+\s*$',
            r'^what\'?s up\??$',
            r'^how are you\??$',
            r'^how\'?s it going\??$',
            r'^sup+\s*$'
        ]
        
        # Positive engagement signals
        self.hook_patterns = {
            'question': r'\?',
            'personal_reference': r'\b(remember|recall|you (said|told|mentioned))\b',
            'curiosity': r'\b(guess what|you (won\'t|wont) believe|crazy|wild|interesting)\b',
            'urgency': r'\b(quick|real quick|urgent|asap|important|need)\b',
            'callback': r'\b(that (thing|time)|last (time|week)|earlier)\b',
            'shared_experience': r'\b(we|us|our|both)\b',
            'value': r'\b(found|saw|thought of you|reminded me)\b'
        }
    
    def score_message(
        self,
        message: str,
        their_message: str = "",
        relationship_description: str = "",
        conversation_history: str = ""
    ) -> EngagementScore:
        """
        Score message for engagement and response probability.
        
        Args:
            message: The message to score
            their_message: What they said
            relationship_description: Context about the relationship
            conversation_history: Previous conversation
            
        Returns:
            EngagementScore with probability and suggestions
        """
        
        message_lower = message.lower().strip()
        
        # Initialize scoring
        scores = {
            'hooks': 0.0,
            'personalization': 0.0,
            'specificity': 0.0,
            'emotional_energy': 0.0,
            'length': 0.0
        }
        
        hooks = []
        red_flags = []
        suggestions = []
        
        # 1. Check for generic killers (massive penalty)
        is_generic = self._is_generic(message_lower)
        if is_generic:
            red_flags.append("Generic greeting - high ignore probability")
            suggestions.append("Add a specific hook or personal reference")
            scores['specificity'] = 0.0
        else:
            scores['specificity'] = 3.0
        
        # 2. Detect hooks
        detected_hooks = self._detect_hooks(message)
        if detected_hooks:
            hooks.extend(detected_hooks)
            scores['hooks'] = min(4.0, len(detected_hooks) * 1.5)
        else:
            red_flags.append("No compelling hook or question")
            suggestions.append("Add a question or curiosity element")
        
        # 3. Personalization check
        personalization_score = self._score_personalization(
            message, 
            relationship_description,
            their_message
        )
        scores['personalization'] = personalization_score
        
        if personalization_score < 1.0:
            red_flags.append("Not personalized - feels mass-sent")
            suggestions.append("Reference something specific about them")
        
        # 4. Emotional energy
        energy_score = self._score_emotional_energy(message)
        scores['emotional_energy'] = energy_score
        
        if energy_score < 1.0:
            red_flags.append("Flat energy - boring tone")
            suggestions.append("Add excitement, humor, or intrigue")
        
        # 5. Length appropriateness
        word_count = len(message.split())
        if 5 <= word_count <= 30:
            scores['length'] = 1.0
        elif word_count < 5:
            red_flags.append("Too short - seems low effort")
            scores['length'] = 0.5
        else:
            red_flags.append("Too long - may not be read")
            scores['length'] = 0.5
        
        # Calculate overall engagement score (0-10)
        engagement_score = sum(scores.values())
        
        # Calculate response probability (0-100%)
        # Base probability
        probability = 20  # Everyone starts at 20%
        
        # Hooks boost
        probability += len(hooks) * 15
        
        # Personalization boost
        probability += int(scores['personalization'] * 10)
        
        # Specificity boost
        probability += int(scores['specificity'] * 8)
        
        # Generic penalty (severe)
        if is_generic:
            probability -= 30
        
        # Red flags penalty
        probability -= len(red_flags) * 10
        
        # Cap at 0-100
        probability = max(0, min(100, probability))
        
        # Generate suggestions if low
        if probability < 50:
            if not hooks:
                suggestions.append("Add a compelling question about their interests")
            if scores['personalization'] < 2.0:
                suggestions.append("Reference your shared context or relationship")
            if '?' not in message:
                suggestions.append("Include a question to encourage response")
        
        logger.info(f"Engagement: {engagement_score:.1f}/10, Response prob: {probability}%")
        
        return EngagementScore(
            response_probability=probability,
            engagement_score=engagement_score,
            hooks=hooks,
            red_flags=red_flags,
            suggestions=suggestions,
            breakdown=scores
        )
    
    def _is_generic(self, message_lower: str) -> bool:
        """Check if message is a generic greeting"""
        for pattern in self.generic_greetings:
            if re.match(pattern, message_lower):
                return True
        
        # Check for very generic phrases
        generic_phrases = [
            'how are you',
            'what are you doing',
            'how is it going',
            'how you doing'
        ]
        
        for phrase in generic_phrases:
            if message_lower.strip() == phrase or message_lower.strip() == phrase + '?':
                return True
        
        return False
    
    def _detect_hooks(self, message: str) -> List[str]:
        """Detect engagement hooks in message"""
        hooks = []
        
        for hook_type, pattern in self.hook_patterns.items():
            if re.search(pattern, message, re.IGNORECASE):
                hooks.append(hook_type)
        
        return hooks
    
    def _score_personalization(
        self,
        message: str,
        relationship_description: str,
        their_message: str
    ) -> float:
        """Score how personalized the message is"""
        score = 0.0
        
        # Check if uses relationship context
        if relationship_description:
            # Look for specific references that could come from description
            # (This is a heuristic - in practice, would need more sophisticated matching)
            if len(message.split()) > 8:  # Longer messages more likely to be specific
                score += 1.0
        
        # Check if responds to their specific message
        if their_message:
            # If message references words from their message
            their_words = set(their_message.lower().split())
            message_words = set(message.lower().split())
            overlap = their_words & message_words
            if len(overlap) > 2:  # Some word overlap suggests relevance
                score += 1.0
        
        # Check for personal pronouns (you, your)
        personal_pronouns = len(re.findall(r'\b(you|your|you\'re)\b', message, re.IGNORECASE))
        score += min(1.0, personal_pronouns * 0.3)
        
        return min(3.0, score)
    
    def _score_emotional_energy(self, message: str) -> float:
        """Score emotional energy and engagement"""
        score = 0.0
        
        # Exclamation marks (excitement)
        exclamations = message.count('!')
        score += min(1.0, exclamations * 0.5)
        
        # Emojis (emotional expression)
        emoji_count = sum(1 for c in message if ord(c) > 127000)
        score += min(1.0, emoji_count * 0.3)
        
        # Casual language (energy words)
        energy_words = ['lol', 'haha', 'omg', 'wow', 'damn', 'crazy', 'wild', 'dude', 'bro', 'yo']
        for word in energy_words:
            if word in message.lower():
                score += 0.3
        
        # Multiple punctuation (enthusiasm)
        if re.search(r'[!?]{2,}', message):
            score += 0.5
        
        return min(2.0, score)


# Quick test
if __name__ == "__main__":
    scorer = EngagementScorer()
    
    # Test messages
    test_cases = [
        ("hey what's up?", "Generic greeting"),
        ("yo did you end up trying that protein brand we talked about?", "Good hook"),
        ("i saw you posted about the new restaurant - how was it?", "Personal + question"),
    ]
    
    print("=" * 80)
    print("ENGAGEMENT SCORING TEST")
    print("=" * 80)
    
    for message, label in test_cases:
        result = scorer.score_message(message, relationship_description="Friend from gym")
        print(f"\n{label}:")
        print(f'  Message: "{message}"')
        print(f'  Response Probability: {result.response_probability}%')
        print(f'  Engagement Score: {result.engagement_score:.1f}/10')
        if result.hooks:
            print(f'  Hooks: {", ".join(result.hooks)}')
        if result.red_flags:
            print(f'  Red Flags: {", ".join(result.red_flags)}')
