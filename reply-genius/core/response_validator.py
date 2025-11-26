"""
Response Validator - Ensure replies are coherent and get responses
Validates: Length, context acknowledgment, coherence, hallucinations
"""

import re
from typing import Tuple, List, Dict
import logging

logger = logging.getLogger(__name__)


class ResponseValidator:
    """Validates generated responses for quality and coherence"""
    
    def __init__(self):
        # Generic phrases that get ignored
        self.generic_killers = [
            r'^hey+\s*$',
            r'^hi+\s*$', 
            r'^hello+\s*$',
            r'^what\'?s up\??$',
            r'^how are you\??$',
        ]
        
        # AI phrases to avoid
        self.ai_phrases = [
            "i appreciate",
            "i understand",
            "feel free to",
            "happy to help",
            "i'd be happy to",
            "that sounds interesting",
            "that sounds great",
            "let me know",
        ]
        
        # Filler words that make replies sound uncertain
        self.filler_words = [
            "kinda",
            "sorta",
            "or something",
            "i guess",
            "maybe",
            "perhaps",
        ]
        
        # Common hallucinations (places/events mentioned without context)
        self.hallucination_triggers = [
            "party", "event", "club", "bar", "restaurant",
            "lagos", "abuja", "nairobi", "accra",  # Common Nigerian cities
            "school", "university", "college",
            "wedding", "funeral", "ceremony"
        ]
    
    def validate_reply(
        self,
        reply: str,
        their_message: str,
        target_min_words: int = 5,
        target_max_words: int = 15,
        variant_type: str = "balanced"
    ) -> Tuple[bool, float, List[str]]:
        """
        Validate if reply is good enough to send.
        
        Returns:
            (is_valid, score, issues)
        """
        
        issues = []
        score = 10.0  # start perfect, deduct for problems
        
        reply_clean = reply.strip()
        word_count = len(reply_clean.split())
        
        # 1. Length check (CRITICAL)
        if word_count < 3:
            issues.append(f"Too short ({word_count} words)")
            score -= 5.0
        elif word_count > target_max_words * 1.5:
            issues.append(f"Way too long ({word_count} words, max {target_max_words})")
            score -= 4.0
        elif word_count > target_max_words:
            issues.append(f"Too long ({word_count} words, target {target_max_words})")
            score -= 2.0
        
        # 2. Check for generic greetings
        reply_lower = reply_clean.lower()
        for pattern in self.generic_killers:
            if re.match(pattern, reply_lower):
                issues.append("Generic greeting - will be ignored")
                score -= 6.0
                break
        
        # 3. Check for AI phrases
        ai_found = []
        for phrase in self.ai_phrases:
            if phrase in reply_lower:
                ai_found.append(phrase)
                score -= 2.0
        
        if ai_found:
            issues.append(f"AI phrases detected: {', '.join(ai_found[:2])}")
        
        # 4. Context acknowledgment check
        if not self._acknowledges_context(reply_clean, their_message):
            issues.append("Doesn't acknowledge their message")
            score -= 3.0
        
        # 5. Coherence check
        if not self._is_coherent(reply_clean):
            issues.append("Reply seems incoherent or rambling")
            score -= 4.0
        
        # 6. Multiple topic check (rambling)
        if self._has_multiple_topics(reply_clean):
            issues.append("Tries to cover too many topics")
            score -= 2.0
        
        # 7. NEW: Hallucination detection
        hallucinations = self._detect_hallucinations(reply_clean, their_message)
        if hallucinations:
            issues.append(f"Hallucination detected: {', '.join(hallucinations[:2])}")
            score -= 5.0  # Major penalty
        
        # 8. NEW: Filler word detection
        filler_count = self._count_filler_words(reply_clean)
        if filler_count > 2:
            issues.append(f"Too many filler words ({filler_count})")
            score -= 2.0
        elif filler_count > 0:
            score -= 0.5  # Minor penalty for some fillers
        
        # Determine if valid (score > 5.0 means acceptable)
        is_valid = score >= 5.0 and len(issues) < 3
        
        if not is_valid:
            logger.warning(f"❌ Reply validation failed: score={score:.1f}/10")
            for issue in issues:
                logger.warning(f"   - {issue}")
        else:
            logger.info(f"✅ Reply validation passed: score={score:.1f}/10")
        
        return is_valid, score, issues
    
    def _acknowledges_context(self, reply: str, their_message: str) -> bool:
        """Check if reply acknowledges what they said"""
        
        # Extract key words from their message
        their_words = set(their_message.lower().split())
        reply_words = set(reply.lower().split())
        
        # Common acknowledgment words
        acknowledgments = {
            'yeah', 'yes', 'no', 'nah', 'true', 'fair', 'same',
            'cool', 'nice', 'good', 'haha', 'lol', 'oh', 'wait',
            'really', 'wow', 'damn', 'yep', 'nope'
        }
        
        # Check for direct acknowledgment
        if acknowledgments & reply_words:
            return True
        
        # Check for word overlap (referencing what they said)
        meaningful_words = their_words - {'a', 'the', 'to', 'is', 'are', 'i', 'you', 'it'}
        overlap = meaningful_words & reply_words
        
        if len(overlap) >= 1:
            return True
        
        # Check for question response pattern
        if '?' in their_message and not reply.startswith(('hey', 'hi', 'hello')):
            return True
        
        return False
    
    def _is_coherent(self, reply: str) -> bool:
        """Check if reply is coherent (not rambling nonsense)"""
        
        # Check for excessive run-on thoughts
        words = reply.split()
        
        # If it has more than 3 different conjunctions, it's probably rambling
        conjunctions = ['and', 'but', 'so', 'or', 'also', 'plus', 'then']
        conjunction_count = sum(1 for word in words if word.lower() in conjunctions)
        
        if conjunction_count > 3:
            return False
        
        # Check for weird punctuation patterns (multiple ... or !!!)
        if reply.count('...') > 2 or reply.count('!!!') > 0:
            return False
        
        # Check for extremely long sentence without punctuation
        if len(words) > 20 and '.' not in reply and '?' not in reply:
            return False
        
        return True
    
    def _has_multiple_topics(self, reply: str) -> bool:
        """Check if reply tries to cover multiple unrelated topics"""
        
        # Simple heuristic: count topic shifts
        # Indicators: "also", "btw", "by the way", "and", "oh", multiple questions
        
        topic_shifters = ['also', 'btw', 'by the way', 'oh and', 'and btw']
        shift_count = sum(1 for shifter in topic_shifters if shifter in reply.lower())
        
        # Count questions
        question_count = reply.count('?')
        
        # If multiple shifts OR multiple questions, likely multi-topic
        if shift_count >= 2 or question_count >= 3:
            return True
        
        return False
    
    def _detect_hallucinations(self, reply: str, their_message: str) -> List[str]:
        """
        Detect if reply mentions places/events not in the conversation.
        Returns list of hallucinated terms.
        """
        hallucinations = []
        reply_lower = reply.lower()
        their_lower = their_message.lower()
        
        for trigger in self.hallucination_triggers:
            if trigger in reply_lower and trigger not in their_lower:
                hallucinations.append(trigger)
        
        return hallucinations
    
    def _count_filler_words(self, reply: str) -> int:
        """Count filler words that make reply sound uncertain"""
        reply_lower = reply.lower()
        count = 0
        
        for filler in self.filler_words:
            count += reply_lower.count(filler)
        
        return count
    
    def enforce_length(
        self,
        reply: str,
        max_words: int
    ) -> str:
        """
        Enforce length by truncating at sentence boundary if too long.
        """
        words = reply.split()
        
        if len(words) <= max_words:
            return reply
        
        # Try to truncate at sentence boundary
        sentences = re.split(r'([.!?])\s+', reply)
        
        current_length = 0
        result = []
        
        for i in range(0, len(sentences), 2):
            sentence = sentences[i]
            punct = sentences[i + 1] if i + 1 < len(sentences) else ''
            
            sentence_words = len(sentence.split())
            
            if current_length + sentence_words <= max_words:
                result.append(sentence + punct)
                current_length += sentence_words
            else:
                break
        
        if result:
            return ''.join(result).strip()
        
        # Fallback: hard truncate at word boundary
        truncated = ' '.join(words[:max_words])
        logger.warning(f"Hard truncated reply from {len(words)} to {max_words} words")
        return truncated
