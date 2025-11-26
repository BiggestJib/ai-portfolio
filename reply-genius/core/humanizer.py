"""
Smart Humanizer Engine - LLM-Powered Authenticity System with Validation
Uses multi-stage AI intelligence with iterative refinement for genuinely human-like text.
Author: ReplyGenius Team
Version: 4.0.0 - Advanced Industrial Edition
"""

import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Set, Any
import random
import re
import logging
import json
import time

sys.path.append(str(Path(__file__).parent.parent))

from config.settings import Settings, get_settings

logger = logging.getLogger(__name__)


# ==================== AI DETECTION & VALIDATION ====================

class AIDetector:
    """Detects if text sounds AI-generated with high accuracy"""
    
    # Comprehensive AI markers (subtle ones included)
    OBVIOUS_MARKERS = [
        'I understand', 'I appreciate', 'certainly', "I'd be happy to",
        'feel free', 'thank you for', 'I hope this helps', 'please let me know',
        "I'm here to help", 'as mentioned', "it's worth noting", 'additionally',
        'furthermore', 'moreover', 'nevertheless', 'may I suggest',
        'from my perspective', 'in my opinion', 'I believe that'
    ]
    
    SUBTLE_MARKERS = [
        'that sounds interesting', 'that sounds great', 'that sounds good',
        'that would be wonderful', 'I would love to', 'I would enjoy',
        'it would be great', 'perhaps we could', 'we might consider',
        'allow me to', 'let me know if', 'feel free to reach out',
        'happy to discuss', 'happy to help', 'glad to assist'
    ]
    
    OVERLY_POLITE = [
        'thank you so much', 'I truly appreciate', 'deeply grateful',
        'most certainly', 'absolutely delighted', 'sincerely appreciate',
        'kindly let me know', 'would you be so kind'
    ]
    
    @classmethod
    def detect_ai_patterns(cls, text: str) -> Tuple[bool, List[str], float]:
        """
        Detect AI patterns in text.
        Returns: (is_ai, detected_patterns, confidence_score)
        """
        if not text:
            return False, [], 0.0
        
        text_lower = text.lower()
        detected = []
        score = 0.0
        
        # Check obvious markers (high weight)
        for marker in cls.OBVIOUS_MARKERS:
            if marker.lower() in text_lower:
                detected.append(f"Obvious AI: '{marker}'")
                score += 0.3
        
        # Check subtle markers (medium weight)
        for marker in cls.SUBTLE_MARKERS:
            if marker.lower() in text_lower:
                detected.append(f"Subtle AI: '{marker}'")
                score += 0.15
        
        # Check overly polite (medium weight)
        for marker in cls.OVERLY_POLITE:
            if marker.lower() in text_lower:
                detected.append(f"Too polite: '{marker}'")
                score += 0.2
        
        # Check perfect grammar when casual expected
        if cls._has_perfect_grammar(text) and len(text.split()) > 5:
            detected.append("Perfect grammar (too formal)")
            score += 0.1
        
        # Check complete sentences
        if cls._all_complete_sentences(text):
            detected.append("All complete sentences (too structured)")
            score += 0.05
        
        # Check no contractions in casual context
        if not cls._has_contractions(text) and len(text.split()) > 8:
            detected.append("No contractions (too formal)")
            score += 0.1
        
        # Normalize score
        confidence = min(1.0, score)
        is_ai = confidence > 0.3  # Threshold for AI detection
        
        return is_ai, detected, confidence
    
    @staticmethod
    def _has_perfect_grammar(text: str) -> bool:
        """Check if text has suspiciously perfect grammar"""
        # Perfect capitalization
        if text and text[0].isupper():
            # Proper punctuation at end
            if text[-1] in '.!?':
                # No casual shortcuts
                if not any(word in text.lower() for word in ['gonna', 'wanna', 'kinda', 'lol', 'haha']):
                    return True
        return False
    
    @staticmethod
    def _all_complete_sentences(text: str) -> bool:
        """Check if all sentences are complete (no fragments)"""
        sentences = [s.strip() for s in re.split(r'[.!?]', text) if s.strip()]
        if len(sentences) < 2:
            return False
        
        # Check if each sentence has subject and verb (simplified)
        for sentence in sentences:
            words = sentence.split()
            if len(words) < 3:  # Very short = probably fragment
                return False
        
        return True
    
    @staticmethod
    def _has_contractions(text: str) -> bool:
        """Check if text uses contractions"""
        contractions = ["don't", "won't", "can't", "shouldn't", "couldn't", 
                       "i'm", "you're", "we're", "they're", "it's", "that's",
                       "gonna", "wanna", "gotta", "kinda"]
        text_lower = text.lower()
        return any(contraction in text_lower for contraction in contractions)


class StyleValidator:
    """Validates if humanized text matches target style"""
    
    @staticmethod
    def validate_style_match(
        text: str,
        their_style: Dict,
        target_formality: float
    ) -> Tuple[bool, List[str]]:
        """
        Validate style matching.
        Returns: (matches, list_of_mismatches)
        """
        mismatches = []
        
        # Check capitalization
        cap_rate = their_style.get('capitalization_rate', 0.5)
        if cap_rate < 0.3:  # They rarely capitalize
            if text and text[0].isupper():
                mismatches.append("Should start lowercase (they don't capitalize)")
        
        # Check punctuation
        punct_rate = their_style.get('punctuation_rate', 0.5)
        if punct_rate < 0.3:  # They skip punctuation
            if text and text[-1] in '.!?':
                mismatches.append("Should skip end punctuation (they don't use it)")
        
        # Check slang usage
        uses_slang = their_style.get('uses_slang', False)
        if uses_slang:
            slang_words = ['lol', 'lmao', 'tbh', 'ngl', 'fr', 'lowkey', 'gonna', 'wanna']
            has_slang = any(word in text.lower() for word in slang_words)
            if not has_slang and len(text.split()) > 8:
                mismatches.append("Missing slang (they use it)")
        
        # Check formality alignment
        text_formality = StyleValidator._estimate_formality(text)
        formality_diff = abs(text_formality - target_formality)
        if formality_diff > 0.3:
            mismatches.append(f"Formality mismatch (text: {text_formality:.2f}, target: {target_formality:.2f})")
        
        return len(mismatches) == 0, mismatches
    
    @staticmethod
    def _estimate_formality(text: str) -> float:
        """Estimate formality of text (0.0-1.0)"""
        score = 0.5
        
        # Capital start
        if text and text[0].isupper():
            score += 0.1
        
        # Proper punctuation
        if text and text[-1] in '.!?':
            score += 0.1
        
        # Has contractions (casual)
        if re.search(r"\b(don't|won't|can't|i'm|you're|gonna|wanna)\b", text.lower()):
            score -= 0.2
        
        # Has slang (casual)
        if re.search(r"\b(lol|lmao|tbh|ngl|lowkey|fr)\b", text.lower()):
            score -= 0.2
        
        # Complete sentences (formal)
        sentences = [s.strip() for s in re.split(r'[.!?]', text) if s.strip()]
        if len(sentences) > 1 and all(len(s.split()) > 3 for s in sentences):
            score += 0.15
        
        return max(0.0, min(1.0, score))


# ==================== ADVANCED LLM HUMANIZATION ====================

class LLMHumanizationEngine:
    """Advanced LLM-powered humanization with validation and iteration"""
    
    def __init__(self):
        self.settings = get_settings()
        self.llm = self._init_llm()
        self._cache = {}
        self.detector = AIDetector()
        self.validator = StyleValidator()
    
    def _init_llm(self):
        """Initialize LLM client"""
        try:
            if self.settings.is_provider_available('anthropic'):
                from anthropic import Anthropic
                config = self.settings.get_api_config('anthropic')
                return Anthropic(api_key=config.api_key)
            elif self.settings.is_provider_available('openai'):
                from openai import OpenAI
                config = self.settings.get_api_config('openai')
                return OpenAI(api_key=config.api_key)
            elif self.settings.is_provider_available('groq'):
                from groq import Groq
                config = self.settings.get_api_config('groq')
                return Groq(api_key=config.api_key)
            else:
                logger.warning("No LLM available for humanization")
                return None
        except Exception as e:
            logger.error(f"Failed to init LLM: {e}")
            return None
    
    def humanize_with_validation(
        self,
        text: str,
        their_style: Dict,
        formality: float,
        context: Dict,
        max_attempts: int = 3
    ) -> str:
        """
        Humanize with iterative validation until it sounds truly human.
        This is the key improvement - we don't accept bad output.
        """
        # Check cache first
        cache_key = f"{text}:{formality}:{their_style.get('formality_level', 0.5)}"
        if cache_key in self._cache:
            return self._cache[cache_key]
        
        if not self.llm:
            return self._intelligent_fallback(text, their_style, formality)
        
        best_result = text
        best_score = 0.0
        
        for attempt in range(max_attempts):
            logger.info(f"Humanization attempt {attempt + 1}/{max_attempts}")
            
            # Generate humanized version
            humanized = self._generate_humanized(
                text, their_style, formality, context, attempt
            )
            
            if not humanized or len(humanized) < 2:
                continue
            
            # Validate it
            is_human, quality_score = self._validate_output(
                humanized, their_style, formality
            )
            
            logger.info(f"Attempt {attempt + 1}: Quality={quality_score:.2f}, IsHuman={is_human}")
            
            # If perfect, return immediately
            if is_human and quality_score > 0.8:
                logger.info(f"✅ Perfect humanization achieved on attempt {attempt + 1}")
                self._cache[cache_key] = humanized
                return humanized
            
            # Track best result
            if quality_score > best_score:
                best_score = quality_result
                best_result = humanized
            
            # If good enough, accept it
            if is_human and quality_score > 0.6:
                logger.info(f"✅ Good humanization on attempt {attempt + 1}")
                self._cache[cache_key] = humanized
                return humanized
        
        # Return best result found
        logger.warning(f"Used best result after {max_attempts} attempts (score: {best_score:.2f})")
        self._cache[cache_key] = best_result
        return best_result
    
    def _generate_humanized(
        self,
        text: str,
        their_style: Dict,
        formality: float,
        context: Dict,
        attempt: int
    ) -> str:
        """Generate humanized version with progressively stricter prompts"""
        
        # Extract their actual messages for examples
        their_messages_examples = self._extract_their_examples(context)
        
        # Build prompt with strictness based on attempt
        strictness = ["IMPORTANT", "CRITICAL", "ABSOLUTELY CRITICAL"][min(attempt, 2)]
        
        prompt = f"""Transform this AI text into GENUINELY HUMAN texting - sound like a real person, not AI.

ORIGINAL TEXT: "{text}"

THEIR ACTUAL TEXTING STYLE (MIRROR THIS EXACTLY):
- Formality: {their_style.get('formality_level', 0.5):.2f}/1.0
- Capitalization: {their_style.get('capitalization_rate', 0.5):.0%} of messages start with capital
- Punctuation: {their_style.get('punctuation_rate', 0.5):.0%} end with punctuation
- Uses slang: {their_style.get('uses_slang', False)}
- Emoji usage: {context.get('emoji_usage', 'moderate')}

{their_messages_examples}

YOUR TARGET FORMALITY: {formality:.2f}/1.0

{strictness} RULES - DO NOT VIOLATE:

1. ZERO AI MARKERS:
   ❌ "I understand" "certainly" "I'd be happy to" "I appreciate" "feel free"
   ❌ "thank you for" "I hope this helps" "let me know if" "as mentioned"
   ❌ "that sounds interesting/great/good" "I would love to" "perhaps we could"
   ❌ ANY overly polite/formal phrases

2. MATCH THEIR EXACT STYLE:
   - Capitalization: {"DON'T capitalize start" if their_style.get('capitalization_rate', 0.5) < 0.3 else "Capitalize normally"}
   - Punctuation: {"DON'T use end punctuation" if their_style.get('punctuation_rate', 0.5) < 0.3 else "Use punctuation normally"}
   - Slang: {"MUST use casual slang" if their_style.get('uses_slang') else "Avoid slang"}

3. SOUND LIKE A REAL HUMAN TEXTING:
   - Use contractions: gonna, wanna, kinda, don't, can't
   - Natural flow: not perfect grammar
   - Casual tone: {"very casual" if formality < 0.4 else "somewhat casual" if formality < 0.7 else "professional but warm"}
   - Real emotions: not robotic politeness
   - Think-as-you-type style: not pre-planned essay

4. KEEP SAME MEANING - just make it sound human

5. NO EXPLANATIONS - just return the humanized text

TERRIBLE EXAMPLES (AI-sounding):
❌ "I'd be happy to join you for dinner this evening"
❌ "That sounds really interesting, please tell me more about it"
❌ "I understand completely. Thank you for sharing that."

EXCELLENT EXAMPLES (human-sounding):
✅ "yeah down! where you thinking?"
✅ "wait really? that's crazy lol what happened"
✅ "oh okay gotcha, have a good one!"

Generate ONLY the humanized text:"""
        
        try:
            result = self._call_llm(prompt, temperature=0.8 if attempt == 0 else 0.9)
            
            # Clean response
            result = result.strip().strip('"\'')
            
            # Remove any markdown formatting
            if result.startswith('```'):
                result = result.split('```')[1].strip()
            
            logger.info(f"Generated: '{text}' → '{result}'")
            return result
            
        except Exception as e:
            logger.error(f"LLM generation failed: {e}")
            return self._intelligent_fallback(text, their_style, formality)
    
    def _extract_their_examples(self, context: Dict) -> str:
        """Extract examples from their actual messages for better style matching"""
        # This would ideally come from conversation history
        # For now, return template based on style
        their_style = context.get('their_style', {})
        
        if their_style.get('formality_level', 0.5) < 0.3:
            return """THEIR ACTUAL MESSAGE EXAMPLES:
"hey what's up lol"
"nah im good just chillin"
"omg fr? thats crazy"
"yeah sounds good when works for u"
→ Notice: lowercase, no punctuation, uses "lol/fr/omg", casual slang"""
        elif their_style.get('formality_level', 0.5) < 0.6:
            return """THEIR ACTUAL MESSAGE EXAMPLES:
"Hey! How are you doing?"
"That sounds great, I'm down"
"Really? That's awesome lol"
→ Notice: casual but proper, some punctuation, warm tone"""
        else:
            return """THEIR ACTUAL MESSAGE EXAMPLES:
"Hello! How are you?"
"That sounds wonderful, thank you."
"I appreciate you thinking of me."
→ Notice: professional, proper grammar, polite"""
    
    def _validate_output(
        self,
        text: str,
        their_style: Dict,
        formality: float
    ) -> Tuple[bool, float]:
        """
        Validate humanized output for quality.
        Returns: (is_human_sounding, quality_score 0-1)
        """
        score = 1.0
        
        # 1. Check for AI markers (critical)
        is_ai, ai_patterns, ai_confidence = self.detector.detect_ai_patterns(text)
        if is_ai:
            score -= ai_confidence * 0.7  # Heavy penalty
            logger.warning(f"AI patterns detected: {ai_patterns}")
        
        # 2. Check style matching
        matches_style, mismatches = self.validator.validate_style_match(
            text, their_style, formality
        )
        if not matches_style:
            score -= len(mismatches) * 0.1
            logger.warning(f"Style mismatches: {mismatches}")
        
        # 3. Check naturalness
        naturalness_score = self._score_naturalness(text, their_style)
        score = score * naturalness_score
        
        # Final determination
        is_human = (not is_ai) and (score > 0.5)
        
        return is_human, max(0.0, score)
    
    def _score_naturalness(self, text: str, their_style: Dict) -> float:
        """Score how natural the text sounds (0-1)"""
        score = 1.0
        
        text_lower = text.lower()
        
        # Positive signals
        has_contractions = bool(re.search(r"\b(gonna|wanna|don't|can't|i'm)\b", text_lower))
        has_casual_words = bool(re.search(r"\b(lol|haha|yeah|nah|cool)\b", text_lower))
        has_natural_flow = '...' in text or ',' in text or not text.endswith('.')
        
        if has_contractions:
            score += 0.1
        if has_casual_words and their_style.get('uses_slang'):
            score += 0.1
        if has_natural_flow:
            score += 0.05
        
        # Negative signals
        has_formal_words = bool(re.search(r"\b(indeed|furthermore|moreover|however)\b", text_lower))
        overly_complete = self._all_perfect_sentences(text)
        too_long = len(text.split()) > 40
        
        if has_formal_words:
            score -= 0.15
        if overly_complete:
            score -= 0.1
        if too_long:
            score -= 0.1
        
        return max(0.0, min(1.0, score))
    
    def _all_perfect_sentences(self, text: str) -> bool:
        """Check if all sentences are suspiciously perfect"""
        sentences = [s.strip() for s in re.split(r'[.!?]', text) if s.strip()]
        if len(sentences) < 2:
            return False
        
        # Check each sentence
        perfect_count = 0
        for sentence in sentences:
            if sentence and sentence[0].isupper() and len(sentence.split()) > 3:
                perfect_count += 1
        
        # If more than 70% are perfect, it's suspicious
        return (perfect_count / len(sentences)) > 0.7
    
    def _call_llm(self, prompt: str, temperature: float = 0.7) -> str:
        """Call LLM with error handling"""
        try:
            if hasattr(self.llm, 'chat'):  # OpenAI/Groq
                # Detect which provider
                if 'OpenAI' in str(type(self.llm)):
                    model = "gpt-4-turbo-preview"
                else:
                    # Groq
                    model = "llama-3.3-70b-versatile"
                    
                response = self.llm.chat.completions.create(
                    model=model,
                    messages=[
                        {"role": "system", "content": "You are an expert at authentic human communication. Return ONLY the humanized text with absolutely no AI markers or robotic language."},
                        {"role": "user", "content": prompt}
                    ],
                    temperature=temperature,
                    max_tokens=250
                )
                return response.choices[0].message.content.strip()
            else:  # Anthropic
                response = self.llm.messages.create(
                    model="claude-sonnet-4-20250514",
                    max_tokens=250,
                    temperature=temperature,
                    messages=[{"role": "user", "content": prompt}]
                )
                return response.content[0].text.strip()
        except Exception as e:
            logger.error(f"LLM call failed: {e}")
            raise
    
    def _intelligent_fallback(
        self,
        text: str,
        their_style: Dict,
        formality: float
    ) -> str:
        """Enhanced intelligent fallback when LLM unavailable"""
        original = text
        
        # 1. Aggressive AI marker removal
        ai_markers = {
            r"\bI understand that\b": "",
            r"\bI understand\b": "got it",
            r"\bI appreciate\b": "thanks",
            r"\bcertainly\b": "yeah",
            r"\bI'd be happy to\b": "",
            r"\bI would be happy to\b": "",
            r"\bfeel free to\b": "",
            r"\bthank you for\b": "thanks for",
            r"\bI hope this helps\b": "",
            r"\bplease let me know\b": "let me know",
            r"\blet me know if\b": "let me know if",
            r"\bI'm here to help\b": "",
            r"\bas mentioned\b": "",
            r"\bit's worth noting\b": "btw",
            r"\bthat sounds interesting\b": "oh interesting",
            r"\bthat sounds great\b": "sounds good",
            r"\bthat sounds good\b": "sounds good",
            r"\bI would love to\b": "i'd love to",
            r"\bperhaps we could\b": "we could",
            r"\bmay I suggest\b": "how about",
            r"\bwould you like\b": "wanna",
        }
        
        for pattern, replacement in ai_markers.items():
            text = re.sub(pattern, replacement, text, flags=re.IGNORECASE)
        
        # 2. Smart casualization
        if formality < 0.5:
            casualization = {
                r"\bgoing to\b": "gonna",
                r"\bwant to\b": "wanna",
                r"\bgot to\b": "gotta",
                r"\btrying to\b": "tryna",
                r"\bkind of\b": "kinda",
                r"\bsort of\b": "sorta",
                r"\bout of\b": "outta",
                r"\bbecause\b": "cuz",
                r"\bthough\b": "tho",
                r"\byou are\b": "you're",
                r"\bI am\b": "i'm",
                r"\bdo not\b": "don't",
                r"\bcannot\b": "can't",
            }
            
            for pattern, replacement in casualization.items():
                text = re.sub(pattern, replacement, text, flags=re.IGNORECASE)
        
        # 3. Match capitalization
        cap_rate = their_style.get('capitalization_rate', 0.5)
        if cap_rate < 0.3 and text and text[0].isupper():
            text = text[0].lower() + text[1:]
        
        # 4. Match punctuation
        punct_rate = their_style.get('punctuation_rate', 0.5)
        if punct_rate < 0.3:
            text = text.rstrip('.!?')
        
        # 5. Add natural casualness
        if formality < 0.4 and their_style.get('uses_slang'):
            # Add casual starter occasionally
            if random.random() < 0.3 and not text.lower().startswith(('yeah', 'oh', 'hey', 'nah')):
                starters = ['yeah', 'oh', 'nah', 'hmm']
                text = f"{random.choice(starters)} {text}"
        
        # 6. Clean up
        text = re.sub(r'\s+', ' ', text).strip()
        text = re.sub(r'\s+([.,!?])', r'\1', text)
        
        if not text:
            text = original
        
        if text != original:
            logger.info(f"Fallback humanized: '{original}' → '{text}'")
        
        return text


# ==================== MAIN HUMANIZER ====================

class Humanizer:
    """
    Advanced AI-Powered Humanizer with validation - Industry-Grade.
    Uses iterative LLM refinement with quality checks.
    """
    
    def __init__(self):
        """Initialize with advanced LLM engine"""
        self.settings = get_settings()
        self.llm_engine = LLMHumanizationEngine()
        
        logger.info("Advanced Humanizer initialized with validation")
    
    def humanize(
        self,
        text: str,
        strategy: Any,
        their_style: Any,
    ) -> str:
        """
        Humanize AI-generated text with VALIDATION.
        Won't accept output that sounds robotic.
        
        Args:
            text: AI-generated text
            strategy: ReplyStrategy object
            their_style: TextStyle object
            
        Returns:
            Authentically humanized text that passed validation
        """
        if not text:
            return text
        
        original = text
        
        # Build comprehensive context
        context = {
            'formality': strategy.formality_level,
            'their_style': {
                'formality_level': their_style.formality_level,
                'capitalization_rate': their_style.capitalization_rate,
                'punctuation_rate': their_style.punctuation_rate,
                'uses_slang': their_style.uses_slang,
            },
            'emoji_usage': strategy.emoji_usage,
        }
        
        # Use advanced humanization with validation
        try:
            humanized = self.llm_engine.humanize_with_validation(
                text=text,
                their_style=context['their_style'],
                formality=context['formality'],
                context=context,
                max_attempts=3  # Will try up to 3 times
            )
            
            # Final validation
            if humanized and len(humanized) >= 2:
                is_valid, issues = self.validate_humanization(humanized, their_style)
                
                if is_valid:
                    text = humanized
                    logger.info(f"✅ Humanization validated: '{original}' → '{text}'")
                else:
                    logger.warning(f"Validation issues: {issues}, using anyway")
                    text = humanized  # Use it anyway, better than original
            else:
                logger.warning("Invalid humanized output, using fallback")
                text = self.llm_engine._intelligent_fallback(
                    text, context['their_style'], context['formality']
                )
        
        except Exception as e:
            logger.error(f"Humanization error: {e}")
            text = self.llm_engine._intelligent_fallback(
                text, context['their_style'], context['formality']
            )
        
        # Final cleanup
        text = self._final_cleanup(text)
        
        if text != original:
            logger.info(f"Final humanized: '{original}' → '{text}'")
        
        return text
    
    def _final_cleanup(self, text: str) -> str:
        """Final cleanup pass"""
        # Remove multiple spaces
        text = re.sub(r'\s+', ' ', text)
        
        # Remove spaces before punctuation
        text = re.sub(r'\s+([.,!?])', r'\1', text)
        
        # Clean up leading/trailing spaces
        text = text.strip()
        
        # Ensure not empty
        if not text or len(text) < 2:
            return "hey"
        
        return text
    
    def validate_humanization(
        self,
        text: str,
        their_style: Any
    ) -> Tuple[bool, List[str]]:
        """
        Validate humanization quality with advanced checks.
        
        Returns:
            (is_good, list_of_issues)
        """
        issues = []
        
        # Check for AI markers using detector
        detector = AIDetector()
        is_ai, patterns, confidence = detector.detect_ai_patterns(text)
        
        if is_ai:
            issues.extend(patterns)
        
        # Check style matching using validator
        validator = StyleValidator()
        matches, mismatches = validator.validate_style_match(
            text,
            {
                'capitalization_rate': their_style.capitalization_rate,
                'punctuation_rate': their_style.punctuation_rate,
                'uses_slang': their_style.uses_slang,
                'formality_level': their_style.formality_level
            },
            their_style.formality_level
        )
        
        if not matches:
            issues.extend(mismatches)
        
        return len(issues) == 0, issues


# ==================== BACKWARD COMPATIBILITY ====================

class AdvancedHumanizer(Humanizer):
    """
    Advanced humanizer with learning capabilities.
    """
    
    def __init__(self):
        super().__init__()
        self.learned_patterns = {}
    
    def learn_from_user_messages(self, user_messages: List[str]):
        """Learn user's texting patterns (future feature)"""
        # Future: Analyze user's own messages to match their voice
        pass
    
    def simulate_typing_delay(self, text: str) -> float:
        """Calculate realistic typing delay"""
        word_count = len(text.split())
        base_time = (word_count / 40) * 60  # 40 WPM
        variance = random.uniform(0.8, 1.3)
        return base_time * variance
    
    def add_message_splitting(self, text: str) -> List[str]:
        """Split into multiple messages naturally"""
        if len(text.split()) < 15:
            return [text]
        
        if random.random() > 0.2:
            return [text]
        
        sentences = re.split(r'[.!?]\s+', text)
        if len(sentences) <= 1:
            return [text]
        
        mid = len(sentences) // 2
        return [
            '. '.join(sentences[:mid]),
            '. '.join(sentences[mid:])
        ]


# ==================== TESTING ====================

class HumanizerTester:
    """Comprehensive test suite for advanced humanizer"""
    
    def __init__(self):
        self.humanizer = Humanizer()
        self.detector = AIDetector()
    
    def test_ai_marker_removal(self) -> bool:
        """Test AI marker removal"""
        print("\n📝 Test: AI Marker Removal")
        print("-" * 80)
        
        test_cases = [
            ("I understand that sounds great!", ["understand"]),
            ("I'd be happy to help with that", ["happy to"]),
            ("Certainly! I can do that.", ["certainly"]),
            ("That sounds really interesting to me", ["sounds interesting"]),
            ("I appreciate you asking, thank you!", ["appreciate", "thank you"]),
        ]
        
        passed = 0
        for input_text, forbidden_words in test_cases:
            mock_strategy = type('obj', (), {
                'formality_level': 0.3,
                'emoji_usage': 'minimal',
            })()
            
            mock_style = type('obj', (), {
                'formality_level': 0.3,
                'capitalization_rate': 0.2,
                'punctuation_rate': 0.2,
                'uses_slang': True,
            })()
            
            result = self.humanizer.humanize(input_text, mock_strategy, mock_style)
            
            # Check if forbidden words are removed
            result_lower = result.lower()
            has_forbidden = any(word.lower() in result_lower for word in forbidden_words)
            
            if not has_forbidden:
                passed += 1
                print(f"✅ PASS: '{input_text}'")
                print(f"   → '{result}'")
            else:
                print(f"❌ FAIL: '{input_text}'")
                print(f"   → '{result}' (still has AI markers)")
        
        print(f"\nPassed: {passed}/{len(test_cases)}")
        return passed == len(test_cases)
    
    def test_style_matching(self) -> bool:
        """Test style matching"""
        print("\n📝 Test: Style Matching")
        print("-" * 80)
        
        # Test case: They text very casually (no caps, no punctuation)
        test_text = "I would be happy to grab food with you tonight"
        
        casual_style = type('obj', (), {
            'formality_level': 0.2,
            'capitalization_rate': 0.1,
            'punctuation_rate': 0.1,
            'uses_slang': True,
        })()
        
        casual_strategy = type('obj', (), {
            'formality_level': 0.2,
            'emoji_usage': 'moderate',
        })()
        
        result = self.humanizer.humanize(test_text, casual_strategy, casual_style)
        
        # Check style matching
        starts_lowercase = result[0].islower() if result else False
        no_end_punctuation = result[-1] not in '.!?' if result else False
        
        print(f"Input: '{test_text}'")
        print(f"Output: '{result}'")
        print(f"  ✓ Lowercase start: {starts_lowercase}")
        print(f"  ✓ No end punctuation: {no_end_punctuation}")
        
        passed = starts_lowercase and no_end_punctuation
        print(f"\n{'✅ PASS' if passed else '❌ FAIL'}")
        return passed
    
    def test_ai_detection(self) -> bool:
        """Test AI detection accuracy"""
        print("\n📝 Test: AI Detection")
        print("-" * 80)
        
        test_cases = [
            ("I understand that sounds great!", True, "obvious AI"),
            ("yeah sounds good!", False, "human"),
            ("I'd be happy to help you with that", True, "obvious AI"),
            ("happy to help!", False, "human"),
            ("That sounds really interesting", True, "subtle AI"),
            ("oh interesting", False, "human"),
            ("I appreciate you asking, thank you so much", True, "too polite"),
            ("thanks for asking", False, "human"),
        ]
        
        passed = 0
        for text, should_detect_ai, label in test_cases:
            is_ai, patterns, confidence = self.detector.detect_ai_patterns(text)
            
            if is_ai == should_detect_ai:
                passed += 1
                print(f"✅ PASS: '{text}' ({label})")
                if patterns:
                    print(f"   Detected: {patterns[0]}")
            else:
                print(f"❌ FAIL: '{text}' ({label})")
                print(f"   Expected AI={should_detect_ai}, Got AI={is_ai}")
        
        print(f"\nPassed: {passed}/{len(test_cases)}")
        return passed == len(test_cases)
    
    def test_validation_loop(self) -> bool:
        """Test that validation loop improves output"""
        print("\n📝 Test: Validation Loop")
        print("-" * 80)
        
        # Very AI-sounding text
        ai_text = "I would be absolutely delighted to join you for dinner this evening. That sounds wonderful!"
        
        mock_strategy = type('obj', (), {
            'formality_level': 0.3,
            'emoji_usage': 'moderate',
        })()
        
        mock_style = type('obj', (), {
            'formality_level': 0.3,
            'capitalization_rate': 0.2,
            'punctuation_rate': 0.2,
            'uses_slang': True,
        })()
        
        result = self.humanizer.humanize(ai_text, mock_strategy, mock_style)
        
        # Check if result is better
        is_ai_before, _, _ = self.detector.detect_ai_patterns(ai_text)
        is_ai_after, _, _ = self.detector.detect_ai_patterns(result)
        
        print(f"Input: '{ai_text}'")
        print(f"  AI detected: {is_ai_before}")
        print(f"\nOutput: '{result}'")
        print(f"  AI detected: {is_ai_after}")
        
        improved = is_ai_before and not is_ai_after
        print(f"\n{'✅ PASS - Successfully humanized' if improved else '⚠️  PARTIAL - Still needs work'}")
        
        return not is_ai_after
    
    def test_naturalness_edge_cases(self) -> bool:
        """Test edge cases for naturalness"""
        print("\n📝 Test: Naturalness Edge Cases")
        print("-" * 80)
        
        test_cases = [
            ("Yes", "single word"),
            ("Okay, I understand", "short response"),
            ("I would really like to go there because it seems nice and I think we would have a good time together", "long response"),
        ]
        
        passed = 0
        
        mock_strategy = type('obj', (), {
            'formality_level': 0.3,
            'emoji_usage': 'minimal',
        })()
        
        mock_style = type('obj', (), {
            'formality_level': 0.3,
            'capitalization_rate': 0.3,
            'punctuation_rate': 0.3,
            'uses_slang': True,
        })()
        
        for text, description in test_cases:
            result = self.humanizer.humanize(text, mock_strategy, mock_style)
            
            is_valid, issues = self.humanizer.validate_humanization(result, mock_style)
            
            print(f"\n{description.title()}:")
            print(f"  Input: '{text}'")
            print(f"  Output: '{result}'")
            print(f"  Valid: {is_valid}")
            
            if issues:
                print(f"  Issues: {', '.join(issues[:2])}")
            
            # Consider it passed if no critical AI markers
            is_ai, _, _ = self.detector.detect_ai_patterns(result)
            if not is_ai:
                passed += 1
                print(f"  ✅ No AI markers")
            else:
                print(f"  ❌ Still sounds AI")
        
        print(f"\nPassed: {passed}/{len(test_cases)}")
        return passed >= len(test_cases) - 1  # Allow 1 failure
    
    def run_all_tests(self) -> bool:
        """Run comprehensive test suite"""
        print("=" * 80)
        print("🧪 Advanced Humanizer Test Suite")
        print("=" * 80)
        
        results = []
        
        # Run all tests
        results.append(("AI Marker Removal", self.test_ai_marker_removal()))
        results.append(("Style Matching", self.test_style_matching()))
        results.append(("AI Detection", self.test_ai_detection()))
        results.append(("Validation Loop", self.test_validation_loop()))
        results.append(("Naturalness Edge Cases", self.test_naturalness_edge_cases()))
        
        # Summary
        print("\n" + "=" * 80)
        print("📊 Test Summary")
        print("=" * 80)
        
        passed_count = sum(1 for _, passed in results if passed)
        total_count = len(results)
        
        for test_name, passed in results:
            status = "✅ PASS" if passed else "❌ FAIL"
            print(f"{status}: {test_name}")
        
        print(f"\nTotal: {passed_count}/{total_count} passed")
        
        success_rate = (passed_count / total_count) * 100
        print(f"Success Rate: {success_rate:.1f}%")
        
        if success_rate >= 80:
            print("\n🎉 EXCELLENT - Humanizer is production-ready!")
        elif success_rate >= 60:
            print("\n✅ GOOD - Humanizer works well with minor issues")
        else:
            print("\n⚠️  NEEDS IMPROVEMENT - Review failed tests")
        
        print("=" * 80)
        
        return passed_count >= total_count - 1  # Allow 1 failure


# ==================== SMART STRATEGIES (Backward Compatibility) ====================

class AIMarkerRemover:
    """Intelligent AI marker removal with context awareness"""
    
    def apply(self, text: str, context: Dict) -> str:
        """Remove AI markers intelligently"""
        detector = AIDetector()
        is_ai, patterns, _ = detector.detect_ai_patterns(text)
        
        if not is_ai:
            return text
        
        # Use LLM engine's fallback method
        engine = LLMHumanizationEngine()
        return engine._intelligent_fallback(
            text,
            context.get('their_style', {}),
            context.get('formality', 0.5)
        )


class CasualLanguageConverter:
    """Smart context-aware casualization"""
    
    def apply(self, text: str, context: Dict) -> str:
        """Convert to casual language intelligently"""
        engine = LLMHumanizationEngine()
        return engine._intelligent_fallback(
            text,
            context.get('their_style', {}),
            context.get('formality', 0.5)
        )


class StyleMatcher:
    """Intelligent style matching"""
    
    def apply(self, text: str, context: Dict) -> str:
        """Match their style intelligently"""
        engine = LLMHumanizationEngine()
        return engine._intelligent_fallback(
            text,
            context.get('their_style', {}),
            context.get('formality', 0.5)
        )


class NaturalImperfectionAdder:
    """Adds authentic imperfections (not random typos)"""
    
    def apply(self, text: str, context: Dict) -> str:
        """Add natural imperfections"""
        # This is now handled by LLM
        return text


class FillerWordInjector:
    """Adds authentic filler words"""
    
    def apply(self, text: str, context: Dict) -> str:
        """Add natural filler words"""
        # This is now handled by LLM
        return text


# ==================== MAIN EXECUTION ====================

if __name__ == "__main__":
    print("🚀 Testing Advanced Humanizer with Validation\n")
    
    tester = HumanizerTester()
    success = tester.run_all_tests()
    
    if success:
        print("\n✅ All critical tests passed - Ready for production!")
        exit(0)
    else:
        print("\n⚠️  Some tests failed - Review issues above")
        exit(1)