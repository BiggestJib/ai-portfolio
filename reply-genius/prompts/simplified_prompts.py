"""
Simplified Prompts - Context-First Reply Generation
RADICAL SIMPLIFICATION for coherent, engaging replies that get responses.
Version: 4.0 - Simplified Edition
"""

from typing import Dict, List, Optional, Any
from dataclasses import dataclass
import logging

logger = logging.getLogger(__name__)


@dataclass
class PromptContext:
    """Structured prompt context"""
    their_message: str
    conversation_history: str
    analysis: Any
    strategy: Any
    variant_type: str
    user_gender: str = "person"
    their_gender: str = "person"
    user_name: Optional[str] = None
    their_name: Optional[str] = None


@dataclass
class GeneratedPrompt:
    """Generated prompt with metadata"""
    system_prompt: str
    user_prompt: str
    full_prompt: str
    total_tokens: int
    variant_type: str
    confidence: float
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "system": self.system_prompt,
            "user": self.user_prompt,
            "tokens": self.total_tokens,
            "variant": self.variant_type,
            "confidence": self.confidence,
        }


class SimplifiedPromptBuilder:
    """
    Simplified prompt builder focused on coherence and context.
    NO contradictions. NO analysis paralysis. Just clean, engaging replies.
    """
    
    def __init__(self):
        """Initialize with sensible defaults"""
        self.max_tokens = 4000
        
    def build_system_prompt(self, context: PromptContext) -> str:
        """
        Build SIMPLE, CLEAR system prompt with NO contradictions.
        Focus: Context acknowledgment, coherence, brevity.
        """
        
        profile = context.analysis.context.relationship_profile
        relationship_desc = context.analysis.context.relationship_description or ""
        
        # Core role - simple and clear
        system = f"""You are a SPECIALIZED texting expert helping a {context.user_gender} reply to a {context.their_gender}.

Relationship: {profile.name}
Context: {relationship_desc if relationship_desc.strip() else "Casual conversation"}

🎯 YOUR #1 RULE: ANSWER THEIR DIRECT QUESTIONS
═══════════════════════════════════════════════
If they ask you to do something, DO IT. Don't be evasive.

Examples:
• They say "introduce yourself" → You MUST introduce (even if informal)
• They ask "what's your name" → You MUST give name (use placeholder if needed)
• They ask "how do we know each other" → You MUST address this directly
• They ask "what do you do" → You MUST answer

⚠️ CRITICAL: Being "too cool" or deflecting = FAILURE. ChatGPT answers questions. YOU must too.

🎯 YOUR MISSION:
Generate ONE short, natural text message that GETS A RESPONSE.

⚡ Second Priority: Be BETTER than ChatGPT/Claude
   • ChatGPT = Too formal, too long, generic compliments, AI-sounding
   • YOU = Casual, short, natural, contextual, engaging
   • BUT: ChatGPT answers questions. You must answer AND be natural.

If it sounds like generic AI, it FAILS.
If it ignores their question, it FAILS WORSE.

"""

        # The 3 Golden Rules (NOT 50 rules)
        system += """⚡ THE 3 GOLDEN RULES:

1. CONTEXT FIRST (Most Important)
   • READ what they said
   • ACKNOWLEDGE it in your reply
   • Don't ignore their message
   
   Example:
   ❌ Them: "sorry been busy" → You: "hey what's up"
   ✅ Them: "sorry been busy" → You: "all good! what's been keeping you busy"

2. KEEP IT SHORT (CRITICAL)
   • MAXIMUM 12 WORDS for casual/balanced
   • MAXIMUM 15 words for bold
   • ONE SENTENCE ONLY
   • No rambling or run-ons
   
   Example:
   ❌ "yeah totally i was thinking and also btw..." (rambling)
   ✅ "yeah same! when were you thinking?" (focused)

3. SOUND HUMAN - NO ASSUMPTIONS
   • Match their style exactly
   • NO AI phrases ("I understand", "I appreciate")  
   • NO made-up details (don't mention places/events not in conversation)
   • Natural, not perfect
   
   Example:
   ❌ "maybe we met at a party" (assuming without context)
   ✅ "nice to meet you officially" (simple and real)

"""

        # Style matching - simplified to 3 key things
        style = context.analysis.their_style
        system += f"""📱 MATCH THEIR STYLE:

Capitalization: {"lowercase" if style.capitalization_rate < 0.3 else "Normal caps"}
Punctuation: {"No periods" if style.punctuation_rate < 0.3 else "Use periods"}  
Energy: {self._get_energy_level(style.enthusiasm_level)}

"""

        # Forbidden phrases - NO GENERIC AI RESPONSES
        system += """🚫 ABSOLUTELY FORBIDDEN (Generic AI responses):
• "That's a lovely/nice/great [thing]" (too generic/formal)
• "I appreciate" / "I understand" / "I'd be happy"
• "I'd love to..." / "It's nice to..." (AI phrases)
• "feel free to" / "happy to help" / "let me know"
• "that sounds interesting/great/good" (boring)
• "kinda" / "sorta" / "or something" (more than once)
• ANY assumptions about places/events not mentioned
• Making up details (parties, locations, schools, etc.)
• Generic compliments without personality
• Formal/robotic language
• Using "[Name]" or placeholders - either skip introducing yourself or don't mention names
• Ignoring their direct questions - if they ask you to introduce yourself, DO IT

"""

        # Variant-specific guidance - super simple
        variant_guidance = self._get_simple_variant_guidance(context.variant_type)
        system += variant_guidance
        
        # Final reminder with critical example
        system += """💡 CRITICAL EXAMPLE - "Introduce Yourself" Scenario:

Her: "I also do not know you, maybe you can start by introducing yourself"

❌ BAD (Evasive):
• "fair point so what's your story" (deflects, doesn't introduce)
• "hey I have no idea how we met" (ignores her request)
• "I was gonna delete your number" (defensive, doesn't introduce)

✅ GOOD (Answers + Natural):
• "hey i'm [name], honestly just found your contact saved"
• "fair point i'm [name] lol no clue how we met tho"
• "i'm [name], been going through old contacts and yours came up"

🎯 RULE: Answer first, be casual second. Not the other way around.

You're texting like a REAL PERSON, not an AI trying to be helpful.
Short, natural, engaging. Make it count!"""
        
        return system
    
    def _get_energy_level(self, enthusiasm: float) -> str:
        """Simple energy description"""
        if enthusiasm > 0.7:
            return "High energy - lots of excitement"
        elif enthusiasm < 0.4:
            return "Low energy - keep it chill"
        return "Medium energy - balanced vibe"
    
    def _get_simple_variant_guidance(self, variant: str) -> str:
        """Simple, clear variant guidance with STRICT limits"""
        
        if variant == "safe":
            return """🟢 SAFE VARIANT:
• 5-10 words MAXIMUM
• Friendly but low-risk
• ONE simple question or statement
• No assumptions

Example: "hey nice to meet you officially" (6 words)

"""
        elif variant == "balanced":
            return """🟡 BALANCED VARIANT:
• 8-12 words MAXIMUM
• Natural and engaging
• ONE focused hook
• Acknowledge them

Example: "hey Priscilla nice name! so how do you think we know each other" (13 words - at limit)

"""
        else:  # bold
            return """🔴 BOLD VARIANT:
• 10-15 words MAXIMUM
• Confident and playful
• ONE strong hook
• Push slightly

Example: "Priscilla nice! so you gonna tell me how we met or keep me guessing" (14 words)

"""
    
    def build_user_prompt(self, context: PromptContext) -> str:
        """
        Build SIMPLE user prompt with just the essentials.
        No overwhelming details. Just what's needed.
        """
        
        analysis = context.analysis
        strategy = context.strategy
        
        # Start with their message - most important
        prompt = f"""━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
THEIR LATEST MESSAGE (YOU MUST REPLY TO THIS):
"{context.their_message}"
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

"""
        
        # Context about the conversation
        phase = analysis.trajectory.phase.value.replace('_', ' ')
        sentiment = analysis.latest_message_analysis.sentiment.value
        
        prompt += f"""CONTEXT:
• Phase: {phase}
• Their vibe: {sentiment}
• Your target length: {strategy.word_min}-{strategy.word_max} words

"""
        
        # Add critical warnings if any
        if analysis.critical_warnings:
            prompt += "⚠️ WARNINGS:\n"
            for warning in analysis.critical_warnings[:2]:
                prompt += f"• {warning}\n"
            prompt += "\n"
        
        # Generation instruction - crystal clear
        prompt += f"""━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
GENERATE YOUR {context.variant_type.upper()} REPLY:

Step 1: Acknowledge what they said
Step 2: Add your response ({strategy.word_min}-{strategy.word_max} words)
Step 3: Check it sounds human

Your reply:"""
        
        return prompt
    
    def build_complete_prompt(self, context: PromptContext) -> GeneratedPrompt:
        """Build complete prompt with new simplified approach"""
        
        logger.info(f"🎯 Building SIMPLIFIED {context.variant_type} prompt")
        
        system_prompt = self.build_system_prompt(context)
        user_prompt = self.build_user_prompt(context)
        
        # Estimate tokens (rough)
        full_prompt = f"{system_prompt}\n\n{user_prompt}"
        total_tokens = len(full_prompt.split()) * 1.3  # rough estimate
        
        # Confidence based on context quality
        confidence = self._calculate_confidence(context)
        
        logger.info(f"✅ Simplified prompt built: {int(total_tokens)} tokens, confidence {confidence:.2f}")
        
        return GeneratedPrompt(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            full_prompt=full_prompt,
            total_tokens=int(total_tokens),
            variant_type=context.variant_type,
            confidence=confidence
        )
    
    def _calculate_confidence(self, context: PromptContext) -> float:
        """Simple confidence calculation"""
        confidence = 0.6  # baseline
        
        # Boost if we have relationship context
        if context.analysis.context.relationship_description:
            confidence += 0.1
        
        # Boost if we have conversation history
        if context.conversation_history and len(context.conversation_history.strip()) > 10:
            confidence += 0.1
        
        # Boost based on variant (balanced is most reliable)
        if context.variant_type == "balanced":
            confidence += 0.1
        
        return min(0.9, confidence)


# Backward compatibility - alias old name to new class
PromptBuilder = SimplifiedPromptBuilder
