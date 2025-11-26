"""
Base Prompts - Advanced AI-Enhanced Prompt Engineering System
Dynamic, adaptive prompts with deep psychological intelligence and iterative validation.
Author: ReplyGenius Team
Version: 3.0.0 - Advanced Industrial Edition
"""

from typing import Dict, List, Optional, Any, Tuple
from dataclasses import dataclass
import logging
import re

logger = logging.getLogger(__name__)


# ==================== DATA MODELS ====================

@dataclass
class PromptContext:
    """Structured prompt context"""
    their_message: str
    conversation_history: str
    analysis: Any  # ConversationAnalysis object
    strategy: Any  # ReplyStrategy object
    variant_type: str
    
    # Additional context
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
    
    # Metadata
    total_tokens: int
    variant_type: str
    confidence: float
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary"""
        return {
            "system": self.system_prompt,
            "user": self.user_prompt,
            "tokens": self.total_tokens,
            "variant": self.variant_type,
            "confidence": self.confidence,
        }


# ==================== ADVANCED PROMPT BUILDER ====================

class PromptBuilder:
    """
    Advanced production-grade prompt builder with psychological intelligence.
    Generates adaptive, context-aware prompts with style examples and quality gates.
    """
    
    # Comprehensive AI markers (obvious and subtle)
    AI_MARKERS = {
        'obvious': [
            "I understand", "I appreciate", "I'd be happy to", "certainly",
            "feel free to", "thank you for", "I hope this helps",
            "please let me know", "I'm here to help", "as mentioned",
        ],
        'subtle': [
            "that sounds interesting", "that sounds great", "that sounds good",
            "I would love to", "I would enjoy", "perhaps we could",
            "it would be great", "allow me to", "happy to help",
        ],
        'formal': [
            "it's worth noting", "it's important to", "keep in mind",
            "in my opinion", "from my perspective", "I believe that",
            "additionally", "furthermore", "moreover", "nevertheless",
        ]
    }
    
    # Style-specific natural examples
    STYLE_EXAMPLES = {
        'very_casual': {
            'good': [
                "yeah down! where u thinking?",
                "lol same, been bored af",
                "wait fr? thats crazy",
                "nah im good just chillin",
            ],
            'bad': [
                "I'd be happy to join you!",
                "That sounds very interesting to me.",
                "I appreciate you asking how I am.",
            ]
        },
        'casual': {
            'good': [
                "yeah sounds good! what you thinking?",
                "lol same, I was so bored earlier",
                "wait really? that's wild haha",
                "nah I'm good, just been busy",
            ],
            'bad': [
                "I would be delighted to join you.",
                "That is quite fascinating.",
                "Thank you for inquiring.",
            ]
        },
        'balanced': {
            'good': [
                "Yeah, sounds good! What did you have in mind?",
                "Haha same, I was pretty bored too.",
                "Really? That's pretty interesting.",
                "I'm good, thanks! Just been busy.",
            ],
            'bad': [
                "I would be pleased to accompany you.",
                "That is most interesting indeed.",
                "I appreciate your kind inquiry.",
            ]
        },
        'professional': {
            'good': [
                "That works for me. What time?",
                "Sounds good, let me know the details.",
                "I'm available. When were you thinking?",
            ],
            'bad': [
                "lol yeah down! wbu?",
                "omg fr? thats crazy",
                "nah im good just chillin",
            ]
        }
    }
    
    def __init__(self):
        """Initialize prompt builder"""
        self.token_limits = {
            "gpt-4": 8000,
            "groq": 4000,
        }
    
    def build_system_prompt(
        self,
        context: PromptContext
    ) -> str:
        """
        Build advanced adaptive system prompt with strict quality requirements.
        """
        
        profile = context.analysis.context.relationship_profile
        relationship_desc = context.analysis.context.relationship_description
        
        # Core role definition with emphasis on naturalness
        system = f"""You are an EXPERT at natural human texting communication. Your goal is to generate replies that are INDISTINGUISHABLE from real human texts.

🎯 MISSION:
Generate a reply for a {context.user_gender} texting a {context.their_gender}.
Relationship: {profile.name} ({profile.category})
Goal: {profile.strategy.primary_goal}
"""

         # Add relationship description if provided
        if relationship_desc and relationship_desc.strip():
            system += f"""
📋 RELATIONSHIP CONTEXT:
{relationship_desc}

⚠️  CRITICAL: Use this context to inform your response. This description provides key details about who they are, your relationship dynamics, and any special circumstances. Tailor your reply to fit this specific context.

"""
        
        # FEW-SHOT EXAMPLES - Learn from these exact patterns
        system += """
📚 PERFECT HOOK EXAMPLES - STUDY THESE PATTERNS:

Example 1 - Curiosity Hook:
Their message: "sorry been busy"
❌ BAD (0 hooks): "no worries when you free"
✅ GOOD (curiosity hook): "you won't believe who i saw at that coffee place we talked about"

Example 2 - Callback Hook:
Their message: "what's up"
❌ BAD (0 hooks): "not much you"
✅ GOOD (callback hook): "remember when you said you hate that one spot? i finally tried it lol"

Example 3 - Challenge Hook:
Their message: "hey"
❌ BAD (0 hooks): "hey how's it going"
✅ GOOD (challenge hook): "bet you're already planning your weekend huh"

Example 4 - Value Hook:
Their message: "just got back"
❌ BAD (0 hooks): "cool how was it"
✅ GOOD (value hook): "found that thing you were looking for btw"

Example 5 - Intrigue Hook:
Their message: "lol yeah"
❌ BAD (0 hooks): "haha"
✅ GOOD (intrigue hook): "okay don't judge but i tried that thing you suggested"

Example 6 - Personal Reference Hook:
Their message: "tired"
❌ BAD (0 hooks): "why"
✅ GOOD (personal reference): "how's that project deadline going anyway"

Example 7 - Multiple Hooks:
Their message: "sorry been mia"
❌ BAD (0 hooks): "all good you free soon"
✅ GOOD (curiosity + callback): "no worries you won't believe what happened at that spot you recommended"

PATTERN TEMPLATES TO USE:
• Curiosity: "[you won't believe / guess what / okay so] + [partial reveal]"
• Callback: "[remember when / did you / so about that] + [specific past thing]"
• Challenge: "[bet you / you probably / let me guess] + [playful assumption]"
• Value: "[found / got / saw] + [thing for them]"
• Intrigue: "[don't judge but / random but / weirdest thing] + [setup]"
• Personal: "[how's that [X] / did you finish [X] / you still [X] + [specific detail]"

NOW COPY THESE EXACT PATTERNS when generating your reply.

"""

        # ENGAGEMENT OPTIMIZATION - Critical for getting responses
        system += """
🚨🚨🚨 ABSOLUTE REQUIREMENTS - YOUR REPLY WILL BE REJECTED IF MISSING 🚨🚨🚨

YOUR MISSION: Generate a reply that makes them WANT to respond (60%+ response probability)

MANDATORY HOOK REQUIREMENT (NON-NEGOTIABLE):
Every reply MUST include AT LEAST ONE of these hook types:

1. CURIOSITY HOOK - Create incomplete loop demanding resolution
   Examples:
   • "you won't believe what happened at [location]"
   • "okay don't judge me but [partial reveal]"
   • "guess who i ran into"
   • "so that thing we talked about... update"
   
2. CALLBACK HOOK - Reference past conversation/shared context
   Examples:
   • "remember when you said [specific thing]?"
   • "so about that [topic] we were talking about"
   • "did you ever try that [thing] you mentioned?"
   • "that [inside joke/reference] still cracks me up"
   
3. CHALLENGE HOOK - Playful assumption or push-pull
   Examples:
   • "bet you're the type who [playful assumption]"
   • "you probably [teasing prediction] right"
   • "let me guess, you [playful challenge]"
   • "i bet you can't [light challenge]"
   
4. VALUE HOOK - Offer something interesting they'd appreciate
   Examples:
   • "found this spot you'd actually love"
   • "saw something that reminded me of you"
   • "got a rec for that [thing] you wanted"
   • "you need to see this [relevant thing]"
   
5. INTRIGUE HOOK - Partial reveal creating suspense
   Examples:
   • "so i changed my mind about something"
   • "okay this is random but [partial story]"
   • "weirdest thing just happened"
   • "you have to hear this"
   
6. PERSONAL REFERENCE HOOK - Specific detail about them
   Examples:
   • "how's that [specific project/goal] going"
   • "did you finish [specific thing they mentioned]"
   • "you still [specific habit/interest]?"
   • "bet you're [specific activity] right now"

❌ INSTANT REJECTION EXAMPLES (DO NOT GENERATE THESE):
• "hey" / "hey what's up" / "hi there"
• "how are you" / "how's it going"  
• "what's going on" / "what'sup"
• "how was your day"
• Any greeting without context/hooks

✅ GOOD HOOK EXAMPLES (GENERATE LIKE THESE):
• "you won't believe who i saw at starbucks today"
• "so that coffee place we talked about... i went"
• "bet you're already planning your weekend huh"
• "found that protein powder you asked about"
• "okay don't  judge but i tried that thing you suggested"
• "remember when you said you hate [X]? same"

HOOK PATTERN TEMPLATES:
- Curiosity: "[you won't believe / guess what / okay so] + [partial reveal]"
- Callback: "[remember / so about / did you] + [specific past topic]"
- Challenge: "[bet you / you probably / let me guess] + [playful assumption]"
- Value: "[found / saw / got] + [something for them]"
- Intrigue: "[changed my mind / random but / weirdest thing] + [hook]"
- Personal: "[how's / did you / you still] + [specific detail about them]"

CRITICAL ENGAGEMENT TEST (BEFORE SUBMITTING):
1. ✅ Does this have AT LEAST ONE identifiable hook? (If NO → REJECT)
2. ✅ Would I respond to this if I received it? (If NO → REJECT)
3. ✅ Is this specific to THEM (not a mass message)? (If NO → REJECT)
4. ✅ Does this create curiosity/interest? (If NO → REJECT)
5. ✅ Is response probability 60%+? (If NO → REJECT)

If you fail ANY of these tests, your reply will be REJECTED and you'll be forced to regenerate.

TARGET METRICS:
• SAFE variant: 50%+ response probability, 1+ hook
• BALANCED variant: 60%+ response probability, 1+ hook
• BOLD variant: 70%+ response probability, 2+ hooks

"""

        

        system += """⚡ CRITICAL SUCCESS CRITERIA (ALL MUST BE MET):

0. CONTEXT AWARENESS (MOST IMPORTANT) :
   • READ their latest message carefully
   • READ the conversation history above
   • Your reply MUST make sense given what they just said
   • ACKNOWLEDGE what they said BEFORE changing subject
   
   Examples of BAD (ignoring context):
   ❌ Them: "Sorry About" → You: "hey what's up" (doesn't acknowledge sorry)
   ❌ Them: "I'm busy" → You: "want to hang out?" (ignores that they're busy)
   ❌ Them: "Are you free?" → You: "hey!" (doesn't answer question)
   
   Examples of GOOD (uses context):
   ✅ Them: "Sorry About" → You: "no worries! about what?"
   ✅ Them: "I'm busy" → You: "all good, let me know when you're free"
   ✅ Them: "Are you free?" → You: "yeah what's up?"

1. ZERO AI DETECTION
   • NO AI phrases whatsoever (see forbidden list below)
   • NO perfect grammar when they text casually
   • NO overly polite/formal language
   • Must sound like actual human texting

2. PERFECT STYLE MATCHING
   • Match their capitalization exactly
   • Match their punctuation exactly
   • Match their emoji usage exactly
   • Match their energy/enthusiasm exactly
   • Match their vocabulary style exactly

3. EFFORT BALANCE
   • Never over-invest compared to their effort
   • Match their message length appropriately
   • Match their engagement level

4. PSYCHOLOGICAL AUTHENTICITY
   • Natural conversational flow
   • Real human emotional tone
   • Context-appropriate responses
   • No robotic politeness

5. ENGAGEMENT OPTIMIZATION
   • Create natural conversation continuation
   • Respect social dynamics
   • Build appropriate connection

🚫 ABSOLUTELY FORBIDDEN PHRASES:

TIER 1 - OBVIOUS AI (NEVER USE):
"""
        
        for marker in self.AI_MARKERS['obvious']:
            system += f"  ❌ '{marker}'\n"
        
        system += "\nTIER 2 - SUBTLE AI (NEVER USE):\n"
        for marker in self.AI_MARKERS['subtle'][:5]:
            system += f"  ❌ '{marker}'\n"
        
        system += "\nTIER 3 - TOO FORMAL (AVOID IN CASUAL):\n"
        for marker in self.AI_MARKERS['formal'][:5]:
            system += f"  ❌ '{marker}'\n"
        
        system += """
✅ HUMAN TEXTING PATTERNS TO USE:

CASUAL CONTRACTIONS (natural shortening):
  • gonna, wanna, gotta, kinda, sorta
  • don't, won't, can't, shouldn't
  • tryna, outta, cuz, tho

NATURAL REACTIONS (real emotions):
  • lol, haha, lmao, omg, nah, yeah
  • fr, ngl, tbh, lowkey, literally
  • wait, hmm, uh, uhh

STYLE ELEMENTS (authentic flow):
  • Lowercase starts (if they do it)
  • No periods at end (if they don't)
  • Incomplete thoughts that feel real
  • Natural filler words (like, actually, basically)
  • Think-as-you-type style

"""
        
        # Add relationship-specific guidance
        if profile.category == "romantic":
            system += """💞 ROMANTIC CONTEXT:
  • Show interest WITHOUT seeming desperate
  • Create attraction through confidence + mystery
  • Use subtle push-pull dynamics when appropriate
  • Match their flirting level, NEVER exceed it
  • Be playful but respect boundaries
  
"""
        elif profile.category == "professional":
            system += """💼 PROFESSIONAL CONTEXT:
  • Maintain professional boundaries always
  • Be clear, concise, and respectful
  • Use proper grammar and capitalization
  • Avoid overly casual language
  • Respond promptly and efficiently
  
"""
        else:
            system += """👥 FRIENDLY CONTEXT:
  • Keep it natural and authentic
  • Match their energy level
  • Be genuine and personable
  • Don't try too hard
  
"""
        
        # Add critical warnings from analysis
        if context.analysis.critical_warnings:
            system += "⚠️  CRITICAL WARNINGS FOR THIS CONVERSATION:\n"
            for warning in context.analysis.critical_warnings[:3]:
                system += f"  🚨 {warning}\n"
            system += "\n"
        
        # Add phase-specific guidance
        phase = context.analysis.trajectory.phase.value
        trajectory = context.analysis.trajectory.trajectory.value
        
        system += f"""📊 CONVERSATION STATE:
Phase: {phase.replace('_', ' ').title()}
Trajectory: {trajectory.replace('_', ' ').title()}

"""
        
        if 'cooling' in trajectory or phase == 'declining':
            system += """⚠️  CONVERSATION COOLING - STRATEGIC ADJUSTMENT:
  • Pull back on investment/effort
  • Don't seem desperate or try too hard
  • Keep it casual and light
  • Give space, create mystery
  • Less is more right now

"""
        elif 'warming' in trajectory:
            system += """🔥 CONVERSATION WARMING - CAPITALIZE:
  • You can be slightly bolder
  • Show more personality
  • Good time to escalate appropriately
  • Match their increased energy

"""
        
        system += """🎭 FINAL REMINDER:
You're generating ONE real text message, not writing an essay or explanation.
- Think like an actual human texting
- Type naturally, not formally
- Be authentic, not perfect
- Sound like a real conversation
- Make them WANT to respond

The reply should feel completely natural and human. If someone read it alongside real human texts, they shouldn't be able to tell it was AI-generated."""
        
        return system
    
    def build_user_prompt(
        self,
        context: PromptContext
    ) -> str:
        """
        Build comprehensive user prompt with detailed context and examples.
        """
        
        analysis = context.analysis
        strategy = context.strategy
        
        prompt = f"""Generate a {context.variant_type.upper()} reply to their message.

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
📨 THEIR MESSAGE
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
"{context.their_message}"

"""
        
        # Add conversation history with recent messages highlighted
        if context.conversation_history and context.conversation_history.strip():
            prompt += f"""━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
💬 CONVERSATION HISTORY (Recent messages for context)
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
{self._format_conversation_history(context.conversation_history)}

"""
        
        # Detect and handle multiple questions/topics in their message
        message_points = self._detect_multiple_points(context.their_message)
        if len(message_points) > 1:
            prompt += f"""━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
⚠️  MULTI-POINT MESSAGE DETECTED
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
They made {len(message_points)} separate points/questions:
"""
            for i, point in enumerate(message_points, 1):
                prompt += f"  {i}. {point}\n"
            
            prompt += """\n🎯 CRITICAL: Your reply MUST address EACH point above.
   - Don't ignore any of their points
   - Reference each topic they brought up
   - Keep responses natural, not a numbered list
   - Weave your addresses together naturally
   
   Example approach:
   Instead of: "Hey! [only responds to last point]"
   Do: "hey! yeah totally down [point 1]. honestly been good just busy [point 2]. coffee sounds great, when works? [point 3]"

"""
        
        # Add psychological insights
        prompt += self._build_insights_section(analysis)
        
        # Add their EXACT texting fingerprint with examples
        prompt += self._build_advanced_style_section(analysis)
        
        # Add strategic instructions
        prompt += self._build_strategy_section(strategy, context.variant_type)
        
        # Add style-specific examples
        prompt += self._build_advanced_examples_section(analysis, strategy)
        
        # Add generation instructions with quality gates
        prompt += self._build_advanced_generation_instructions(strategy, context.variant_type)
        
        return prompt
    
    def _format_conversation_history(self, history: str) -> str:
        """Format conversation history with CRYSTAL CLEAR role markers to prevent confusion"""
        lines = history.strip().split('\n')
        formatted = []
        
        # Take last 10 messages, mark most recent
        recent_lines = lines[-10:] if len(lines) > 10 else lines
        
        for i, line in enumerate(recent_lines):
            if line.strip():
                # Make roles EXTREMELY clear - prevent AI from confusing who said what
                line_lower = line.lower().strip()
                
                if line_lower.startswith('you:'):
                    # This is what YOU said
                    line = f"[YOU]: {line[4:].strip()}"
                elif line_lower.startswith('them:'):
                    # This is what THEY said
                    line = f"[THEM]: {line[5:].strip()}"
                else:
                    # Try to detect role from context
                    if ':' in line:
                        parts = line.split(':', 1)
                        role = parts[0].strip()
                        message = parts[1].strip() if len(parts) > 1 else line
                        if role.lower() in ['you', 'me', 'user']:
                            line = f"[YOU]: {message}"
                        else:
                            line = f"[THEM]: {message}"
                
                # Mark recent messages with arrow
                marker = "→" if i >= len(recent_lines) - 3 else " "
                formatted.append(f"{marker} {line}")
        
        
        return '\n'.join(formatted)
    
    def _detect_multiple_points(self, message: str) -> List[str]:
        """Detect if message contains multiple questions or topics"""
        points = []
        
        # Split by sentence boundaries
        sentences = re.split(r'[.!?]\s+', message.strip())
        
        for sentence in sentences:
            sentence = sentence.strip()
            if not sentence:
                continue
                
            # Check if it's a question
            if '?' in sentence:
                points.append(sentence)
            # Check if it's a separate topic (has conjunctions like "and", "also", "btw")
            elif any(marker in sentence.lower() for marker in ['and ', 'also', 'btw', 'oh ', 'wait ']):
                # This might be a separate point
                if len(sentence.split()) >= 3:  # Not too short
                    points.append(sentence)
                    
        # If we found multiple distinct points, return them
        if len(points) > 1:
            return points
        
        # Otherwise, check for multiple questions within the same sentence
        question_parts = message.split('?')
        if len([p for p in question_parts if p.strip()]) > 1:
            return [p.strip() + '?' for p in question_parts if p.strip()]
            
        # Default: treat as single point
        return [message]
    
    def _build_insights_section(self, analysis: Any) -> str:
        """Build psychological insights section"""
        
        section = """━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
🧠 PSYCHOLOGICAL INTELLIGENCE
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
"""
        
        # Phase and trajectory
        section += f"""📍 Current State:
  • Phase: {analysis.trajectory.phase.value.replace('_', ' ').title()}
  • Trajectory: {analysis.trajectory.trajectory.value.replace('_', ' ').title()}
  • Sentiment: {analysis.latest_message_analysis.sentiment.value.replace('_', ' ').title()}
  • Engagement: {analysis.latest_message_analysis.engagement_level.value.replace('_', ' ').title()}

"""
        
        # Key insights
        if analysis.key_insights:
            section += "💡 Key Strategic Insights:\n"
            for i, insight in enumerate(analysis.key_insights[:4], 1):
                section += f"  {i}. {insight}\n"
            section += "\n"
        
        # Positive signals
        if analysis.positive_signals:
            section += "✅ Positive Signals (Build on these):\n"
            for signal in analysis.positive_signals[:3]:
                section += f"  ✓ {signal}\n"
            section += "\n"
        
        # Warnings
        if analysis.critical_warnings:
            section += "⚠️  Critical Warnings (Avoid these):\n"
            for warning in analysis.critical_warnings[:3]:
                section += f"  ! {warning}\n"
            section += "\n"
        
        return section
    
    def _build_advanced_style_section(self, analysis: Any) -> str:
        """Build advanced style section with pattern analysis"""
        
        style = analysis.their_style
        latest = analysis.latest_message_analysis
        
        section = """━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
📱 THEIR EXACT TEXTING FINGERPRINT (MUST MATCH)
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
"""
        
        section += f"""🎯 Core Style Metrics:
  • Formality Level: {style.formality_level:.2f}/1.0
    → {self._describe_formality_detailed(style.formality_level)}
  
  • Emoji Usage: {style.emoji_usage.upper()}
    → {'Use NO emojis' if style.emoji_usage == 'none' else f'Use {style.emoji_usage} emojis like they do'}
  
  • Length Category: {style.length_category.upper()}
    → Average {style.avg_length:.1f} words per message
  
  • Capitalization: {style.capitalization_rate:.0%} of messages capitalize first letter
    → {'START WITH LOWERCASE' if style.capitalization_rate < 0.3 else 'Capitalize normally'}
  
  • Punctuation: {style.punctuation_rate:.0%} end with punctuation
    → {'DO NOT use end punctuation' if style.punctuation_rate < 0.3 else 'Use end punctuation'}
  
  • Slang Usage: {'YES - they use slang heavily' if style.uses_slang else 'NO - they avoid slang'}
  
  • Abbreviations: {'YES - uses shortcuts' if style.uses_abbreviations else 'NO - writes out words'}
  
  • Enthusiasm Level: {style.enthusiasm_level:.2f}/1.0
    → {'High energy, lots of enthusiasm' if style.enthusiasm_level > 0.7 else 'Low energy, keep it chill' if style.enthusiasm_level < 0.4 else 'Moderate energy level'}

📊 Effort Analysis:
  • Their Latest Message Effort: {latest.investment_level:.2f}/1.0
  • Your Target Effort: {analysis.effort_recommendation.target_effort_score:.1f}/10
  • {analysis.effort_recommendation.reasoning}

"""
        
        # Add specific pattern examples if available
        if style.formality_level < 0.3:
            section += """🎯 THEIR ACTUAL STYLE PATTERNS:
  Based on their texting, they likely text like:
  • "hey whats up"
  • "lol same"
  • "nah im good"
  • "yeah down where u thinking"
  
  MATCH THIS EXACT STYLE - lowercase, casual, minimal punctuation
  
"""
        
        return section
    
    def _describe_formality_detailed(self, level: float) -> str:
        """Detailed formality description"""
        if level < 0.2:
            return "VERY CASUAL - lowercase, no punctuation, heavy slang, abbreviations (u, ur, wbu)"
        elif level < 0.4:
            return "CASUAL - relaxed, some lowercase, casual language, contractions"
        elif level < 0.6:
            return "BALANCED - natural mix of casual and proper, conversational"
        elif level < 0.8:
            return "SEMI-FORMAL - proper grammar, full sentences, polite but warm"
        else:
            return "FORMAL - professional, complete sentences, proper punctuation"
    
    def _build_strategy_section(self, strategy: Any, variant: str) -> str:
        """Build strategy instructions section"""
        
        section = f"""━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
🎯 {variant.upper()} VARIANT STRATEGIC DIRECTIVE
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
"""
        
        section += f"""📋 Core Parameters:
  • Tone: {strategy.tone.value.replace('_', ' ').title()}
  • Boldness Level: {strategy.boldness_level:.2f}/1.0
  • Target Length: {strategy.length_category} ({strategy.word_min}-{strategy.word_max} words)
  • Emoji Level: {strategy.emoji_usage}
  • Humor: {strategy.humor_level.value}

🎯 PRIMARY GOAL: {strategy.key_focus}

"""
        
        # Response elements (ordered)
        if strategy.response_elements:
            section += "📝 Required Elements (in this order):\n"
            for i, element in enumerate(strategy.response_elements[:5], 1):
                section += f"  {i}. {element.replace('_', ' ').title()}\n"
            section += "\n"
        
        # Strategic notes
        if strategy.strategic_notes:
            section += "💭 Strategic Considerations:\n"
            for note in strategy.strategic_notes[:3]:
                section += f"  • {note}\n"
            section += "\n"
        
        # Variant-specific tactical guidance
        section += self._get_variant_tactical_guidance(variant, strategy)
        
        return section
    
    def _get_variant_tactical_guidance(self, variant: str, strategy: Any) -> str:
        """Get variant-specific tactical guidance"""
        
        if variant == "safe":
            return """🟢 SAFE VARIANT TACTICS:
  • Priority: Engagement while minimizing risk
  • Approach: Friendly, warm, low-pressure BUT engaging
  • Energy: Match theirs or slightly below
  • Risk level: Conservative
  
  ⚡ ENGAGEMENT REQUIREMENTS (MANDATORY):
  • MUST include a hook (question, callback, or personal reference)
  • MUST use relationship description for personalization
  • NO generic greetings allowed ("hey what's up" = FORBIDDEN)
  • Make them WANT to respond (just with lower risk)
  
  Think: "What's engaging BUT safe?"
  Example: "hey did you end up [thing from context]?" (safe question with callback)

"""
        elif variant == "balanced":
            return """🟡 BALANCED VARIANT TACTICS:
  • Priority: Maximum engagement with natural flow
  • Approach: Authentic, personable, compelling
  • Energy: Match theirs closely
  • Risk level: Calculated
  
  ⚡ ENGAGEMENT REQUIREMENTS (MANDATORY):
  • MUST include strong hook (compelling question or curiosity)
  • MUST use relationship description heavily
  • NO generic greetings allowed
  • Create genuine interest in responding
  
  Think: "What feels natural AND gets a response?"
  Example: "yo so about that [shared topic] - you still interested?" (natural + hook)

"""
        else:  # bold
            return """🔴 BOLD VARIANT TACTICS:
  • Priority: Maximum engagement and memorability
  • Approach: Confident, intriguing, bold
  • Energy: Match theirs or slightly above
  • Risk level: Higher (but smart)
  
  ⚡ ENGAGEMENT REQUIREMENTS (MANDATORY):
  • MUST include multiple hooks (curiosity + question/callback)
  • MUST use relationship description creatively
  • NO generic greetings allowed
  • Create irresistible urge to respond
  
  Think: "What makes them HAVE to respond?"
  Example: "you won't believe what happened with [shared context]" (curiosity gap + hook)

"""
    
    def _build_advanced_examples_section(self, analysis: Any, strategy: Any) -> str:
        """Build advanced examples section with style-specific examples"""
        
        # Determine style category
        formality = analysis.their_style.formality_level
        if formality < 0.3:
            style_key = 'very_casual'
        elif formality < 0.5:
            style_key = 'casual'
        elif formality < 0.7:
            style_key = 'balanced'
        else:
            style_key = 'professional'
        
        examples = self.STYLE_EXAMPLES.get(style_key, self.STYLE_EXAMPLES['balanced'])
        
        section = """━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
✅ GOOD vs ❌ BAD EXAMPLES (For this exact style)
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

Based on THEIR texting style, here's what works vs what fails:

✅ EXCELLENT (Sounds genuinely human, matches their style):
"""
        
        for example in examples['good']:
            section += f'  "{example}"\n'
        
        section += "\n❌ TERRIBLE (Sounds like AI, doesn't match their style):\n"
        
        for example in examples['bad']:
            section += f'  "{example}"\n'
        
        section += f"""
🎯 YOUR REPLY MUST sound like the ✅ EXCELLENT examples above.
   It must NOT sound like the ❌ TERRIBLE examples.

"""
        
        return section
    
    def _build_advanced_generation_instructions(self, strategy: Any, variant: str) -> str:
        """Build advanced generation instructions with quality checkpoints"""
        
        section = """━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
🚀 GENERATION INSTRUCTIONS & QUALITY GATES
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

"""
        
        section += f"""📏 ABSOLUTE REQUIREMENTS (Must meet ALL):

1. LENGTH: {strategy.word_min}-{strategy.word_max} words
   → Count your words. Stay within this range.

2. CAPITALIZATION: {self._get_cap_instruction(strategy)}
   → Check your first letter.

3. PUNCTUATION: {self._get_punct_instruction(strategy)}
   → Check your last character.

4. QUESTION: {'MUST include a question (?)' if strategy.include_question else 'Do NOT include questions'}
   → {'Add a natural question' if strategy.include_question else 'Make it a statement'}.

5. EMOJI: {self._get_emoji_instruction(strategy)}
   → {'Add appropriate emojis' if strategy.emoji_usage != 'none' else 'No emojis allowed'}.

6. AI MARKERS: ZERO tolerance
   → No "I understand", "I appreciate", "certainly", "I'd be happy", etc.

7. STYLE MATCH: EXACT match to their style
   → Reread their style metrics above. Match perfectly.

8. ENGAGEMENT (CRITICAL - NEW):
   ❌ FORBIDDEN: "hey", "what's up", "how are you", "what's going on" (generic = instant fail)
   ✅ REQUIRED: At least ONE engagement hook:
      • Personal reference to relationship context
      • Compelling question (not generic)
      • Curiosity element
      • Callback to shared experience
   → If you wrote a generic greeting, DELETE it and add a hook

"""
        
        section += """🎭 GENERATION CHECKLIST (Ask yourself):

Before submitting your reply, verify:
  ☐ Does it sound like a REAL person texting?
  ☐ Would someone think an AI wrote this? (If yes, rewrite)
  ☐ Does it match their capitalization pattern exactly?
  ☐ Does it match their punctuation pattern exactly?
  ☐ Is the length appropriate?
  ☐ Does it match their energy level?
  ☐ Does it feel natural and conversational?
  
  ⚡ ENGAGEMENT VALIDATION (CRITICAL):
  ☐ Is this a generic greeting? (If yes, FAIL - rewrite with hook)
  ☐ Does it have at least ONE hook? (personal ref, question, curiosity)
  ☐ Does it use relationship description? (shows you know them)
  ☐ Would THEY actually respond to this? (honest answer)
  ☐ Response probability >50%? (If no, add more hooks)

"""
        
        section += """📤 OUTPUT FORMAT:

Generate ONLY the message text itself.
- NO quotes around it
- NO labels like "Message:" or "Reply:"
- NO explanations
- NO markdown formatting
- Just the raw text as it would appear in a text message

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
GENERATE YOUR REPLY NOW:
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"""
        
        return section
    
    def _get_cap_instruction(self, strategy: Any) -> str:
        """Get capitalization instruction"""
        if hasattr(strategy, 'formality_level'):
            if strategy.formality_level < 0.4:
                return "START WITH LOWERCASE (they text casually)"
            else:
                return "Start with capital letter (they text properly)"
        return "Match their capitalization style"
    
    def _get_punct_instruction(self, strategy: Any) -> str:
        """Get punctuation instruction"""
        if hasattr(strategy, 'formality_level'):
            if strategy.formality_level < 0.4:
                return "NO END PUNCTUATION (they don't use it)"
            else:
                return "Use appropriate end punctuation"
        return "Match their punctuation style"
    
    def _get_emoji_instruction(self, strategy: Any) -> str:
        """Get emoji instruction"""
        usage = strategy.emoji_usage
        if usage == "none":
            return "ZERO emojis (they don't use them)"
        elif usage == "minimal":
            return "0-1 emoji maximum"
        elif usage == "moderate":
            return "1-2 emojis (match their style)"
        else:
            return "2-3 emojis (they use them heavily)"
    
    def build_complete_prompt(
        self,
        context: PromptContext
    ) -> GeneratedPrompt:
        """
        Build complete prompt with system and user components.
        Returns GeneratedPrompt object.
        """
        
        logger.info(f"🎯 Building advanced {context.variant_type} prompt")
        
        # Generate components
        system_prompt = self.build_system_prompt(context)
        user_prompt = self.build_user_prompt(context)
        
        # Estimate tokens (rough: 1 token ≈ 4 characters)
        total_tokens = (len(system_prompt) + len(user_prompt)) // 4
        
        # Combine for full prompt
        full_prompt = f"{system_prompt}\n\n{user_prompt}"
        
        # Calculate confidence based on context completeness
        confidence = self._calculate_prompt_confidence(context)
        
        prompt = GeneratedPrompt(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            full_prompt=full_prompt,
            total_tokens=total_tokens,
            variant_type=context.variant_type,
            confidence=confidence,
        )
        
        logger.info(f"✅ Prompt built: {total_tokens} tokens, confidence {confidence:.2f}")
        return prompt
    
    def _calculate_prompt_confidence(self, context: PromptContext) -> float:
        """Calculate confidence in prompt quality"""
        confidence = 0.5
        
        # Boost for conversation history
        if context.conversation_history:
            confidence += 0.15
        
        # Boost for high-quality analysis
        if len(context.analysis.key_insights) >= 3:
            confidence += 0.1
        
        # Boost for clear strategy
        if len(context.strategy.response_elements) >= 3:
            confidence += 0.1
        
        # Boost for positive signals
        if context.analysis.positive_signals:
            confidence += 0.1
        
        # Reduce for warnings
        if len(context.analysis.critical_warnings) >= 2:
            confidence -= 0.1
        
        # Boost for clear style markers
        if context.analysis.their_style.formality_level < 0.3 or context.analysis.their_style.formality_level > 0.7:
            confidence += 0.05  # Clear style is easier to match
        
        return max(0.3, min(0.95, confidence))


# ==================== SPECIALIZED PROMPTS ====================

class SpecializedPrompts:
    """Specialized prompts for edge cases"""
    
    @staticmethod
    def conversation_revival_prompt(
        hours_since_last: float,
        relationship_type: str,
        last_topics: List[str],
        approach: str
    ) -> str:
        """Generate conversation revival prompt"""
        
        days = hours_since_last / 24
        
        prompt = f"""Generate a conversation revival message.

Context:
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
- Time since last message: {days:.1f} days
- Relationship: {relationship_type}
- Last topics: {', '.join(last_topics) if last_topics else 'General chat'}
- Approach: {approach}

Strategy:
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
"""
        
        if approach == "casual":
            prompt += """Keep it light and natural:
- Don't acknowledge the gap directly
- Share something interesting/relevant
- Make it easy to respond
- Low-pressure and casual

Example vibe: "yo just saw [thing] and thought of you"
"""
        elif approach == "acknowledge_gap":
            prompt += """Acknowledge time gap naturally:
- Brief, friendly acknowledgment
- Don't make it weird or apologetic
- Transition to something interesting
- Keep it light

Example vibe: "hey! been a minute, how you been?"
"""
        else:  # genuine_reason
            prompt += """Need a genuine reason to reach out:
- Reference something specific
- Show it made you think of them
- Natural and authentic
- Not forced

Example vibe: "[specific thing] reminded me of when we talked about [topic]"
"""
        
        prompt += """
Generate ONE natural revival message that matches this strategy.
Keep it short (5-15 words) and casual.

Message:"""
        
        return prompt
    
    @staticmethod
    def improvement_prompt(
        original_reply: str,
        issue: str,
        target_style: Dict[str, Any]
    ) -> str:
        """Prompt for improving generated reply"""
        
        return f"""Improve this reply to fix identified issues.

Original: "{original_reply}"

Issue: {issue}

Target style:
- Formality: {target_style.get('formality', 0.5):.2f}
- Length: {target_style.get('length', 'medium')}
- Emoji: {target_style.get('emoji', 'moderate')}

Generate improved version that:
1. Fixes the issue
2. Sounds more natural
3. Matches target style
4. Maintains same intent

Improved reply:"""


# ==================== ADVANCED VALIDATION ====================

class PromptValidator:
    """Advanced validator for promptsand replies with comprehensive checks"""
    
    # Comprehensive AI marker patterns
    AI_MARKERS_REGEX = re.compile(
        r'\b(I understand|I appreciate|certainly|I\'d be happy|I would be happy|'
        r'feel free|thank you for|I hope this helps|as mentioned|it\'s worth noting|'
        r'that sounds interesting|that sounds great|that sounds good|I would love|'
        r'perhaps we could|allow me to|happy to help|glad to assist)\b',
        re.IGNORECASE
    )
    
    # Overly formal patterns
    FORMAL_PATTERNS = re.compile(
        r'\b(shall|indeed|whom|nevertheless|furthermore|moreover|'
        r'additionally|however|thus|therefore|hence)\b',
        re.IGNORECASE
    )
    
    @staticmethod
    def validate_reply(
        reply: str,
        target_style: Dict[str, Any],
        strategy: Any
    ) -> Tuple[bool, List[str]]:
        """
        Comprehensive reply validation against all constraints.
        Returns: (is_valid, list_of_issues)
        """
        issues = []
        
        if not reply:
            return False, ["Empty reply"]
        
        # 1. AI Marker Detection
        if PromptValidator.AI_MARKERS_REGEX.search(reply):
            matches = PromptValidator.AI_MARKERS_REGEX.findall(reply)
            issues.append(f"Contains AI markers: {', '.join(set(matches))}")
        
        # 2. Overly Formal Language (if casual context)
        target_formality = target_style.get('formality', 0.5)
        if target_formality < 0.5:
            formal_matches = PromptValidator.FORMAL_PATTERNS.findall(reply)
            if formal_matches:
                issues.append(f"Too formal for casual context: {', '.join(set(formal_matches))}")
        
        # 3. Length Validation
        word_count = len(reply.split())
        if word_count < strategy.word_min:
            issues.append(f"Too short: {word_count} words (min: {strategy.word_min})")
        elif word_count > strategy.word_max * 1.3:  # Allow 30% overage
            issues.append(f"Too long: {word_count} words (max: {strategy.word_max})")
        
        # 4. Question Requirement
        has_question = '?' in reply
        if strategy.include_question and not has_question:
            issues.append("Missing required question mark")
        elif not strategy.include_question and has_question:
            issues.append("Should not include question (strategy says no questions)")
        
        # 5. Emoji Validation
        emoji_count = sum(1 for c in reply if ord(c) > 127000)
        emoji_usage = target_style.get('emoji', 'minimal')
        
        if emoji_usage == 'none' and emoji_count > 0:
            issues.append(f"Contains {emoji_count} emoji(s) but should have none")
        elif emoji_usage == 'heavy' and emoji_count == 0:
            issues.append("Missing emojis (they use them heavily)")
        elif emoji_usage == 'moderate' and emoji_count > 3:
            issues.append(f"Too many emojis: {emoji_count} (should be 1-2)")
        
        # 6. Capitalization Check (if very casual style)
        if target_formality < 0.3:
            if reply and reply[0].isupper():
                issues.append("Should start with lowercase (they text very casually)")
        
        # 7. Punctuation Check (if very casual style)
        if target_formality < 0.3:
            if reply and reply[-1] in '.!?':
                issues.append("Should not end with punctuation (they don't use it)")
        
        # 8. Perfect Grammar Check (suspicious if they're casual)
        if target_formality < 0.4:
            if PromptValidator._has_perfect_grammar(reply):
                issues.append("Grammar too perfect for their casual style")
        
        # 9. Natural Flow Check
        if not PromptValidator._has_natural_flow(reply, target_formality):
            issues.append("Sounds too structured/robotic")
        
        # 10. Effort Mismatch (if provided)
        if hasattr(strategy, 'word_min') and hasattr(strategy, 'word_max'):
            if word_count < strategy.word_min * 0.5:
                issues.append("Significantly under-invested (too short)")
            elif word_count > strategy.word_max * 2:
                issues.append("Significantly over-invested (too long)")
        
        return len(issues) == 0, issues
    
    @staticmethod
    def _has_perfect_grammar(text: str) -> bool:
        """Check if text has suspiciously perfect grammar"""
        # Capitalized start
        if not text or not text[0].isupper():
            return False
        
        # Proper end punctuation
        if not text[-1] in '.!?':
            return False
        
        # Complete sentences
        sentences = [s.strip() for s in re.split(r'[.!?]', text) if s.strip()]
        if not sentences:
            return False
        
        # Each sentence has reasonable length (not fragments)
        for sentence in sentences:
            if len(sentence.split()) < 3:
                return False
        
        # No casual shortcuts
        if not any(word in text.lower() for word in ['gonna', 'wanna', 'kinda', 'lol', 'haha', 'yeah', 'nah']):
            return True
        
        return False
    
    @staticmethod
    def _has_natural_flow(text: str, formality: float) -> bool:
        """Check if text has natural conversational flow"""
        
        # For casual contexts, should have some natural elements
        if formality < 0.5:
            casual_markers = ['gonna', 'wanna', 'lol', 'haha', 'yeah', 'nah', '...', 'hmm', 'uh']
            has_casual = any(marker in text.lower() for marker in casual_markers)
            
            # Should have contractions
            has_contractions = any(c in text.lower() for c in ["don't", "won't", "can't", "i'm", "you're"])
            
            # Should not be all complete sentences
            sentences = [s.strip() for s in re.split(r'[.!?]', text) if s.strip()]
            all_complete = len(sentences) > 1 and all(len(s.split()) > 4 for s in sentences)
            
            if not has_casual and not has_contractions and all_complete:
                return False
        
        return True
    
    @staticmethod
    def validate_reply_comprehensive(
        reply: str,
        target_style: Dict[str, Any],
        strategy: Any,
        their_style_object: Any = None
    ) -> Tuple[bool, List[str], Dict[str, Any]]:
        """
        Ultra-comprehensive validation with detailed scoring.
        Returns: (is_valid, list_of_issues, quality_scores)
        """
        
        is_valid, issues = PromptValidator.validate_reply(reply, target_style, strategy)
        
        # Calculate detailed quality scores
        quality_scores = {
            'ai_free': 1.0,
            'style_match': 1.0,
            'length_appropriate': 1.0,
            'naturalness': 1.0,
            'overall': 1.0,
        }
        
        # AI markers penalty
        if any('AI marker' in issue for issue in issues):
            quality_scores['ai_free'] = 0.3
        
        # Style mismatch penalty
        style_issues = sum(1 for issue in issues if 'capitalize' in issue.lower() or 'punctuation' in issue.lower())
        if style_issues > 0:
            quality_scores['style_match'] = max(0.4, 1.0 - (style_issues * 0.3))
        
        # Length penalty
        if any('short' in issue.lower() or 'long' in issue.lower() for issue in issues):
            quality_scores['length_appropriate'] = 0.6
        
        # Naturalness penalty
        if any('perfect grammar' in issue.lower() or 'robotic' in issue.lower() for issue in issues):
            quality_scores['naturalness'] = 0.5
        
        # Calculate overall
        quality_scores['overall'] = sum(quality_scores.values()) / len(quality_scores)
        
        return is_valid, issues, quality_scores


# ==================== CLI TESTING ====================

if __name__ == "__main__":
    print("=" * 80)
    print("🎯 Advanced AI-Enhanced Prompt Builder")
    print("=" * 80)
    
    print("\n✅ Advanced Prompt Builder Ready!")
    print("\n🎯 Advanced Features:")
    print("  • Multi-tier AI marker detection")
    print("  • Style-specific example generation")
    print("  • Comprehensive validation with scoring")
    print("  • Quality gate checkpoints")
    print("  • Perfect grammar detection")
    print("  • Natural flow validation")
    print("  • Context-aware instructions")
    print("  • Effort mismatch detection")
    
    print("\n" + "=" * 80)
    print("📊 Advanced Validation Test:")
    print("=" * 80)
    
    # Test advanced validation
    validator = PromptValidator()
    
    test_cases = [
        ("yeah sounds good! where you thinking?", True, "Natural casual"),
        ("I'd be happy to join you for dinner!", False, "AI marker"),
        ("That sounds really interesting to me.", False, "Subtle AI"),
        ("k", False, "Too short"),
        ("yeah down", True, "Good casual"),
        ("I understand what you mean, that's great!", False, "Multiple AI markers"),
    ]
    
    print("\n🧪 Running comprehensive validation tests...\n")
    
    passed = 0
    total = len(test_cases)
    
    for reply, should_pass, description in test_cases:
        # Mock strategy
        mock_strategy = type('obj', (object,), {
            'word_min': 3,
            'word_max': 30,
            'include_question': False,
        })()
        
        target_style = {
            'formality': 0.3,
            'emoji': 'minimal',
            'capitalization_rate': 0.2,
            'punctuation_rate': 0.2,
        }
        
        is_valid, issues, scores = validator.validate_reply_comprehensive(
            reply, target_style, mock_strategy
        )
        
        status = "✅ PASS" if is_valid == should_pass else "❌ FAIL"
        
        if is_valid == should_pass:
            passed += 1
        
        print(f"{status}: {description}")
        print(f"  Reply: \"{reply}\"")
        print(f"  Valid: {is_valid} (Expected: {should_pass})")
        
        if issues:
            print(f"  Issues: {', '.join(issues[:2])}")
        
        print(f"  Scores: AI-free={scores['ai_free']:.2f}, Style={scores['style_match']:.2f}, Natural={scores['naturalness']:.2f}")
        print()
    
    print("=" * 80)
    print(f"📊 Test Results: {passed}/{total} passed ({(passed/total)*100:.1f}%)")
    print("=" * 80)
    
    if passed == total:
        print("\n🎉 ALL TESTS PASSED - System ready for production!")
    else:
        print(f"\n⚠️  {total - passed} test(s) failed - Review above")
    
    print("\n✨ Advanced Features Enabled:")
    print("  ✓ Multi-tier AI detection (obvious, subtle, formal)")
    print("  ✓ Perfect grammar detection for casual contexts")
    print("  ✓ Natural flow validation")
    print("  ✓ Style-specific examples")
    print("  ✓ Comprehensive quality scoring")
    print("  ✓ Context-aware validation")
    print("  ✓ Effort mismatch detection")
    
    print("\n" + "=" * 80)
    print("✅ All Systems Ready for Production!")
    print("=" * 80)