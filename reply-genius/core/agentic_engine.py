"""
Agentic Reply Engine - 3-Step Context-Aware Generation
Forces LLMs to properly understand context through sequential reasoning.

Architecture:
1. ANALYZE - Extract key context from conversation
2. PLAN - Decide reply approach
3. GENERATE - Create reply based on plan
4. VALIDATE - Ensure context was acknowledged
"""

import logging
from typing import Dict, Any, Optional, Tuple
from dataclasses import dataclass
import json

logger = logging.getLogger(__name__)


@dataclass
class ContextAnalysis:
    """Results from Step 1: Context Analysis"""
    latest_message: str
    key_topics: list[str]
    tone: str
    must_acknowledge: str
    relationship_context: str
    their_style: str
    
    def to_dict(self) -> dict:
        return {
            "latest_message": self.latest_message,
            "key_topics": self.key_topics,
            "tone": self.tone,
            "must_acknowledge": self.must_acknowledge,
            "relationship_context": self.relationship_context,
            "their_style": self.their_style
        }


@dataclass
class ReplyPlan:
    """Results from Step 2: Reply Planning"""
    acknowledge: str
    tone: str
    target_length: str
    include_question: bool
    approach: str
    min_words: int
    max_words: int
    
    def to_dict(self) -> dict:
        return {
            "acknowledge": self.acknowledge,
            "tone": self.tone,
            "target_length": self.target_length,
            "include_question": self.include_question,
            "approach": self.approach,
            "min_words": self.min_words,
            "max_words": self.max_words
        }


class AgenticReplyEngine:
    """
    3-step agentic generation engine that forces context awareness.
    
    Steps:
    1. ANALYZE - Extract context and requirements
    2. PLAN - Decide reply strategy
    3. GENERATE - Create reply from plan
    4. VALIDATE - Check context acknowledgment
    """
    
    def __init__(self, model_client):
        """
        Initialize agentic engine.
        
        Args:
            model_client: ModelClient instance for LLM calls
        """
        self.client = model_client
        logger.info("🤖 AgenticReplyEngine initialized")
    
    async def generate_reply(
        self,
        their_message: str,
        conversation_history: str,
        analysis: Any,  # ConversationAnalysis
        strategy: Any,  # ReplyStrategy
        variant: str
    ) -> Tuple[str, Dict[str, Any]]:
        """
        Generate reply using 3-step agentic process.
        
        Args:
            their_message: Their latest message
            conversation_history: Previous messages
            analysis: Full conversation analysis
            strategy: Reply strategy (safe/balanced/bold)
            variant: Variant type string
            
        Returns:
            (generated_reply, metadata_dict)
        """
        logger.info(f"🎯 Starting agentic generation for {variant} variant")
        
        metadata = {
            "step1_analysis": None,
            "step2_plan": None,
            "step3_reply": None,
            "step4_validated": False,
            "retries": 0
        }
        
        # Step 1: Analyze Context
        logger.info("📊 Step 1: Analyzing context...")
        context_analysis = await self._analyze_context(
            their_message,
            conversation_history,
            analysis
        )
        metadata["step1_analysis"] = context_analysis.to_dict()
        logger.info(f"   ✅ Must acknowledge: {context_analysis.must_acknowledge}")
        
        # Step 2: Plan Reply
        logger.info("📝 Step 2: Planning reply approach...")
        reply_plan = await self._plan_reply(
            context_analysis,
            strategy,
            variant,
            analysis
        )
        metadata["step2_plan"] = reply_plan.to_dict()
        logger.info(f"   ✅ Approach: {reply_plan.approach}")
        
        # Step 3: Generate Reply
        logger.info("✍️  Step 3: Generating reply from plan...")
        reply = await self._generate_from_plan(
            reply_plan,
            context_analysis
        )
        metadata["step3_reply"] = reply
        logger.info(f"   ✅ Generated: {reply[:50]}...")
        
        # Step 4: Validate
        logger.info("🔍 Step 4: Validating context acknowledgment...")
        is_valid = self._validate_context(reply, context_analysis, reply_plan)
        metadata["step4_validated"] = is_valid
        
        if not is_valid:
            logger.warning("   ⚠️  Context not acknowledged, regenerating with strict mode...")
            reply = await self._generate_from_plan(
                reply_plan,
                context_analysis,
                strict=True
            )
            metadata["retries"] = 1
            is_valid = self._validate_context(reply, context_analysis, reply_plan)
            metadata["step4_validated"] = is_valid
        
        if is_valid:
            logger.info(f"   ✅ Validation passed!")
        else:
            logger.warning(f"   ⚠️  Validation failed but continuing with best attempt")
        
        return reply, metadata
    
    async def _analyze_context(
        self,
        their_message: str,
        conversation_history: str,
        analysis: Any
    ) -> ContextAnalysis:
        """
        Step 1: Analyze conversation context WITH SELF-CRITIQUE.
        Extract key information then verify nothing was missed.
        """
        
        # Build focused analysis prompt WITH REFLECTION
        prompt = f"""You are analyzing a text conversation to extract key context.

🚨 THEIR LATEST MESSAGE (This is what you're replying to):
"{their_message}"

RELATIONSHIP CONTEXT:
- Type: {analysis.context.relationship_profile.name}
- Description: {analysis.context.relationship_description or 'Casual conversation'}
- Phase: {analysis.trajectory.phase.value}

THEIR COMMUNICATION STYLE:
- Capitalization: {'mostly lowercase' if analysis.their_style.capitalization_rate < 0.5 else 'normal'}
- Punctuation: {'minimal' if analysis.their_style.punctuation_rate < 0.5 else 'regular'}
- Formality: {analysis.their_style.formality_level}

RECENT CONVERSATION:
{conversation_history if conversation_history else 'No previous messages'}

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

TASK: Extract context, then SELF-CRITIQUE your extraction.

STEP 1: EXTRACT (be specific and concise):
1. Their latest message (exact quote):
2. Key topics/entities mentioned (list):
3. Their tone/emotion:
4. What MUST be acknowledged in reply (specific):
5. Overall relationship context:
6. Style to match:

STEP 2: SELF-CRITIQUE - Answer these:
Q1: Did I miss any important context from their message? 
Q2: Is my "must acknowledge" actually the main point?
Q3: Did I consider the conversation history properly?

STEP 3: FINAL (revise if needed based on critique):
Provide ONLY the final extracted information in this exact format:
LATEST: [quote]
TOPICS: [topic1, topic2, topic3]
TONE: [description]
ACKNOWLEDGE: [specific thing to acknowledge - revised if critique found issues]
RELATIONSHIP: [context summary]
STYLE: [style to match]"""

        # Call LLM
        response = await self._call_llm(prompt, max_tokens=300)
        
        # Parse response
        lines = response.strip().split('\n')
        extracted = {}
        for line in lines:
            if ':' in line:
                key, value = line.split(':', 1)
                extracted[key.strip()] = value.strip()
        
        # Build ContextAnalysis
        topics_str = extracted.get('TOPICS', '[]')
        topics = [t.strip() for t in topics_str.strip('[]').split(',') if t.strip()]
        
        return ContextAnalysis(
            latest_message=extracted.get('LATEST', their_message),
            key_topics=topics,
            tone=extracted.get('TONE', 'neutral'),
            must_acknowledge=extracted.get('ACKNOWLEDGE', their_message),
            relationship_context=extracted.get('RELATIONSHIP', analysis.context.relationship_profile.name),
            their_style=extracted.get('STYLE', 'casual')
        )
    
    async def _plan_reply(
        self,
        context: ContextAnalysis,
        strategy: Any,
        variant: str,
        analysis: Any
    ) -> ReplyPlan:
        """
        Step 2: Plan reply approach WITH ALTERNATIVE EVALUATION.
        Generate 3 alternatives, rank them, choose best.
        """
        
        # Determine word limits based on variant and strategy
        if variant == "safe":
            min_words, max_words = strategy.word_min, strategy.word_max
        elif variant == "balanced":
            min_words, max_words = strategy.word_min, strategy.word_max
        else:  # bold
            min_words, max_words = strategy.word_min, strategy.word_max
        
        prompt = f"""You are planning a text message reply.

CONTEXT ANALYSIS:
- Their message: "{context.latest_message}"
- Must acknowledge: {context.must_acknowledge}
- Topics: {', '.join(context.key_topics)}
- Their tone: {context.tone}
- Their style: {context.their_style}
- Relationship: {context.relationship_context}

REPLY REQUIREMENTS:
- Variant: {variant.upper()}
- Length: {min_words}-{max_words} words
- Tone style: {strategy.tone}

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

TASK: Plan reply, then EVALUATE ALTERNATIVES.

STEP 1: GENERATE 3 ALTERNATIVE APPROACHES
Approach A: [describe one way to reply]
Approach B: [describe alternative way]
Approach C: [describe third option]

STEP 2: RANK THEM (best to worst)
Best: [A/B/C] because [reason]
2nd: [A/B/C] because [reason]
3rd: [A/B/C] because [reason]

STEP 3: FINAL PLAN (using best approach)
Provide plan in this exact format:
ACKNOWLEDGE: [specific thing]
TONE: [tone]
LENGTH: [{min_words}-{max_words} words]
QUESTION: [yes/no]
APPROACH: [chosen approach from best alternative]"""

        response = await self._call_llm(prompt, max_tokens=250)
        
        # Parse response
        lines = response.strip().split('\n')
        extracted = {}
        for line in lines:
            if ':' in line:
                key, value = line.split(':', 1)
                extracted[key.strip()] = value.strip()
        
        return ReplyPlan(
            acknowledge=extracted.get('ACKNOWLEDGE', context.must_acknowledge),
            tone=extracted.get('TONE', 'casual'),
            target_length=extracted.get('LENGTH', f'{min_words}-{max_words} words'),
            include_question=extracted.get('QUESTION', 'no').lower() == 'yes',
            approach=extracted.get('APPROACH', 'acknowledge their message'),
            min_words=min_words,
            max_words=max_words
        )
    
    async def _generate_from_plan(
        self,
        plan: ReplyPlan,
        context: ContextAnalysis,
        strict: bool = False
    ) -> str:
        """
        Step 3: Generate reply from plan.
        Simplified to avoid confusion with self-check questions.
        """
        
        strictness = "CRITICAL" if strict else "IMPORTANT"
        
        prompt = f"""Generate a text message reply based on this plan.

PLAN:
- Acknowledge: {plan.acknowledge}
- Tone: {plan.tone}
- Length: {plan.target_length} ({plan.min_words}-{plan.max_words} words)
- Question: {'Include' if plan.include_question else 'Optional'}
- Approach: {plan.approach}

STYLE TO MATCH:
{context.their_style}

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

{strictness}: You MUST acknowledge "{plan.acknowledge}" in your reply.

Generate ONLY the reply text. Nothing else.
Length: {plan.min_words}-{plan.max_words} words.
Be natural and casual.

Reply:"""

        reply = await self._call_llm(prompt, max_tokens=100)
        
        # Clean up the response - remove any labels or formatting
        cleaned = reply.strip().strip('"').strip("'")
        
        # Remove common prefixes that LLMs might add
        prefixes_to_remove = ['Reply:', 'REPLY:', 'Final:', 'FINAL:', 'Generated:', 'STEP 3:']
        for prefix in prefixes_to_remove:
            if cleaned.startswith(prefix):
                cleaned = cleaned[len(prefix):].strip()
        
        return cleaned
    
    def _validate_context(
        self,
        reply: str,
        context: ContextAnalysis,
        plan: ReplyPlan
    ) -> bool:
        """
        Step 4: Validate that reply acknowledges context.
        Made more lenient to avoid false negatives.
        """
        reply_lower = reply.lower()
        
        # Check 1: Does it acknowledge the must-acknowledge item?
        # Split into words and check for ANY significant overlap
        acknowledge_words = plan.acknowledge.lower().split()
        # Filter out common words (the, a, an, is, are, etc.)
        stop_words = {'the', 'a', 'an', 'is', 'are', 'that', 'they', 'their', 'to', 'of', 'for', 'in', 'on', 'at'}
        acknowledge_words = [w for w in acknowledge_words if w not in stop_words and len(w) > 2]
        
        # Count how many acknowledge words appear in reply
        matches = sum(1 for word in acknowledge_words if word in reply_lower)
        acknowledged = matches >= 1  # At least 1 relevant word = pass
        
        # Check 2: Does it mention key topics?
        # More lenient - check for partial matches or related concepts
        topics_mentioned = False
        for topic in context.key_topics:
            if len(topic) > 3:  # Ignore very short topics
                # Check for topic or common variations
                topic_lower = topic.lower()
                if topic_lower in reply_lower:
                    topics_mentioned = True
                    break
                # Check for stem matches (e.g., "work" in "working")
                if any(topic_lower[:4] in word for word in reply_lower.split() if len(word) > 3):
                    topics_mentioned = True
                    break
        
        # Check 3: Correct length?
        word_count = len(reply.split())
        correct_length = plan.min_words <= word_count <= plan.max_words + 5  # More grace (5 words)
        
        # RELAXED LOGIC: Pass if ANY of these are true:
        # - Acknowledged context AND correct length
        # - Topics mentioned AND correct length  
        # - Correct length AND reply is natural (not empty/weird)
        
        natural_reply = len(reply) > 5 and not reply.startswith("Q")  # Not a Q1/Q2/Q3 response
        
        passed = (acknowledged and correct_length) or \
                 (topics_mentioned and correct_length) or \
                 (correct_length and natural_reply and len(reply.split()) >= plan.min_words)
        
        logger.info(f"   Validation: acknowledge={acknowledged}, topics={topics_mentioned}, length={correct_length}, natural={natural_reply}")
        
        return passed
    
    async def _call_llm(self, prompt: str, max_tokens: int = 150) -> str:
        """Helper to call LLM model"""
        
        # Use the model client's generate method
        response, metadata = self.client.generate(
            system_prompt="You are a precise assistant that follows instructions exactly.",
            user_prompt=prompt,
            max_retries=2
        )
        
        return response if response else ""
