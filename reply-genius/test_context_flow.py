"""
Comprehensive Context Flow Test
Verifies that ALL context flows correctly from input → analysis → simplified prompts
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))

import asyncio

async def test_complete_context_flow():
    print("=" * 80)
    print("🧪 TESTING COMPLETE CONTEXT FLOW")
    print("=" * 80)
    
    from core.conversation_analyzer import ConversationAnalyzer
    from core.strategy_engine import StrategyEngine
    from prompts.simplified_prompts import SimplifiedPromptBuilder, PromptContext
    
    # 1. DEFINE ALL CONTEXT
    print("\n1️⃣  Setting up test context...")
    
    conversation_history = """You: Hey! How was your weekend?
Them: It was good! Went hiking with some friends
You: Nice! Where did you go?
Them: Up in the mountains, the views were insane
You: That sounds amazing! Did you take any pics?"""
    
    their_latest_message = "yeah i got some great shots, i'll send them later"
    
    relationship_description = "Girl I've been dating for 2 weeks, met on Hinge, she's really into outdoors and photography, seems interested but taking it slow"
    
    relationship_type = "dating_interested"
    user_gender = "male"
    their_gender = "female"
    
    print(f"   ✅ Conversation history: {len(conversation_history)} characters")
    print(f"   ✅ Relationship description: '{relationship_description[:50]}...'")
    print(f"   ✅ Relationship type: {relationship_type}")
    print(f"   ✅ Latest message: '{their_latest_message}'")
    
    # 2. ANALYZE with ALL context
    print("\n2️⃣  Running analysis with context...")
    
    analyzer = ConversationAnalyzer()
    analysis = analyzer.analyze_full_conversation(
        their_latest_message=their_latest_message,
        conversation_history=conversation_history,
        relationship_type=relationship_type,
        user_gender=user_gender,
        their_gender=their_gender,
        relationship_description=relationship_description
    )
    
    # Verify analysis captured everything
    print("\n   📊 Analysis captured:")
    print(f"      • Profile name: {analysis.context.relationship_profile.name}")
    print(f"      • Relationship description: {analysis.context.relationship_description[:50] if analysis.context.relationship_description else 'NONE'}...")
    print(f"      • User gender: {analysis.context.user_gender}")
    print(f"      • Their gender: {analysis.context.their_gender}")
    print(f"      • Phase: {analysis.trajectory.phase.value}")
    print(f"      • Their style - formality: {analysis.their_style.formality_level:.2f}")
    
    if not analysis.context.relationship_description:
        print("   ❌ FAILED: Relationship description not in analysis!")
        return False
    
    print("   ✅ Analysis contains all context")
    
    # 3. GENERATE STRATEGY
    print("\n3️⃣  Generating strategy...")
    
    strategy_engine = StrategyEngine()
    strategies = strategy_engine.generate_all_variants(analysis)
    
    print(f"   ✅ Generated strategies for: {list(strategies.keys())}")
    
    # 4. BUILD SIMPLIFIED PROMPT
    print("\n4️⃣  Building simplified prompt...")
    
    builder = SimplifiedPromptBuilder()
    
    context = PromptContext(
        their_message=their_latest_message,
        conversation_history=conversation_history,
        analysis=analysis,
        strategy=strategies['balanced'],
        variant_type='balanced',
        user_gender=user_gender,
        their_gender=their_gender
    )
    
    prompt = builder.build_complete_prompt(context)
    
    print(f"   ✅ Prompt built: {prompt.total_tokens} tokens")
    print(f"   ✅ Confidence: {prompt.confidence:.2f}")
    
    # 5. VERIFY PROMPT CONTAINS ALL CONTEXT
    print("\n5️⃣  Verifying prompt contains all context...")
    
    system_prompt = prompt.system_prompt
    user_prompt = prompt.user_prompt
    full_prompt = prompt.full_prompt
    
    checks = {
        "Relationship description in prompt": relationship_description[:30] in system_prompt,
        "Profile name in prompt": analysis.context.relationship_profile.name in system_prompt,
        "User gender in prompt": user_gender in system_prompt,
        "Their gender in prompt": their_gender in system_prompt,
        "Latest message in prompt": their_latest_message in user_prompt,
        "Conversation history in prompt": "mountains" in user_prompt or "hiking" in user_prompt,
        "Phase in prompt": analysis.trajectory.phase.value.replace('_', ' ') in user_prompt,
    }
    
    print("\n   📋 Context verification:")
    all_passed = True
    for check, result in checks.items():
        status = "✅" if result else "❌"
        print(f"      {status} {check}")
        if not result:
            all_passed = False
    
    if not all_passed:
        print("\n   ❌ FAILED: Some context missing from prompt!")
        print("\n   DEBUG - System Prompt Preview:")
        print(system_prompt[:500])
        print("\n   DEBUG - User Prompt Preview:")
        print(user_prompt[:500])
        return False
    
    # 6. SHOW ACTUAL PROMPT PREVIEW
    print("\n6️⃣  Prompt preview (first 800 chars)...")
    print("\n   " + "─" * 76)
    print("   SYSTEM PROMPT:")
    print("   " + "─" * 76)
    print(system_prompt[:800])
    print("\n   " + "─" * 76)
    print("   USER PROMPT:")
    print("   " + "─" * 76)
    print(user_prompt[:800])
    print("   " + "─" * 76)
    
    # 7. FINAL SUMMARY
    print("\n" + "=" * 80)
    print("✅ CONTEXT FLOW TEST PASSED")
    print("=" * 80)
    print("\n📊 Summary:")
    print(f"   ✓ Conversation history: {len(conversation_history)} chars → Included in prompt")
    print(f"   ✓ Relationship description: '{relationship_description[:40]}...' → Included")
    print(f"   ✓ Relationship type: {relationship_type} → Profile selected")
    print(f"   ✓ Profile: {analysis.context.relationship_profile.name} → In prompt")
    print(f"   ✓ User/Their gender: {user_gender}/{their_gender} → In prompt")
    print(f"   ✓ Conversation phase: {analysis.trajectory.phase.value} → In prompt")
    print(f"   ✓ Their style: Analyzed and matched")
    print("\n🎯 The LLM receives FULL context to generate intelligent, personalized replies!")
    
    return True

if __name__ == "__main__":
    try:
        success = asyncio.run(test_complete_context_flow())
        sys.exit(0 if success else 1)
    except Exception as e:
        print(f"\n❌ TEST FAILED: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
