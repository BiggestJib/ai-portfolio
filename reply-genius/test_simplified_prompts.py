"""
Test Simplified Prompts - Quick validation
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))

def test_simplified_prompts():
    print("=" * 80)
    print("🧪 TESTING SIMPLIFIED PROMPTS")
    print("=" * 80)
    
    from prompts.simplified_prompts import SimplifiedPromptBuilder, PromptContext
    from core.conversation_analyzer import ConversationAnalyzer
    from core.strategy_engine import StrategyEngine
    
    # Analyze conversation
    analyzer = ConversationAnalyzer()
    analysis = analyzer.analyze_full_conversation(
        their_latest_message="Love it that way",
        conversation_history="""You: Good evening. Sorry for the random text. I just found your number saved on my phone and realized we've never actually spoken. Just wanted to politely say hello. I'm Alex.
Them: What name did you save my number with
You: lol yeah i did save you as Contact gain24 i was just tryna figure out who you were when i saw your pic and decided to hit you up since we'd never talked before
Them: I have never done those contact gain stuff
Them: But anyways
You: lol that's wild about the contact gain thing so you definitely didn't save me like that what else did you save me as then
Them: This is an unknown number?
Them: No previous chat Just your number
You: i'm not sure how i got your number but i figured i'd shoot you a text since we've never actually talked before
Them: Okay.
You: so what's the story behind your name, fejilove? it's kinda unusual, isn't it?""",
        relationship_type="dating_interested",
        user_gender="male",
        their_gender="female",
        relationship_description="Girl I met through contact exchange, her name is Fej ilove, seems interested but cautious"
    )
    
    # Generate strategy
    strategy_engine = StrategyEngine()
    strategies = strategy_engine.generate_all_variants(analysis)
    
    # Test simplified prompt builder
    builder = SimplifiedPromptBuilder()
    
    print("\n🎯 Building SIMPLIFIED prompt for BALANCED variant\n")
    
    context = PromptContext(
        their_message="Love it that way",
        conversation_history="You: so what's the story behind your name, fejilove? it's kinda unusual, isn't it?\nThem: Love it that way",
        analysis=analysis,
        strategy=strategies['balanced'],
        variant_type='balanced',
        user_gender='male',
        their_gender='female'
    )
    
    prompt = builder.build_complete_prompt(context)
    
    print(f"✅ Prompt Generated!")
    print(f"   Total Tokens: {prompt.total_tokens}")
    print(f"   Confidence: {prompt.confidence:.2f}")
    print(f"   Variant: {prompt.variant_type}")
    print("\n" + "=" * 80)
    print("SYSTEM PROMPT:")
    print("=" * 80)
    print(prompt.system_prompt[:1000] + "..." if len(prompt.system_prompt) > 1000 else prompt.system_prompt)
    print("\n" + "=" * 80)
    print("USER PROMPT:")
    print("=" * 80)
    print(prompt.user_prompt)
    
    # Verify it's much shorter than before
    if prompt.total_tokens < 1000:
        print(f"\n✅ SUCCESS! Prompt is concise ({prompt.total_tokens} tokens vs ~2700 before)")
        return True
    else:
        print(f"\n⚠️  WARNING: Prompt still too long ({prompt.total_tokens} tokens)")
        return False

if __name__ == "__main__":
    try:
        success = test_simplified_prompts()
        sys.exit(0 if success else 1)
    except Exception as e:
        print(f"\n❌ TEST FAILED: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
