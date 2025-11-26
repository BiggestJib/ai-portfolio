"""
Test Real Generation with Simplified Prompts
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))

import asyncio

async def test_real_generation():
    print("=" * 80)
    print("🧪 TESTING REAL GENERATION - Simplified Prompts")
    print("=" * 80)
    
    from core.multi_model_engine import MultiModelEngine, GenerationRequest
    from core.conversation_analyzer import ConversationAnalyzer
    from core.strategy_engine import StrategyEngine
    from core.response_validator import ResponseValidator
    
    # Real conversation from user's example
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
        relationship_description="Girl I met through contact exchange, her name is Fejilove, seems interested but cautious"
    )
    
    print(f"✅ Analyzed conversation: {analysis.trajectory.phase.value}")
    
    # Generate strategies
    strategy_engine = StrategyEngine()
    strategies = strategy_engine.generate_all_variants(analysis)
    
    print(f"✅ Generated strategies")
    
    # Initialize engine
    engine = MultiModelEngine()
    validator = ResponseValidator()
    
    print(f"\n🎯 Generating BALANCED reply with simplified prompts\n")
    
    conversation_hist = """You: Good evening. Sorry for the random text. I just found your number saved on my phone and realized we've never actually spoken. Just wanted to politely say hello. I'm Alex.
Them: What name did you save my number with
You: lol yeah i did save you as Contact gain24 i was just tryna figure out who you were when i saw your pic and decided to hit you up since we'd never talked before
Them: I have never done those contact gain stuff  
Them: But anyways
You: lol that's wild about the contact gain thing so you definitely didn't save me like that what else did you save me as then
Them: This is an unknown number?
Them: No previous chat Just your number
You: i'm not sure how i got your number but i figured i'd shoot you a text since we've never actually talked before
Them: Okay.
You: so what's the story behind your name, fejilove? it's kinda unusual, isn't it?"""
    
    # Generate request
    request = GenerationRequest(
        their_message="Love it that way",
        conversation_history=conversation_hist,
        analysis=analysis,
        strategy=strategies['balanced'],
        variant_type='balanced',
        models=['groq'],
        enable_humanization=True,
        enable_validation=True,
        quality_threshold=5.5
    )
    
    # Generate
    result = await engine.generate_variant(request)
    
    print("\n" + "=" * 80)
    print("📊 GENERATION RESULT")
    print("=" * 80)
    
    if result.selected_reply:
        reply = result.selected_reply
        print(f"✅ Generated Reply: \"{reply}\"")
        print(f"   Confidence: {result.confidence:.2f}")
        print(f"   Quality Gate: {'✅ PASSED' if result.quality_gate_passed else '❌ FAILED'}")
        
        # Validate
        is_valid, score, issues = validator.validate_reply(
            reply,
            "Love it that way",
            target_min_words=3,
            target_max_words=15,
            variant_type="balanced"
        )
        
        word_count = len(reply.split())
        
        print(f"\n📏 Validation:")
        print(f"   Valid: {'✅ YES' if is_valid else '❌ NO'}")
        print(f"   Score: {score:.1f}/10")
        print(f"   Word Count: {word_count} words")
        
        if issues:
            print(f"   Issues:")
            for issue in issues:
                print(f"      - {issue}")
        
        # Check against the BAD example
        print(f"\n🎯 Quality Check:")
        print(f"   Old (BAD): 62 words, incoherent rambling")
        print(f"   New: {word_count} words, {'coherent' if is_valid else 'needs work'}")
        
        if word_count <= 20 and is_valid:
            print(f"\n✅ SUCCESS! Reply is concise and coherent!")
            return True
        else:
            print(f"\n⚠️  Still needs improvement")
            return False
    else:
        print("❌ No reply generated")
        return False

if __name__ == "__main__":
    try:
        success = asyncio.run(test_real_generation())
        sys.exit(0 if success else 1)
    except Exception as e:
        print(f"\n❌ TEST FAILED: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
