"""
Real Conversation Evaluation
Analyzes the Priscilla conversation and evaluates reply quality
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))

def evaluate_priscilla_conversation():
    print("=" * 80)
    print("🔍 EVALUATING REAL CONVERSATION - Priscilla")
    print("=" * 80)
    
    # THE CONVERSATION
    conversation = """You: Good evening. Sorry for the random text. I just found your number saved on my phone and realized we've never actually spoken. Just wanted to politely say hello. I'm Alex.
Them: Good evening
Them: I'm Priscilla"""
    
    their_latest = "I'm Priscilla"
    
    # THE GENERATED REPLIES (what the system produced)
    generated_replies = {
        "variant_1": "hey Priscilla so random contacts are kinda like surprise gifts or something whats your part of Nigeria like",
        "variant_2": "hey Priscilla no idea how I got your number maybe we met at a party or something and I forgot you live in Lagos or Abuja or something",
        "variant_3": "Hey Priscilla nice to finally talk to you properly I'm kinda bad with names and faces so I'm not really sure how we know each other my memory is kinda shot"
    }
    
    print("\n📝 CONVERSATION:")
    print(conversation)
    print(f"\n💬 Their Latest: \"{their_latest}\"")
    
    print("\n" + "=" * 80)
    print("❌ PROBLEM ANALYSIS")
    print("=" * 80)
    
    # Analyze each reply
    from core.response_validator import ResponseValidator
    validator = ResponseValidator()
    
    for name, reply in generated_replies.items():
        word_count = len(reply.split())
        
        print(f"\n🔴 {name.upper()}:")
        print(f"   Reply: \"{reply}\"")
        print(f"   Word count: {word_count} words")
        
        # Validate
        is_valid, score, issues = validator.validate_reply(
            reply,
            their_latest,
            target_min_words=5,
            target_max_words=15,
            variant_type="balanced"
        )
        
        print(f"   Valid: {'✅' if is_valid else '❌'}")
        print(f"   Score: {score:.1f}/10")
        
        if issues:
            print(f"   Issues:")
            for issue in issues:
                print(f"      • {issue}")
        
        # Additional analysis
        print(f"   Problems:")
        
        if word_count > 15:
            print(f"      ❌ WAY TOO LONG ({word_count} words vs 5-15 max)")
        
        if "kinda like surprise gifts" in reply or "memory is kinda shot" in reply:
            print(f"      ❌ OVER-EXPLAINING - Unnecessary metaphors/explanations")
        
        if "Nigeria" in reply or "Lagos" in reply or "Abuja" in reply:
            print(f"      ❌ WEIRD ASSUMPTIONS - Mentioning locations without context")
        
        if "party" in reply:
            print(f"      ❌ AWKWARD GUESSING - Making up scenarios")
        
        if reply.count("or something") > 1 or "kinda" in reply:
            print(f"      ❌ FILLER WORDS - Too many 'kinda', 'or something'")
        
        topics = []
        if "random contacts" in reply or "surprise gifts" in reply:
            topics.append("random contacts")
        if "Nigeria" in reply or "Lagos" in reply:
            topics.append("location")
        if "party" in reply:
            topics.append("how we met")
        if "bad with names" in reply or "memory" in reply:
            topics.append("memory issues")
        
        if len(topics) > 1:
            print(f"      ❌ MULTIPLE TOPICS - Trying to cover: {', '.join(topics)}")
    
    print("\n" + "=" * 80)
    print("✅ WHAT SHOULD BE GENERATED")
    print("=" * 80)
    
    better_replies = {
        "Safe": "hey Priscilla! nice to meet you officially",
        "Balanced": "hey Priscilla nice name! so how do you think we know each other",
        "Bold": "Priscilla nice! so you gonna tell me how we met or keep me guessing"
    }
    
    print("\n💡 BETTER ALTERNATIVES:")
    
    for variant, reply in better_replies.items():
        word_count = len(reply.split())
        
        is_valid, score, issues = validator.validate_reply(
            reply,
            their_latest,
            target_min_words=5,
            target_max_words=15,
            variant_type="balanced"
        )
        
        print(f"\n🟢 {variant}:")
        print(f"   Reply: \"{reply}\"")
        print(f"   Word count: {word_count} words ✅")
        print(f"   Score: {score:.1f}/10")
        print(f"   Why it's better:")
        print(f"      ✓ SHORT - {word_count} words (vs 15-20)")
        print(f"      ✓ ACKNOWLEDGES HER - Says her name")
        print(f"      ✓ ONE TOPIC - Focused on moving forward")
        print(f"      ✓ NO RAMBLING - Clean and direct")
        print(f"      ✓ NATURAL - Sounds human, not trying too hard")
    
    print("\n" + "=" * 80)
    print("🎯 ROOT CAUSE ANALYSIS")
    print("=" * 80)
    
    print("\n❓ Why did the system generate bad replies?")
    print("\nPossible causes:")
    print("   1. ❌ Prompts may still be too complex")
    print("   2. ❌ Length enforcement not strict enough")
    print("   3. ❌ Model hallucinating details (Nigeria, party)")
    print("   4. ❌ Not enough emphasis on 'ONE topic only'")
    print("   5. ❌ Validation not rejecting bad replies")
    
    print("\n" + "=" * 80)
    print("💡 RECOMMENDED FIXES")
    print("=" * 80)
    
    print("\n1. STRENGTHEN LENGTH ENFORCEMENT")
    print("   • Add HARD STOP at 15 words")
    print("   • Regenerate if over length")
    print("   • Use stricter temperature (0.6 instead of 0.8)")
    
    print("\n2. SIMPLIFY PROMPTS FURTHER")
    print("   • Remove ALL examples with 'or something'")
    print("   • Add explicit 'NO ASSUMPTIONS' rule")
    print("   • Emphasize 'ONE SENTENCE ONLY'")
    
    print("\n3. ADD HALLUCINATION DETECTION")
    print("   • Flag mentions of places/events not in context")
    print("   • Reject replies with made-up details")
    
    print("\n4. STRICTER VALIDATION")
    print("   • Reject > 12 words for balanced")
    print("   • Reject multiple topics")
    print("   • Reject filler words ('kinda', 'or something')")
    
    print("\n" + "="* 80)
    print("📊 SUMMARY")
    print("=" * 80)
    
    print("\n❌ CURRENT QUALITY: 2/10")
    print("   • All 3 replies are too long")
    print("   • All make weird assumptions")
    print("   • All ramble with multiple topics")
    
    print("\n✅ TARGET QUALITY: 8/10")
    print("   • 5-10 words max")
    print("   • Acknowledge her name")
    print("   • ONE focused question or statement")
    print("   • Zero assumptions")
    
    print("\n🎯 ACTION: Implement stricter validation + simpler prompts")
    
    return generated_replies, better_replies

if __name__ == "__main__":
    try:
        evaluate_priscilla_conversation()
    except Exception as e:
        print(f"\n❌ EVALUATION FAILED: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
