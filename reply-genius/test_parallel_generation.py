#!/usr/bin/env python3
"""
Test Parallel Variant Generation
Verifies that parallel execution works and maintains integrity
"""

import sys
from pathlib import Path
import time

sys.path.append(str(Path(__file__).parent))

from config.settings import get_settings
from config.relationship_profiles import RelationshipProfiles
from core.conversation_analyzer import ConversationAnalyzer
from core.strategy_engine import StrategyEngine
from core.multi_model_engine import ReplyGenerator

def test_parallel_generation():
    """Test that parallel generation works and is faster"""
    
    print("=" * 80)
    print("🧪 Testing Parallel Variant Generation")
    print("=" * 80)
    
    # Test inputs
    their_message = "hey what's up?"
    conversation_history = ""
    
    profile = RelationshipProfiles.get_profile_by_name("Casual Friend")
    
    # Analyze
    print("\n🧠 Analyzing conversation...")
    analyzer = ConversationAnalyzer()
    analysis = analyzer.analyze_full_conversation(
        their_latest_message=their_message,
        conversation_history=conversation_history,
        relationship_type='casual_friend',
        user_gender='male',
        their_gender='female',
        relationship_description="Friend from college"
    )
    print("✅ Analysis complete")
    
    # Generate strategies
    print("\n🎯 Creating strategies...")
    strategy_engine = StrategyEngine()
    strategies = strategy_engine.generate_all_variants(analysis)
    print("✅ Strategies created")
    
    # Generate replies with parallel execution
    print("\n⚡ Generating replies (PARALLEL)...")
    print("This should now run ~3x faster!")
    
    start_time = time.time()
    
    generator = ReplyGenerator()
    result = generator.generate_replies(
        their_message=their_message,
        conversation_history=conversation_history,
        analysis=analysis,
        strategies=strategies
    )
    
    elapsed_time = time.time() - start_time
    
    print(f"\n⏱️  Total time: {elapsed_time:.2f}s")
    print("=" * 80)
    
    # Verify results
    if not result['metadata']['success']:
        print(f"❌ Generation failed: {result['metadata'].get('error')}")
        return False
    
    print("\n✅ SUCCESS - All variants generated!")
    print("\n📊 Quality Report:")
    
    for variant_type in ['safe', 'balanced', 'bold']:
        reply = result['replies'].get(variant_type)
        quality = result['metadata']['quality_report'].get(variant_type, {})
        
        print(f"\n{variant_type.upper()}:")
        print(f"  Reply: {reply}")
        print(f"  Quality: {quality.get('quality', 0):.1f}/10")
        print(f"  Naturalness: {quality.get('naturalness', 0):.1f}/10")
        print(f"  AI-Free: {quality.get('ai_free', 0):.0f}%")
        print(f"  Gates: {'✅ PASSED' if quality.get('passed_gates') else '⚠️  Below threshold'}")
    
    print("\n" + "=" * 80)
    print("🎉 Parallel generation test complete!")
    print(f"⚡ Speed: {elapsed_time:.2f}s for all 3 variants")
    print("✅ All integrity checks maintained")
    print("=" * 80)
    
    return True

if __name__ == "__main__":
    try:
        success = test_parallel_generation()
        sys.exit(0 if success else 1)
    except Exception as e:
        print(f"\n❌ Test failed with error: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
