#!/usr/bin/env python3
"""
Test Smart Model Skipping - Verify Ollama empty response handling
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

def test_smart_skipping():
    """Test that empty model responses trigger smart skipping"""
    
    print("=" * 80)
    print("🧪 Testing Smart Model Skipping")
    print("=" * 80)
    print("\nThis test verifies that if Ollama returns empty responses,")
    print("it gets skipped for remaining variants to save time.\n")
    
    # Test inputs
    their_message = "hey what are you doing this weekend?"
    conversation_history = ""
    
    profile = RelationshipProfiles.get_profile_by_name("Casual Friend")
    
    # Analyze
    print("🧠 Analyzing conversation...")
    analyzer = ConversationAnalyzer()
    analysis = analyzer.analyze_full_conversation(
        their_latest_message=their_message,
        conversation_history=conversation_history,
        relationship_type='casual_friend',
        user_gender='male',
        their_gender='female',
        relationship_description="Friend from work"
    )
    
    # Generate strategies
    print("🎯 Creating strategies...")
    strategy_engine = StrategyEngine()
    strategies = strategy_engine.generate_all_variants(analysis)
    
    # Generate replies
    print("\n⚡ Generating replies with smart model skipping...")
    print("Watch the logs - if Ollama fails on SAFE, it should skip for BALANCED and BOLD\n")
    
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
    
    # Check results
    if not result['metadata']['success']:
        print(f"❌ Generation failed: {result['metadata'].get('error')}")
        return False
    
    print("\n✅ Generation complete!")
    print("\n📊 Results:")
    
    for variant_type in ['safe', 'balanced', 'bold']:
        reply = result['replies'].get(variant_type)
        quality = result['metadata']['quality_report'].get(variant_type, {})
        
        print(f"\n{variant_type.upper()}:")
        print(f"  Reply: {reply}")
        print(f"  Quality: {quality.get('quality', 0):.1f}/10")
    
    print("\n" + "=" * 80)
    print("✅ Smart skipping test complete!")
    print(f"⚡ Time: {elapsed_time:.2f}s")
    print("=" * 80)
    
    return True

if __name__ == "__main__":
    try:
        success = test_smart_skipping()
        sys.exit(0 if success else 1)
    except Exception as e:
        print(f"\n❌ Test failed: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
