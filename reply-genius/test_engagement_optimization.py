#!/usr/bin/env python3
"""
Test Engagement Optimization
Verify that new messages are more engaging and have higher response probability
"""

import sys
from pathlib import Path

sys.path.append(str(Path(__file__).parent))

from config.relationship_profiles import RelationshipProfiles
from core.conversation_analyzer import ConversationAnalyzer
from core.strategy_engine import StrategyEngine
from core.multi_model_engine import ReplyGenerator
from core.engagement_scorer import EngagementScorer

def test_engagement():
    print("=" * 80)
    print("🎯 ENGAGEMENT OPTIMIZATION TEST")
    print("=" * 80)
    print("\nTesting that new messages are more engaging and likely to get responses\n")
    
    # Test scenario
    their_message = "hey"
    relationship_description = "Friend from gym, both into fitness, talked about trying new protein"
    
    print(f"Their message: \"{their_message}\"")
    print(f"Relationship: {relationship_description}\n")
    
    # Analyze
    analyzer = ConversationAnalyzer()
    analysis = analyzer.analyze_full_conversation(
        their_latest_message=their_message,
        conversation_history="",
        relationship_type='casual_friend',
        user_gender='male',
        their_gender='female',
        relationship_description=relationship_description
    )
    
    # Generate strategies
    strategy_engine = StrategyEngine()
    strategies = strategy_engine.generate_all_variants(analysis)
    
    # Generate replies
    print("⚡ Generating replies with engagement optimization...\n")
    generator = ReplyGenerator()
    result = generator.generate_replies(
        their_message=their_message,
        conversation_history="",
        analysis=analysis,
        strategies=strategies
    )
    
    # Score engagement
    scorer = EngagementScorer()
    
    print("=" * 80)
    print("📊 ENGAGEMENT ANALYSIS")
    print("=" * 80)
    
    for variant in ['safe', 'balanced', 'bold']:
        reply = result['replies'].get(variant)
        if reply:
            score = scorer.score_message(
                reply,
                their_message=their_message,
                relationship_description=relationship_description
            )
            
            print(f"\n{variant.upper()}:")
            print(f"  Reply: \"{reply}\"")
            print(f"  Response Probability: {score.response_probability}%")
            print(f"  Engagement Score: {score.engagement_score:.1f}/10")
            
            if score.hooks:
                print(f"  ✅ Hooks: {', '.join(score.hooks)}")
            
            if score.red_flags:
                print(f"  ⚠️  Red Flags: {', '.join(score.red_flags)}")
            
            # Verdict
            if score.response_probability >= 70:
                print(f"  🚀 EXCELLENT - High chance of response!")
            elif score.response_probability >= 50:
                print(f"  ✅ GOOD - Decent chance of response")
            else:
                print(f"  ❌ POOR - Low chance of response")
    
    print("\n" + "=" * 80)
    print("✅ Engagement test complete!")
    print("=" * 80)

if __name__ == "__main__":
    try:
        test_engagement()
    except Exception as e:
        print(f"\n❌ Test failed: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
