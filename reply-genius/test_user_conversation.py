"""
Test real conversation context understanding
Tests with user's ACTUAL conversation to verify context is used properly.
"""

import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent))

from core.conversation_analyzer import ConversationAnalyzer
from core.strategy_engine import StrategyEngine
from core.multi_model_engine import ReplyGenerator
from config.relationship_profiles import RelationshipProfiles
import logging

logging.basicConfig(level=logging.INFO, format='%(message)s')
logger = logging.getLogger(__name__)


def test_user_scenario():
    """Test with user's exact conversation"""
    print("="*80)
    print("🧪 TESTING USER'S REAL CONVERSATION")
    print("="*80)
    
    # User's actual conversation
    their_message = "Sorry\nAbout"
    conversation_history = """You: Hi! Are you free to talk ??
Them: Sorry
Them: About"""
    
    print(f"\n📜 Conversation History:")
    print(conversation_history)
    print(f"\n📨 Their Latest Message:")
    print(f'"{their_message}"')
    print("\n" + "-"*80)
    
    # Get romantic profile - try multiple options
    profiles = RelationshipProfiles.get_all_profiles()
    
    # Try different profile IDs
    profile = (profiles.get('romantic_interest') or 
              profiles.get('dating_match') or 
              list(profiles.values())[0])  # Fallback to first profile
    
    print(f"👥 Profile: {profile.name}")
    print("\n" + "="*80)
    print("🧠 ANALYZING...")
    print("="*80)
    
    # Analyze
    analyzer = ConversationAnalyzer()
    analysis = analyzer.analyze_full_conversation(
        their_latest_message=their_message,
        conversation_history=conversation_history,
        relationship_type=profile.id,
        user_gender='male',
        their_gender='female'
    )
    
    # Show analysis
    print(f"\n📊 Analysis Results:")
    print(f"  Sentiment: {analysis.latest_message_analysis.sentiment.value}")
    print(f"  Engagement: {analysis.latest_message_analysis.engagement_level.value}")
    print(f"  Phase: {analysis.trajectory.phase.value}")
    
    if analysis.key_insights:
        print(f"\n💡 Key Insights:")
        for insight in analysis.key_insights[:3]:
            print(f"  • {insight}")
    
    # Generate strategies
    print("\n" + "="*80)
    print("🎯 GENERATING STRATEGIES...")
    print("="*80)
    
    strategy_engine = StrategyEngine()
    strategies = strategy_engine.generate_all_variants(analysis)
    
    # Generate replies
    print("\n" + "="*80)
    print("✨ GENERATING REPLIES...")
    print("="*80)
    
    generator = ReplyGenerator()
    result = generator.generate_replies(
        their_message=their_message,
        conversation_history=conversation_history,
        analysis=analysis,
        strategies=strategies
    )
    
    if not result['metadata']['success']:
        print(f"\n❌ Generation failed: {result['metadata'].get('error')}")
        return
    
    # Show results
    print("\n" + "="*80)
    print("📝 GENERATED REPLIES")
    print("="*80)
    
    for variant in ['safe', 'balanced', 'bold']:
        if result['replies'].get(variant):
            reply = result['replies'][variant]
            print(f"\n🟢 {variant.upper()}:")
            print(f'   "{reply}"')
            
            # Contextual assessment
            print(f"\n   📋 Context Check:")
            
            # Does it acknowledge "Sorry About"?
            acknowledges_sorry = any(word in reply.lower() for word in ['no worries', "it's", "all good", 'okay', 'ok', 'np', 'fine'])
            print(f"   - Acknowledges 'Sorry': {'✅' if acknowledges_sorry else '❌ Missing'}")
            
            # Does it ask what they're sorry about?
            asks_about = 'about' in reply.lower() or '?' in reply
            print(f"   - Asks what it's about: {'✅' if asks_about else '❌ Missing'}")
            
            # Is it contextually appropriate?
            context_score = 0
            if acknowledges_sorry: context_score += 2
            if asks_about: context_score += 2
            if len(reply.split()) >= 5: context_score += 1
            
            if context_score >= 4:
                verdict = "✅ MAKES SENSE"
                color = "green"
            elif context_score >= 2:
                verdict = "⚠️ PARTIALLY MAKES SENSE"
                color = "yellow"
            else:
                verdict = "❌ DOESN'T MAKE SENSE"
                color = "red"
            
            print(f"\n   {verdict} (Score: {context_score}/5)")
    
    print("\n" + "="*80)
    print("💭 EXPECTED GOOD REPLIES:")
    print("="*80)
    print('  "no worries! about what?"')
    print('  "it\'s all good, what happened?"')
    print('  "you\'re fine! sorry about what?"')
    print('  "np, what\'s going on?"')
    
    print("\n" + "="*80)


if __name__ == "__main__":
    test_user_scenario()
