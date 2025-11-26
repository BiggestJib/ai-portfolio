"""
Real-World Effectiveness Test
Tests if the system ACTUALLY helps you not get ignored.
"""

import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent))

from core.conversation_analyzer import ConversationAnalyzer
from core.strategy_engine import StrategyEngine
from core.multi_model_engine import ReplyGenerator
from core.humanizer import Humanizer
from config.relationship_profiles import RelationshipProfiles
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def test_real_scenario(scenario_name: str, their_message: str, history: str, profile_name: str):
    """Test a real-world scenario"""
    print("="*80)
    print(f"🧪 Test Scenario: {scenario_name}")
    print("="*80)
    print(f"\n📨 Their Message: \"{their_message}\"")
    print(f"💭 History: {history[:100] if history else 'None'}...")
    print(f"👥 Profile: {profile_name}\n")
    
    # Get profile by ID
    profiles = RelationshipProfiles.get_all_profiles()
    profile = profiles.get(profile_name)  # Use ID directly
    if not profile:
        print(f"❌ Profile '{profile_name}' not found")
        print(f"Available profiles: {list(profiles.keys())}")
        return
    
    # Analyze
    print("🧠 Analyzing...")
    analyzer = ConversationAnalyzer()
    analysis = analyzer.analyze_full_conversation(
        their_latest_message=their_message,
        conversation_history=history,
        relationship_type=profile.id,
        user_gender='male',
        their_gender='female'
    )
    
    # Generate strategies
    print("🎯 Creating strategies...")
    strategy_engine = StrategyEngine()
    strategies = strategy_engine.generate_all_variants(analysis)
    
    # Generate replies
    print("✨ Generating replies...")
    generator = ReplyGenerator()
    result = generator.generate_replies(
        their_message=their_message,
        conversation_history=history,
        analysis=analysis,
        strategies=strategies
    )
    
    if not result['metadata']['success']:
        print(f"❌ Generation failed: {result['metadata'].get('error')}")
        return
    
    # Show results
    print("\n" + "="*80)
    print("📊 GENERATED REPLIES")
    print("="*80)
    
    for variant in ['safe', 'balanced', 'bold']:
        if result['replies'].get(variant):
            print(f"\n🟢 {variant.upper()}:")
            print(f"   \"{result['replies'][variant]}\"")
            
            # Human assessment
            reply = result['replies'][variant]
            
            # Check for AI markers
            ai_markers = ['I understand', 'I appreciate', 'certainly', "I'd be happy", 
                         'thank you for', 'sounds great', 'sounds interesting']
            has_ai = any(marker.lower() in reply.lower() for marker in ai_markers)
            
            # Check style match
            if analysis.their_style.capitalization_rate < 0.3:
                should_lowercase = True
                is_lowercase = reply[0].islower() if reply else False
            else:
                should_lowercase = False
                is_lowercase = True  # Not required
            
            # Assessment
            print(f"\n   Assessment:")
            print(f"   - AI Markers: {'❌ FOUND' if has_ai else '✅ None'}")
            print(f"   - Style Match: {'✅ Good' if is_lowercase or not should_lowercase else '❌ Bad (should be lowercase)'}")
            print(f"   - Length: {len(reply.split())} words")
            
            # Would this get a reply?
            score = 0
            if not has_ai: score += 3
            if is_lowercase or not should_lowercase: score += 2
            if len(reply.split()) >= 5: score += 1
            
            verdict = "🎉 LIKELY TO GET REPLY" if score >= 5 else "⚠️ MIGHT GET IGNORED" if score >= 3 else "❌ WILL LIKELY BE IGNORED"
            print(f"\n   {verdict} (Score: {score}/6)")
    
    print("\n" + "="*80)


# Test scenarios
if __name__ == "__main__":
    print("\n🚀 REAL-WORLD EFFECTIVENESS TEST\n")
    print("Testing if ReplyGenius ACTUALLY helps you not get ignored\n")
    
    # Scenario 1: Early dating - multiple questions
    test_real_scenario(
        "Early Dating - Multiple Questions",
        "hey! how's your week going? what you been up to? any fun plans for the weekend?",
        "",
        "dating_match"  # Using profile ID
    )
    
    # Scenario 2: She's been distant
    test_real_scenario(
        "She's Been Distant",
        "sorry i've been so busy",
        "You: want to grab coffee this weekend?\nThem: maybe, i'll see",
        "romantic_interest"  # Using profile ID
    )
    
    # Scenario 3: Casual friend
    test_real_scenario(
        "Bro Invite",
        "yo you trying to hit the gym later?",
        "",
        "casual_friend"  # Using profile ID
    )
    
    print("\n" + "="*80)
    print("✅ REAL-WORLD TEST COMPLETE")
    print("="*80)
    print("\nIf all scenarios got 'LIKELY TO GET REPLY', the system works.")
    print("If any got 'WILL LIKELY BE IGNORED', we need to fix humanization.\n")
