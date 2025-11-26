"""
Quick Test - Verify everything works with Groq
"""

print("="*80)
print("🧪 QUICK GROQ TEST")
print("="*80)

# Check if Groq is configured
import os
from pathlib import Path

# Load .env
env_file = Path(".env")
if env_file.exists():
    with open(env_file) as f:
        content = f.read()
        if "GROQ_API_KEY" in content and "ACTIVE_PROVIDER=groq" in content:
            print("\n✅ .env is configured for Groq!")
        else:
            print("\n❌ .env needs to be updated for Groq")
            print("\nSteps:")
            print("1. Get API key from https://console.groq.com")
            print("2. Update GROQ_API_KEY in .env")
            print("3. Set ACTIVE_PROVIDER=groq")
            exit(1)
else:
    print("\n❌ No .env file found")
    exit(1)

# Try importing the app
try:
    from core.multi_model_engine import ReplyGenerator
    print("✅ Core imports successful")
except Exception as e:
    print(f"❌ Import failed: {e}")
    exit(1)

# Try generating a simple reply
print("\n🚀 Testing reply generation...")
print("Scenario: Them: 'Sorry About'")

try:
    from core.conversation_analyzer import ConversationAnalyzer
    from core.strategy_engine import StrategyEngine
    from config.relationship_profiles import RelationshipProfiles
    
    # Get profile
    profiles = RelationshipProfiles.get_all_profiles()
    profile = list(profiles.values())[0]
    
    # Analyze
    analyzer = ConversationAnalyzer()
    analysis = analyzer.analyze_full_conversation(
        their_latest_message="Sorry\nAbout",
        conversation_history="You: Hi! Are you free to talk ??\nThem: Sorry\nThem: About",
        relationship_type=profile.id,
        user_gender='male',
        their_gender='female'
    )
    
    # Generate strategies
    strategy_engine = StrategyEngine()
    strategies = strategy_engine.generate_all_variants(analysis)
    
    # Generate
    generator = ReplyGenerator()
    result = generator.generate_replies(
        their_message="Sorry\nAbout",
        conversation_history="You: Hi! Are you free to talk ??\nThem: Sorry\nThem: About",
        analysis=analysis,
        strategies=strategies
    )
    
    if result['metadata']['success']:
        print("\n" + "="*80)
        print("✅ SUCCESS! Generated Replies:")
        print("="*80)
        for variant, reply in result['replies'].items():
            print(f"\n{variant.upper()}: \"{reply}\"")
        
        print("\n" + "="*80)
        print("🎉 Everything is working!")
        print("="*80)
    else:
        print(f"\n❌ Generation failed: {result['metadata'].get('error')}")
        print("\nCheck:")
        print("1. Is your Groq API key correct?")
        print("2. Is ACTIVE_PROVIDER=groq?")
        print("3. Do you have internet connection?")
        
except Exception as e:
    print(f"\n❌ Test failed: {e}")
    import traceback
    traceback.print_exc()
    print("\nIf you see 'No API key' error:")
    print("1. Get your key from https://console.groq.com")
    print("2. Replace the key in .env file")
    print("3. Restart this test")
