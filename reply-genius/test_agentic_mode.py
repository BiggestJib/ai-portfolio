"""
Test the agentic 3-step architecture with the "Making money" conversation
"""

import sys
import os
import asyncio
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from dotenv import load_dotenv
load_dotenv()

# Set agentic mode
os.environ['USE_AGENTIC_MODE'] = 'true'

async def test_agentic_making_money():
    print("=" * 80)
    print("🧪 TESTING AGENTIC MODE - 'Making Money' Conversation")
    print("=" * 80)
    
    # Simplified test - just test the agentic engine directly
    from core.agentic_engine import AgenticReplyEngine
    from core.multi_model_engine import ModelClient
    
    # Initialize client
    client = ModelClient('gemini')
    
    # Create agentic engine
    engine = AgenticReplyEngine(client)
    
    # Mock minimal objects
    class MockAnalysis:
        class Context:
            class Profile:
                name = "New Acquaintance"
            relationship_profile = Profile()
            relationship_description = "Casual conversation"
            
        class Trajectory:
            class Phase:
                value = "initial_contact"
            phase = Phase()
            
        class TheirStyle:
            capitalization_rate = 0.3
            punctuation_rate = 0.2
            formality_level = 0.3
            
        context = Context()
        trajectory = Trajectory()
        their_style = TheirStyle()
    
    class MockStrategy:
        word_min = 3
        word_max = 10
        tone = "casual"
    
    their_message = "Making money"
    conversation_history = """You: Smiles Thank you
Them: No big deal whats going on
You: Smiles Thank you
Them: No big deal whats going on"""
    
    print("\n📝 Context:")
    print(f"   Their message: \"{their_message}\"")
    print(f"   History: {len(conversation_history.split())} words")
    
    print("\n🎯 Generating with AGENTIC mode...")
    print("   Step 1: Analyzing context...")
    print("   Step 2: Planning reply...")
    print("   Step 3: Generating reply...")
    print()
    
    reply, metadata = await engine.generate_reply(
        their_message=their_message,
        conversation_history=conversation_history,
        analysis=MockAnalysis(),
        strategy=MockStrategy(),
        variant="balanced"
    )
    
    print("\n" + "=" * 80)
    print("✅ RESULT:")
    print("=" * 80)
    print(f"\n📨 Generated Reply: \"{reply}\"")
    print(f"\n📊 Metadata:")
    print(f"   Step 1 Analysis:")
    if metadata.get('step1_analysis'):
        analysis = metadata['step1_analysis']
        print(f"      Must acknowledge: {analysis.get('must_acknowledge')}")
        print(f"      Key topics: {analysis.get('key_topics')}")
    
    print(f"\n   Step 2 Plan:")
    if metadata.get('step2_plan'):
        plan = metadata['step2_plan']
        print(f"      Acknowledge: {plan.get('acknowledge')}")
        print(f"      Approach: {plan.get('approach')}")
    
    print(f"\n   Step 4 Validation:")
    print(f"      Passed: {'✅' if metadata.get('step4_validated') else '❌'}")
    print(f"      Retries: {metadata.get('retries', 0)}")
    
    # Check if it acknowledges "making money"
    reply_lower = reply.lower()
    money_keywords = ['money', 'cash', 'paid', 'broke', 'rich', 'hustle', 'grind', 'paper']
    acknowledged = any(keyword in reply_lower for keyword in money_keywords)
    
    print(f"\n🔍 Context Check:")
    print(f"   Acknowledges 'making money': {'✅ YES' if acknowledged else '❌ NO'}")
    
    print("\n" + "=" * 80)
    
    if acknowledged and metadata.get('step4_validated'):
        print("🎉 SUCCESS! Agentic mode properly acknowledged context!")
    else:
        print("⚠️  Needs improvement - context not fully acknowledged")
    
    print("=" * 80)

if __name__ == "__main__":
    asyncio.run(test_agentic_making_money())
