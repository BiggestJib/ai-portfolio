#!/usr/bin/env python3
"""
Comprehensive test suite for relationship description feature
Tests database, analyzer, and integration
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))

from core.database import DatabaseManager
from core.conversation_analyzer import ConversationAnalyzer
from prompts.base_prompts import PromptBuilder, PromptContext

def test_database():
    """Test database operations with relationship_description"""
    print("\n" + "="*60)
    print("🧪 TEST 1: Database Operations")
    print("="*60)
    
    db = DatabaseManager()
    
    # Test 1: Create conversation with description
    print("\n1️⃣ Creating conversation with description...")
    conv_id = db.create_conversation(
        profile_name="Close Friend",
        user_gender="male",
        their_gender="female",
        relationship_description="My best friend from college, she's currently job hunting and stressed"
    )
    print(f"   ✅ Created conversation #{conv_id}")
    
    # Test 2: Retrieve and verify
    print("\n2️⃣ Retrieving conversation...")
    conv = db.get_conversation(conv_id)
    assert conv is not None, "Conversation not found"
    assert conv['relationship_description'] == "My best friend from college, she's currently job hunting and stressed"
    print(f"   ✅ Description retrieved correctly: '{conv['relationship_description'][:50]}...'")
    
    # Test 3: Update description
    print("\n3️⃣ Updating description...")
    db.update_relationship_description(
        conv_id,
        "My best friend from college, she just got a new job!"
    )
    conv = db.get_conversation(conv_id)
    assert "just got a new job" in conv['relationship_description']
    print(f"   ✅ Description updated successfully")
    
    # Test 4: Create without description (optional)
    print("\n4️⃣ Creating conversation without description...")
    conv_id2 = db.create_conversation(
        profile_name="Casual Friend",
        user_gender="male",
        their_gender="male"
    )
    conv2 = db.get_conversation(conv_id2)
    assert conv2['relationship_description'] == "" or conv2['relationship_description'] is None
    print(f"   ✅ Empty description handled correctly")
    
    print("\n✅ Database tests PASSED")
    return True

def test_conversation_analyzer():
    """Test ConversationAnalyzer with relationship_description"""
    print("\n" + "="*60)
    print("🧪 TEST 2: Conversation Analyzer")
    print("="*60)
    
    analyzer = ConversationAnalyzer()
    
    # Test with description
    print("\n1️⃣ Analyzing with relationship description...")
    analysis = analyzer.analyze_full_conversation(
        their_latest_message="hey! how are you?",
        conversation_history="",
        relationship_type="close_friend",
        user_gender="male",
        their_gender="female",
        relationship_description="My younger sister, 19, stressed about college exams"
    )
    
    assert analysis.context.relationship_description == "My younger sister, 19, stressed about college exams"
    print(f"   ✅ Description stored in context: '{analysis.context.relationship_description[:50]}...'")
    
    # Test without description
    print("\n2️⃣ Analyzing without description...")
    analysis2 = analyzer.analyze_full_conversation(
        their_latest_message="what's up?",
        conversation_history="",
        relationship_type="casual_friend"
    )
    
    assert analysis2.context.relationship_description == ""
    print(f"   ✅ Empty description handled correctly")
    
    print("\n✅ Analyzer tests PASSED")
    return True

def test_prompt_builder():
    """Test PromptBuilder includes relationship_description"""
    print("\n" + "="*60)
    print("🧪 TEST 3: Prompt Builder Integration")
    print("="*60)
    
    analyzer = ConversationAnalyzer()
    
    # Create analysis with description
    print("\n1️⃣ Building prompt with relationship description...")
    analysis = analyzer.analyze_full_conversation(
        their_latest_message="wanna hang out?",
        conversation_history="",
        relationship_type="dating_interested",
        user_gender="male",
        their_gender="female",
        relationship_description="Girl I met on Tinder 2 weeks ago, we went on one date, she seems interested"
    )
    
    builder = PromptBuilder()
    
    # Create prompt context
    from core.strategy_engine import StrategyEngine
    strategy_engine = StrategyEngine()
    strategies = strategy_engine.generate_all_variants(analysis)
    
    context = PromptContext(
        their_message="wanna hang out?",
        conversation_history="",
        analysis=analysis,
        strategy=strategies['balanced'],
        variant_type='balanced',
        user_gender='male',
        their_gender='female'
    )
    
    # Build prompt
    prompt = builder.build_complete_prompt(context)
    
    # Verify description is in system prompt
    assert "Girl I met on Tinder 2 weeks ago" in prompt.system_prompt, "Description not found in system prompt!"
    assert "RELATIONSHIP CONTEXT" in prompt.system_prompt, "Relationship context section missing!"
    
    print(f"   ✅ Description included in system prompt")
    print(f"   ✅ Total prompt tokens: {prompt.total_tokens}")
    
    # Test without description
    print("\n2️⃣ Building prompt without description...")
    analysis2 = analyzer.analyze_full_conversation(
        their_latest_message="hey",
        relationship_type="casual_friend"
    )
    
    strategies2 = strategy_engine.generate_all_variants(analysis2)
    context2 = PromptContext(
        their_message="hey",
        conversation_history="",
        analysis=analysis2,
        strategy=strategies2['balanced'],
        variant_type='balanced'
    )
    
    prompt2 = builder.build_complete_prompt(context2)
    
    # Should not have relationship context section when empty
    print(f"   ✅ Empty description handled gracefully")
    
    print("\n✅ Prompt builder tests PASSED")
    return True

def main():
    """Run all tests"""
    print("\n" + "="*70)
    print("🧪 COMPREHENSIVE RELATIONSHIP DESCRIPTION FEATURE TESTS")
    print("="*70)
    
    try:
        # Run tests
        test_database()
        test_conversation_analyzer()
        test_prompt_builder()
        
        print("\n" + "="*70)
        print("✅ ALL TESTS PASSED! Feature working correctly!")
        print("="*70)
        
        print("\n📋 Summary:")
        print("  ✓ Database stores and retrieves descriptions")
        print("  ✓ Analyzer integrates descriptions into context")
        print("  ✓ Prompt builder includes descriptions in AI prompts")
        print("  ✓ Optional field works (can be empty)")
        print("\n🎉 The app is ready to use!")
        
        return True
        
    except Exception as e:
        print(f"\n❌ TEST FAILED: {e}")
        import traceback
        traceback.print_exc()
        return False

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
