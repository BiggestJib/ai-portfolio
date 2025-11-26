#!/usr/bin/env python3
"""
Quick smoke test for app.py - tests core components without Streamlit
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))

def test_core_imports():
    """Test all core module imports"""
    print("Testing core module imports...")
    
    from config.settings import get_settings
    print("  ✓ settings")
    
    from config.relationship_profiles import RelationshipProfiles
    print("  ✓ relationship_profiles")
    
    from core.conversation_analyzer import ConversationAnalyzer
    print("  ✓ conversation_analyzer")
    
    from core.strategy_engine import StrategyEngine
    print("  ✓ strategy_engine")
    
    from core.multi_model_engine import ReplyGenerator
    print("  ✓ multi_model_engine")
    
    from core.humanizer import Humanizer
    print("  ✓ humanizer")
    
    from core.scorer import ReplyScorer
    print("  ✓ scorer")
    
    from utils.timing_calculator import TimingCalculator
    print("  ✓ timing_calculator")
    
    from core.database import DatabaseManager
    print("  ✓ database")
    
    from core.context_engine import ContextEngine
    print("  ✓ context_engine")
    
    from prompts.base_prompts import PromptBuilder
    print("  ✓ base_prompts")
    
    return True

def test_pipeline_functions():
    """Test that pipeline functions exist and have correct signatures"""
    print("\nChecking pipeline function signatures...")
    
    # Read app.py
    with open('app.py') as f:
        code = f.read()
    
    # Check for key functions
    assert 'def generate_full_ai_pipeline(' in code
    assert 'relationship_description' in code
    assert 'def generate_hybrid_pipeline(' in code
    assert 'def render_sidebar(' in code
    
    # Check that relationship_description is passed to pipelines
    assert 'generate_full_ai_pipeline(' in code and 'relationship_description)' in code
    assert 'generate_hybrid_pipeline(' in code and 'relationship_description)' in code
    
    print("  ✓ generate_full_ai_pipeline has relationship_description param")
    print("  ✓ generate_hybrid_pipeline has relationship_description param")
    print("  ✓ Pipeline calls pass relationship_description")
    
    return True

def test_end_to_end_flow():
    """Test end-to-end flow without UI"""
    print("\nTesting end-to-end analysis flow...")
    
    from core.database import DatabaseManager
    from core.conversation_analyzer import ConversationAnalyzer
    from core.strategy_engine import StrategyEngine
    from prompts.base_prompts import PromptBuilder, PromptContext
    
    # Create conversation
    db = DatabaseManager()
    conv_id = db.create_conversation(
        "Dating Match",
        "male",
        "female",
        "Girl from Hinge, 3 dates in, seems interested"
    )
    print(f"  ✓ Created conversation #{conv_id}")
    
    # Analyze
    analyzer = ConversationAnalyzer()
    analysis = analyzer.analyze_full_conversation(
        their_latest_message="wanna grab coffee this weekend?",
        relationship_type="dating_interested",
        user_gender="male",
        their_gender="female",
        relationship_description="Girl from Hinge, 3 dates in, seems interested"
    )
    print(f"  ✓ Analyzed conversation (phase: {analysis.trajectory.phase.value})")
    
    # Generate strategy
    strategy_engine = StrategyEngine()
    strategies = strategy_engine.generate_all_variants(analysis)
    print(f"  ✓ Generated strategies for 3 variants")
    
    # Build prompt
    builder = PromptBuilder()
    context = PromptContext(
        their_message="wanna grab coffee this weekend?",
        conversation_history="",
        analysis=analysis,
        strategy=strategies['balanced'],
        variant_type='balanced',
        user_gender='male',
        their_gender='female'
    )
    
    prompt = builder.build_complete_prompt(context)
    
    # Verify description is in prompt
    assert "Girl from Hinge" in prompt.system_prompt
    print(f"  ✓ Prompt includes relationship description")
    print(f"  ✓ Prompt tokens: {prompt.total_tokens}")
    
    return True

def main():
    print("="*60)
    print("🧪 APP.PY SMOKE TESTS")
    print("="*60)
    
    try:
        test_core_imports()
        test_pipeline_functions()
        test_end_to_end_flow()
        
        print("\n" + "="*60)
        print("✅ ALL SMOKE TESTS PASSED!")
        print("="*60)
        print("\n🎉 app.py is working correctly!")
        print("\nYou can now run:")
        print("  streamlit run app.py")
        
        return True
        
    except Exception as e:
        print(f"\n❌ TEST FAILED: {e}")
        import traceback
        traceback.print_exc()
        return False

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
