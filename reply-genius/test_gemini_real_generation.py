"""
Real Generation Test with Gemini
Tests actual reply generation using Gemini and compares with Groq
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))

import os
import asyncio

async def test_gemini_generation():
    print("=" * 80)
    print("🧪 REAL GENERATION TEST - GEMINI vs GROQ")
    print("=" * 80)
    
    # Test conversation
    their_message = "I'm Priscilla"
    conversation_history = """You: Good evening. Sorry for the random text. I just found your number saved on my phone and realized we've never actually spoken. Just wanted to politely say hello. I'm Alex.
Them: Good evening
Them: I'm Priscilla"""
    
    print(f"\n📝 Test Scenario:")
    print(f"   Their message: \"{their_message}\"")
    print(f"   History: {len(conversation_history)} chars")
    
    # Check which providers are available
    from config.settings import get_settings
    settings = get_settings()
    
    has_groq = bool(os.getenv("GROQ_API_KEY"))
    has_gemini = bool(os.getenv("GEMINI_API_KEY"))
    
    print(f"\n🔑 Available Providers:")
    print(f"   Groq: {'✅' if has_groq else '❌'}")
    print(f"   Gemini: {'✅' if has_gemini else '❌'}")
    
    if not has_groq and not has_gemini:
        print("\n⚠️  No API keys configured. Add to .env:")
        print("   GROQ_API_KEY=your-key")
        print("   GEMINI_API_KEY=your-key")
        return False
    
    results = {}
    
    # Test with each available provider
    from core.multi_model_engine import ModelClient
    from prompts.simplified_prompts import SimplifiedPromptBuilder, PromptContext
    from core.conversation_analyzer import ConversationAnalyzer
    from config.relationship_profiles import DEFAULT_PROFILES
    
    # Analyze conversation
    print("\n1️⃣  Analyzing conversation...")
    analyzer = ConversationAnalyzer()
    analysis = await analyzer.analyze_full_conversation(
        their_latest_message=their_message,
        conversation_history=conversation_history,
        relationship_description="Girl I met, saved her number",
        relationship_profile=DEFAULT_PROFILES[0],  # dating_interested
        user_gender="male",
        their_gender="female"
    )
    print(f"   ✅ Analysis complete: Phase={analysis.trajectory.phase.value}")
    
    # Test Groq
    if has_groq:
        print("\n2️⃣  Testing GROQ generation...")
        try:
            client = ModelClient('groq')
            
            # Build prompt
            prompt_builder = SimplifiedPromptBuilder()
            context = PromptContext(
                their_message=their_message,
                conversation_history=conversation_history,
                analysis=analysis,
                strategy=None,
                variant_type="balanced",
                user_gender="male",
                their_gender="female"
            )
            
            system_prompt = prompt_builder.build_system_prompt(context)
            user_prompt = prompt_builder.build_user_prompt(context)
            
            # Generate
            import time
            start = time.time()
            reply, metadata = client.generate(system_prompt, user_prompt, max_retries=2)
            elapsed = (time.time() - start) * 1000
            
            if reply:
                word_count = len(reply.split())
                print(f"   ✅ Groq Success!")
                print(f"      Reply: \"{reply}\"")
                print(f"      Length: {word_count} words")
                print(f"      Time: {elapsed:.0f}ms")
                print(f"      Attempts: {metadata.get('attempts', 0)}")
                results['groq'] = {
                    'reply': reply,
                    'word_count': word_count,
                    'time_ms': elapsed,
                    'success': True
                }
            else:
                print(f"   ❌ Groq failed: {metadata.get('errors', [])}")
                results['groq'] = {'success': False}
                
        except Exception as e:
            print(f"   ❌ Groq error: {e}")
            results['groq'] = {'success': False, 'error': str(e)}
    
    # Test Gemini
    if has_gemini:
        print("\n3️⃣  Testing GEMINI generation...")
        try:
            # Check if google-genai is installed
            try:
                import google.genai
                print("   ✅ google-genai installed")
            except ImportError:
                print("   ⚠️  google-genai not installed")
                print("      Run: pip install google-genai")
                results['gemini'] = {'success': False, 'error': 'SDK not installed'}
                return False
            
            client = ModelClient('gemini')
            
            # Build prompt (same as Groq)
            prompt_builder = SimplifiedPromptBuilder()
            context = PromptContext(
                their_message=their_message,
                conversation_history=conversation_history,
                analysis=analysis,
                strategy=None,
                variant_type="balanced",
                user_gender="male",
                their_gender="female"
            )
            
            system_prompt = prompt_builder.build_system_prompt(context)
            user_prompt = prompt_builder.build_user_prompt(context)
            
            # Generate
            import time
            start = time.time()
            reply, metadata = client.generate(system_prompt, user_prompt, max_retries=2)
            elapsed = (time.time() - start) * 1000
            
            if reply:
                word_count = len(reply.split())
                print(f"   ✅ Gemini Success!")
                print(f"      Reply: \"{reply}\"")
                print(f"      Length: {word_count} words")
                print(f"      Time: {elapsed:.0f}ms")
                print(f"      Attempts: {metadata.get('attempts', 0)}")
                results['gemini'] = {
                    'reply': reply,
                    'word_count': word_count,
                    'time_ms': elapsed,
                    'success': True
                }
            else:
                print(f"   ❌ Gemini failed: {metadata.get('errors', [])}")
                results['gemini'] = {'success': False}
                
        except Exception as e:
            print(f"   ❌ Gemini error: {e}")
            import traceback
            traceback.print_exc()
            results['gemini'] = {'success': False, 'error': str(e)}
    
    # Comparison
    print("\n" + "=" * 80)
    print("📊 COMPARISON")
    print("=" * 80)
    
    if results.get('groq', {}).get('success') and results.get('gemini', {}).get('success'):
        groq = results['groq']
        gemini = results['gemini']
        
        print(f"\n{'Metric':<20} {'Groq':<30} {'Gemini':<30}")
        print("-" * 80)
        print(f"{'Reply':<20} {groq['reply'][:28]:<30} {gemini['reply'][:28]:<30}")
        print(f"{'Word Count':<20} {groq['word_count']:<30} {gemini['word_count']:<30}")
        print(f"{'Speed (ms)':<20} {groq['time_ms']:<30.0f} {gemini['time_ms']:<30.0f}")
        
        faster = "Groq" if groq['time_ms'] < gemini['time_ms'] else "Gemini"
        print(f"\n⚡ Faster: {faster}")
        
        # Quality check
        from core.response_validator import ResponseValidator
        validator = ResponseValidator()
        
        groq_valid, groq_score, groq_issues = validator.validate_reply(
            groq['reply'], their_message, target_max_words=15
        )
        gemini_valid, gemini_score, gemini_issues = validator.validate_reply(
            gemini['reply'], their_message, target_max_words=15
        )
        
        print(f"\n📊 Quality Scores:")
        print(f"   Groq: {groq_score:.1f}/10 {'✅' if groq_valid else '❌'}")
        if groq_issues:
            for issue in groq_issues:
                print(f"      • {issue}")
        
        print(f"   Gemini: {gemini_score:.1f}/10 {'✅' if gemini_valid else '❌'}")
        if gemini_issues:
            for issue in gemini_issues:
                print(f"      • {issue}")
        
        better = "Groq" if groq_score > gemini_score else "Gemini" if gemini_score > groq_score else "Tie"
        print(f"\n🏆 Better Quality: {better}")
    
    print("\n" + "=" * 80)
    print("✅ GENERATION TEST COMPLETE")
    print("=" * 80)
    
    # Summary
    success_count = sum(1 for r in results.values() if r.get('success'))
    print(f"\n✅ {success_count}/{len(results)} providers working")
    
    if success_count > 0:
        print("\n🎉 Gemini integration is working!")
        return True
    else:
        print("\n⚠️  No providers generated successfully")
        return False

if __name__ == "__main__":
    try:
        success = asyncio.run(test_gemini_generation())
        sys.exit(0 if success else 1)
    except Exception as e:
        print(f"\n❌ TEST FAILED: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
