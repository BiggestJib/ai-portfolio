#!/usr/bin/env python3
"""
Speed Benchmark Test - Measure actual generation time
Target: Under 1 minute (ideally 10-30 seconds with working models)
"""

import sys
from pathlib import Path
import time
from datetime import datetime

sys.path.append(str(Path(__file__).parent))

from config.settings import get_settings
from config.relationship_profiles import RelationshipProfiles
from core.conversation_analyzer import ConversationAnalyzer
from core.strategy_engine import StrategyEngine
from core.multi_model_engine import ReplyGenerator

def format_time(seconds):
    """Format seconds into readable time"""
    if seconds < 60:
        return f"{seconds:.1f}s"
    else:
        mins = int(seconds / 60)
        secs = seconds % 60
        return f"{mins}m {secs:.1f}s"

def test_generation_speed():
    """Run multiple tests and measure speed"""
    
    print("=" * 80)
    print("⏱️  SPEED BENCHMARK TEST")
    print("=" * 80)
    print(f"Started at: {datetime.now().strftime('%H:%M:%S')}")
    print("\nTarget: Under 1 minute")
    print("Acceptable: Under 5 minutes")
    print("=" * 80)
    
    # Test cases
    test_cases = [
        {
            "name": "Simple greeting",
            "message": "hey what's up?",
            "history": ""
        },
        {
            "name": "Weekend plans",
            "message": "what are you doing this weekend?",
            "history": ""
        }
    ]
    
    profile = RelationshipProfiles.get_profile_by_name("Casual Friend")
    
    times = []
    
    for i, test_case in enumerate(test_cases, 1):
        print(f"\n{'=' * 80}")
        print(f"TEST {i}/{len(test_cases)}: {test_case['name']}")
        print(f"Message: \"{test_case['message']}\"")
        print("=" * 80)
        
        # Analyze
        analyzer = ConversationAnalyzer()
        analysis = analyzer.analyze_full_conversation(
            their_latest_message=test_case['message'],
            conversation_history=test_case['history'],
            relationship_type='casual_friend',
            user_gender='male',
            their_gender='female',
            relationship_description="Friend from college"
        )
        
        # Generate strategies
        strategy_engine = StrategyEngine()
        strategies = strategy_engine.generate_all_variants(analysis)
        
        # Generate replies - TIMED
        print(f"\n⚡ Generating replies (parallel + smart skipping)...")
        start_time = time.time()
        
        generator = ReplyGenerator()
        result = generator.generate_replies(
            their_message=test_case['message'],
            conversation_history=test_case['history'],
            analysis=analysis,
            strategies=strategies
        )
        
        elapsed = time.time() - start_time
        times.append(elapsed)
        
        # Results
        success = result['metadata']['success']
        status = "✅ SUCCESS" if success else "❌ FAILED"
        
        print(f"\n{status}")
        print(f"⏱️  Time: {format_time(elapsed)}")
        
        # Quality check
        if success:
            quality_report = result['metadata'].get('quality_report', {})
            avg_quality = result['metadata'].get('overall_quality', 0)
            print(f"📊 Overall Quality: {avg_quality:.1f}/10")
            
            # Show replies
            print("\n💬 Generated Replies:")
            for variant in ['safe', 'balanced', 'bold']:
                reply = result['replies'].get(variant, 'N/A')
                quality = quality_report.get(variant, {}).get('quality', 0)
                print(f"  {variant.upper():8} ({quality:.1f}/10): {reply}")
        
        # Speed verdict
        print(f"\n⏱️  Speed Verdict: ", end="")
        if elapsed < 60:
            print(f"🚀 EXCELLENT ({format_time(elapsed)})")
        elif elapsed < 300:
            print(f"⚠️  ACCEPTABLE ({format_time(elapsed)})")
        else:
            print(f"❌ TOO SLOW ({format_time(elapsed)})")
    
    # Summary
    print("\n" + "=" * 80)
    print("📊 BENCHMARK SUMMARY")
    print("=" * 80)
    
    avg_time = sum(times) / len(times)
    min_time = min(times)
    max_time = max(times)
    
    print(f"\nTests run: {len(times)}")
    print(f"Average time: {format_time(avg_time)}")
    print(f"Fastest: {format_time(min_time)}")
    print(f"Slowest: {format_time(max_time)}")
    
    print("\n⏱️  Overall Verdict:")
    if avg_time < 60:
        print(f"   🚀 EXCELLENT - Average {format_time(avg_time)} (target met!)")
        verdict = "PASS"
    elif avg_time < 300:
        print(f"   ⚠️  ACCEPTABLE - Average {format_time(avg_time)} (under 5min)")
        verdict = "PASS"
    else:
        print(f"   ❌ TOO SLOW - Average {format_time(avg_time)} (over 5min)")
        verdict = "FAIL"
    
    print("\n" + "=" * 80)
    print(f"Finished at: {datetime.now().strftime('%H:%M:%S')}")
    print("=" * 80)
    
    return verdict == "PASS"

if __name__ == "__main__":
    try:
        success = test_generation_speed()
        sys.exit(0 if success else 1)
    except Exception as e:
        print(f"\n❌ Benchmark failed: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
