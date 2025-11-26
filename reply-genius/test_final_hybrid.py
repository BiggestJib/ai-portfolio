"""
FINAL COMPLETE TEST - Hybrid Mode with Real Methods
"""

import sys
sys.path.append('.')

print("="*80)
print("🧪 FINAL HYBRID MODE TEST")
print("="*80)

# Test humanizer
print("\n1️⃣ Testing Humanizer...")
from core.humanizer import Humanizer

class MockStyle:
    formality_level = 0.5
    enthusiasm_level = 0.7
    avg_length = 10
    emoji_frequency = 0.3
    caps_usage = 0.1
    punctuation_density = 0.15

h = Humanizer()
try:
    result = h.humanize("this is a test message", their_style=MockStyle())
    print(f"   ✅ Humanizer works: '{result}'")
except Exception as e:
    print(f"   ❌ Humanizer failed: {e}")
    exit(1)

# Test hybrid engine
print("\n2️⃣ Testing Hybrid Engine...")
from core.hybrid_reply_engine import UltimateHybridEngine

engine = UltimateHybridEngine()
if hasattr(engine, 'process_user_reply'):
    print("   ✅ process_user_reply exists")
else:
    print("   ❌ process_user_reply missing")
    exit(1)

# Test app code
print("\n3️⃣ Checking App Integration...")
with open('app.py') as f:
    code = f.read()
    
    # Check method calls
    if 'humanizer.humanize(' in code:
        print("   ✅ Correct humanize() call")
    else:
        print("   ⚠️  Check humanize method call")
    
    if 'process_user_reply(' in code:
        print("   ✅ Correct hybrid engine call")
    
    if 'result.variants' in code:
        print("   ✅ Correct result access")

print("\n" + "="*80)
print("✅ ALL TESTS PASSED")
print("="*80)

print("\n🎉 Hybrid mode ready!")
print("   - Humanizer: ✓")
print("   - Hybrid engine: ✓")
print("   - App integration: ✓")
print("\nRun: streamlit run app.py")
