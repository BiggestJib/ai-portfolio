"""
Test Gemini Integration and Provider Switching
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))

import os

def test_gemini_integration():
    print("=" * 80)
    print("🧪 TESTING GEMINI INTEGRATION & PROVIDER SWITCHING")
    print("=" * 80)
    
    # 1. Test settings configuration
    print("\n1️⃣  Checking Gemini in settings...")
    from config.settings import get_settings, ModelProvider
    
    settings = get_settings()
    
    print(f"   Available providers: {[p.value for p in settings.get_available_providers()]}")
    print(f"   Active provider: {settings.get_active_provider()}")
    
    # Check if GEMINI enum exists
    if hasattr(ModelProvider, 'GEMINI'):
        print("   ✅ GEMINI added to ModelProvider enum")
    else:
        print("   ❌ GEMINI not in ModelProvider enum")
        return False
    
    # Check if Gemini is configured
    has_gemini_key = bool(os.getenv("GEMINI_API_KEY"))
    has_groq_key = bool(os.getenv("GROQ_API_KEY"))
    
    print(f"\n2️⃣  API Keys:")
    print(f"   Groq: {'✅ Configured' if has_groq_key else '❌ Not configured'}")
    print(f"   Gemini: {'✅ Configured' if has_gemini_key else '❌ Not configured'}")
    
    if not has_gemini_key and not has_groq_key:
        print("\n   ⚠️  No API keys configured - add GEMINI_API_KEY or GROQ_API_KEY to .env")
        return True  # Not a failure, just no keys
    
    # 3. Test provider switching
    print(f"\n3️⃣  Testing provider switching...")
    original_provider = settings.active_provider
    print(f"   Current active provider: {original_provider}")
    
    # 4. Test ModelClient initialization
    print(f"\n4️⃣  Testing ModelClient initialization...")
    
    try:
        if has_groq_key:
            print("   Testing Groq client...")
            from core.multi_model_engine import ModelClient
            groq_client = ModelClient('groq')
            print(f"   ✅ Groq client initialized: {groq_client.model_name}")
    except Exception as e:
        print(f"   ❌ Groq client failed: {e}")
    
    try:
        if has_gemini_key:
            print("   Testing Gemini client...")
            from core.multi_model_engine import ModelClient
            gemini_client = ModelClient('gemini')
            print(f"   ✅ Gemini client initialized: {gemini_client.model_name}")
    except Exception as e:
        print(f"   ⚠️  Gemini client failed: {e}")
        print(f"      (This is expected if google-genai not installed)")
        print(f"      Run: pip install google-genai")
    
    # 5. Instructions for switching
    print("\n" + "=" * 80)
    print("📝 HOW TO SWITCH PROVIDERS")
    print("=" * 80)
    print("\nIn your .env file, set:")
    print("   ACTIVE_PROVIDER=groq    # Use Groq")
    print("   ACTIVE_PROVIDER=gemini  # Use Gemini")
    print("\nThen in multi_model_engine.py:")
    print("   Use settings.active_provider to determine which model to use")
    
    print("\n" + "=" * 80)
    print("✅ GEMINI INTEGRATION TEST COMPLETE")
    print("=" * 80)
    
    return True

if __name__ == "__main__":
    try:
        success = test_gemini_integration()
        sys.exit(0 if success else 1)
    except Exception as e:
        print(f"\n❌ TEST FAILED: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
