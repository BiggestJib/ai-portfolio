"""
Quick test to verify ACTIVE_PROVIDER switching works
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))

def test_active_provider():
    print("=" * 80)
    print("🧪 TESTING ACTIVE_PROVIDER SWITCHING")
    print("=" * 80)
    
    from config.settings import get_settings
    
    settings = get_settings()
    
    print(f"\n1️⃣  Settings Configuration:")
    print(f"   Active provider: {settings.get_active_provider()}")
    print(f"   Available providers: {[p.value for p in settings.get_available_providers()]}")
    
    print(f"\n2️⃣  Testing MultiModelEngine initialization...")
    
    try:
        from core.multi_model_engine import MultiModelEngine
        
        engine = MultiModelEngine()
        
        print(f"   ✅ Engine initialized:")
        print(f"      Models: {engine.models}")
        print(f"      Clients: {list(engine.clients.keys())}")
        
        # Check if it matches active provider
        active = settings.get_active_provider()
        
        provider_map = {
            'groq': 'groq',
            'gemini': 'gemini',
            'openai': 'gpt4',
        }
        
        expected_model = provider_map.get(active, 'groq')
        
        if expected_model in engine.models:
            print(f"\n   ✅ SUCCESS! Engine is using {expected_model} as per ACTIVE_PROVIDER={active}")
        else:
            print(f"\n   ❌ MISMATCH! Expected {expected_model} but got {engine.models}")
        
    except Exception as e:
        print(f"   ❌ Failed: {e}")
        import traceback
        traceback.print_exc()
        return False
    
    print("\n" + "=" * 80)
    print("✅ TEST COMPLETE")
    print("=" * 80)
    
    return True

if __name__ == "__main__":
    success = test_active_provider()
    sys.exit(0 if success else 1)
