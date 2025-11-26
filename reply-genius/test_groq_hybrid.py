"""
REAL TEST - Hybrid Mode with Groq
"""

import sys
sys.path.append('.')

print("="*80)
print("🧪 TESTING HYBRID MODE WITH REAL GROQ CALL")
print("="*80)

# Test Groq connection
print("\n1️⃣ Testing Groq Connection...")
try:
    from groq import Groq
    from config.settings import get_settings
    
    settings = get_settings()
    if not settings.groq_api_key:
        print("❌ GROQ_API_KEY not found in .env")
        exit(1)
    
    groq_client = Groq(api_key=settings.groq_api_key)
    print(f"✅ Groq client created with key: {settings.groq_api_key[:20]}...")
    
except Exception as e:
    print(f"❌ Groq setup failed: {e}")
    exit(1)

# Test actual enhancement
print("\n2️⃣ Testing Real Enhancement...")
user_draft = "yeah ok"
their_message = "want to grab coffee?"

system_prompt = """You enhance text messages while keeping the user's voice. 
Make it better but don't completely rewrite it."""

user_prompt = f"""Enhance this draft:

THEIR MESSAGE: "{their_message}"
USER'S DRAFT: "{user_draft}"

Make it moderately better while keeping their casual tone.
Return ONLY the enhanced message."""

try:
    print(f"\n📝 Original: '{user_draft}'")
    print(f"💬 Their message: '{their_message}'")
    print("\n🤖 Calling Groq...")
    
    response = groq_client.chat.completions.create(
        model="mixtral-8x7b-32768",
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt}
        ],
        temperature=0.8,
        max_tokens=150
    )
    
    enhanced = response.choices[0].message.content.strip()
    print(f"\n✨ Enhanced: '{enhanced}'")
    
    if enhanced and enhanced != user_draft:
        print("\n✅ SUCCESS - Groq actually enhanced the text!")
    else:
        print("\n⚠️  Groq returned same text or empty")
        
except Exception as e:
    print(f"\n❌ Groq call failed: {e}")
    import traceback
    traceback.print_exc()
    exit(1)

print("\n" + "="*80)
print("✅ GROQ TEST COMPLETE")
print("="*80)
print("\nIf you see enhanced text above, hybrid mode will work!")
