"""
Test Gemini directly without ReplyGenius prompts
to see if context issues are from our prompts or Gemini itself
"""

import os
from dotenv import load_dotenv
from google import genai
from google.genai import types

# Load environment variables
load_dotenv()

# Initialize Gemini
client = genai.Client(api_key=os.getenv('GEMINI_API_KEY'))

print("=" * 80)
print("🧪 TESTING RAW GEMINI (No ReplyGenius Prompts)")
print("=" * 80)

# Test conversation
conversation = """
You: Smiles Thank you
Them: No big deal whats going on
You: Smiles Thank you  
Them: No big deal whats going on
You: Making money
"""

# Simple direct prompt (no ReplyGenius complexity)
simple_prompt = f"""You're helping someone reply to a text message.

Conversation so far:
{conversation}

Their latest message is: "Making money"

Generate a casual, natural reply to "Making money". Keep it short (under 10 words).
Just the reply, nothing else."""

print("\n📝 Prompt:")
print(simple_prompt)
print("\n" + "=" * 80)

# Test 3 times to see consistency
for i in range(3):
    print(f"\n🎯 Generation {i+1}:")
    
    response = client.models.generate_content(
        model='gemini-2.0-flash-exp',
        contents=simple_prompt,
        config=types.GenerateContentConfig(
            temperature=0.7,
            max_output_tokens=50,
        )
    )
    
    reply = response.text.strip()
    print(f"   Reply: \"{reply}\"")
    
    # Check if it's responding to "Making money"
    if any(word in reply.lower() for word in ['money', 'cash', 'paid', 'broke', 'rich', 'hustle', 'grind']):
        print("   ✅ Seems to acknowledge 'making money'")
    else:
        print("   ❌ Doesn't seem related to 'making money'")

print("\n" + "=" * 80)
print("📊 DIAGNOSIS:")
print("If all 3 replies acknowledge 'making money' → Our prompts are the problem")
print("If replies are random/confused → Gemini struggles with context")
print("=" * 80)
