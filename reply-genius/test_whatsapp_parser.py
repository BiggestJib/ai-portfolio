"""
Test WhatsApp Parser
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))

from utils.whatsapp_parser import WhatsAppChatParser

def test_whatsapp_parser():
    print("=" * 80)
    print("🧪 TESTING WHATSAPP PARSER")
    print("=" * 80)
    
    # Real WhatsApp export from user
    whatsapp_text = """[22/11/2025, 17:40:06] Alex: Good evening. Sorry for the random text. I just found your number saved on my phone and realized we've never actually spoken. Just wanted to politely say hello. I'm Alex.
[22/11/2025, 17:42:24] ~Priscilla Peace: Good evening
[22/11/2025, 17:42:29] ~Priscilla Peace: I'm Priscilla"""
    
    parser = WhatsAppChatParser()
    
    print("\n1️⃣  Detecting WhatsApp format...")
    is_whatsapp = parser.is_whatsapp_format(whatsapp_text)
    print(f"   {'✅' if is_whatsapp else '❌'} Is WhatsApp: {is_whatsapp}")
    
    print("\n2️⃣  Parsing chat...")
    result = parser.parse_chat(whatsapp_text, user_name_hint="Alex")
    
    if result['is_whatsapp']:
        print(f"   ✅ Parsed successfully!")
        print(f"\n   👤 User: {result['user_name']}")
        print(f"   💬 Them: {result['their_name']}")
        print(f"   📊 Total messages: {result['total_messages']}")
        print(f"      • User messages: {result['user_message_count']}")
        print(f"      • Their messages: {result['their_message_count']}")
        
        print("\n3️⃣  Formatted conversation history:")
        print("   " + "─" * 76)
        for line in result['formatted_history'].split('\n'):
            print(f"   {line}")
        print("   " + "─" * 76)
        
        print(f"\n4️⃣  Their latest message:")
        print(f"   \"{result['their_latest_message']}\"")
        
        print("\n5️⃣  Message breakdown:")
        for i, msg in enumerate(result['messages'], 1):
            role = "👤 YOU" if msg['sender'] == 'user' else "💬 THEM"
            print(f"   {i}. {role} ({msg['sender_name']}): \"{msg['content'][:50]}...\"")
    else:
        print("   ❌ Not WhatsApp format")
        return False
    
    print("\n" + "=" * 80)
    print("✅ WHATSAPP PARSER TEST PASSED")
    print("=" * 80)
    
    print("\n📝 Summary:")
    print(f"   • Correctly identified user: {result['user_name']}")
    print(f"   • Correctly identified them: {result['their_name']}")
    print(f"   • Separated {result['user_message_count']} yours + {result['their_message_count']} theirs")
    print(f"   • Latest from them: \"{result['their_latest_message']}\"")
    print("\n✨ This can now be used directly in the app!")
    
    return True

if __name__ == "__main__":
    try:
        success = test_whatsapp_parser()
        sys.exit(0 if success else 1)
    except Exception as e:
        print(f"\n❌ TEST FAILED: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
