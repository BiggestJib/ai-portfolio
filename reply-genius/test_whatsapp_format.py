"""
Quick test of WhatsApp parser with user's format
"""

from utils.whatsapp_parser import WhatsAppChatParser

chat_text = """[6:22 PM, 11/23/2025] +234 813 323 5766: Hi
[7:44 PM, 11/23/2025] Alex: Good evening dear. Sorry for the random text. I just found your number saved on my phone and realized we've never actually spoken. Just wanted to politely say hello. I'm Alex.
[7:45 PM, 11/23/2025] +234 813 323 5766: No prob
[7:45 PM, 11/23/2025] +234 813 323 5766: I'm oyinx"""

parser = WhatsAppChatParser()
result = parser.parse_chat(chat_text, user_name_hint="Alex")

print("=" * 80)
print("PARSER TEST RESULT")
print("=" * 80)

if result.get('is_whatsapp'):
    print(f"\n✅ WhatsApp format detected!")
    print(f"\nUser: {result['user_name']}")
    print(f"Them: {result['their_name']}")
    print(f"\nTotal messages: {result['total_messages']}")
    print(f"  - Your messages: {result['user_message_count']}")
    print(f"  - Their messages: {result['their_message_count']}")
    
    print(f"\n📝 Formatted History:")
    print(result['formatted_history'])
    
    print(f"\n💬 Their Latest Message:")
    print(f'"{result["their_latest_message"]}"')
else:
    print("❌ Failed to parse WhatsApp format")

print("\n" + "=" * 80)
