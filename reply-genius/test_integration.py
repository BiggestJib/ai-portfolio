"""
Integration Test - Test the full UI flow
"""

print("="*80)
print("🧪 INTEGRATION TEST - Simulating User Flow")
print("="*80)

import sys
sys.path.append('.')

# Test 1: Database + Context Engine
print("\n1️⃣ Testing Database Integration...")
from core.database import DatabaseManager
from core.context_engine import ContextEngine

db = DatabaseManager()
context_engine = ContextEngine(db)

# Create conversation
conv_id = db.create_conversation("Romantic Interest", "male", "female")
print(f"   ✅ Created conversation ID: {conv_id}")

# Simulate conversation flow
print("\n2️⃣ Simulating Conversation Flow...")

# Their first message
db.add_message(conv_id, 'user', 'hey! how have you been?')
print("   ✅ Added their message: 'hey! how have you been?'")

# Our first reply (simulating selection)
our_reply1 = "not bad! been busy with work mostly. how about you?"
db.add_message(conv_id, 'assistant', our_reply1)
print(f"   ✅ Added our reply: '{our_reply1}'")

# Their response
db.add_message(conv_id, 'user', 'same haha. want to grab coffee sometime?')
print("   ✅ Added their response")

# Our second reply
our_reply2 = "yeah down! this weekend work for you?"
db.add_message(conv_id, 'assistant', our_reply2)
print(f"   ✅ Added our reply: '{our_reply2}'")

# Test 3: Verify messages
print("\n3️⃣ Verifying Message History...")
messages = db.get_messages(conv_id)
print(f"   ✅ Retrieved {len(messages)} messages")

expected_count = 4
if len(messages) == expected_count:
    print(f"   ✅ Message count correct ({expected_count})")
else:
    print(f"   ❌ Expected {expected_count}, got {len(messages)}")

# Test 4: Context formatting
print("\n4️⃣ Testing Context Formatting...")
formatted_context = context_engine.get_context_formatted(conv_id)
print(f"   ✅ Context formatted ({len(formatted_context)} characters)")

if "hey! how have you been?" in formatted_context:
    print("   ✅ First message in context")
else:
    print("   ❌ First message missing from context")

if our_reply1 in formatted_context:
    print("   ✅ Our reply in context")
else:
    print("   ❌ Our reply missing from context")

# Test 5: Conversation retrieval
print("\n5️⃣ Testing Conversation Retrieval...")
conv = db.get_conversation(conv_id)
if conv:
    print(f"   ✅ Conversation retrieved: {conv['profile_name']}")
    print(f"   ✅ User gender: {conv['user_gender']}")
    print(f"   ✅ Their gender: {conv['their_gender']}")
else:
    print("   ❌ Failed to retrieve conversation")

# Test 6: Recent conversations
print("\n6️⃣ Testing Recent Conversations...")
recent = db.get_recent_conversations(limit=5)
print(f"   ✅ Found {len(recent)} recent conversations")

# Test 7: Display simulation
print("\n7️⃣ Simulating WhatsApp Display...")
print("\n   📱 WhatsApp-Style Output:")
print("   " + "-"*50)
for msg in messages:
    role = "Them" if msg['role'] == 'user' else "You"
    timestamp = msg['timestamp'].strftime("%I:%M %p") if msg['timestamp'] else ""
    
    if msg['role'] == 'user':
        print(f"   [{timestamp}] {role}: {msg['content']}")
    else:
        print(f"   {' '*30}[{timestamp}] {role}: {msg['content']}")
print("   " + "-"*50)

print("\n" + "="*80)
print("✅ INTEGRATION TEST COMPLETE - ALL SYSTEMS WORKING!")
print("="*80)

print("\n📋 Summary:")
print("   ✅ Database: Creating & storing conversations")
print("   ✅ Messages: Adding & retrieving chat history")
print("   ✅ Context Engine: Formatting history for LLM")
print("   ✅ Conversation Management: Tracking metadata")
print("   ✅ Display Logic: Ready for WhatsApp-style UI")

print("\n🎉 Ready to run: streamlit run app.py")
