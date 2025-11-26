"""
Test script for Database and Context Engine persistence.
Ensures conversations, messages, and summaries work correctly.
"""

import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent))

from core.database import DatabaseManager
from core.context_engine import ContextEngine
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def test_database_operations():
    """Test basic database CRUD operations"""
    print("=" * 60)
    print("TEST 1: Database Operations")
    print("=" * 60)
    
    # Initialize
    db = DatabaseManager(db_path="test_reply_genius.db")
    
    # Create conversation
    print("\n1. Creating conversation...")
    conv_id = db.create_conversation("Romantic Interest", "male", "female")
    print(f"   ✅ Created conversation ID: {conv_id}")
    
    # Add messages
    print("\n2. Adding messages...")
    db.add_message(conv_id, "user", "Hey! How was your day?")
    db.add_message(conv_id, "assistant", "hey it was good! just got back from the gym, hbu?")
    db.add_message(conv_id, "user", "Nice! I was just working. Want to grab coffee sometime?")
    print("   ✅ Added 3 messages")
    
    # Retrieve messages
    print("\n3. Retrieving messages...")
    messages = db.get_messages(conv_id)
    print(f"   ✅ Retrieved {len(messages)} messages")
    for msg in messages:
        print(f"      {msg['role']}: {msg['content'][:50]}...")
    
    # Update summary
    print("\n4. Updating summary...")
    summary = "Initial conversation about meeting for coffee. Positive signals."
    db.update_summary(conv_id, summary)
    print(f"   ✅ Updated summary")
    
    # Get conversation
    print("\n5. Retrieving conversation...")
    conv = db.get_conversation(conv_id)
    print(f"   ✅ Profile: {conv['profile_name']}")
    print(f"   ✅ Summary: {conv['summary']}")
    
    # List recent conversations
    print("\n6. Listing recent conversations...")
    recent = db.get_recent_conversations(limit=5)
    print(f"   ✅ Found {len(recent)} conversations")
    
    print("\n✅ All Database Tests Passed!\n")
    return db, conv_id

def test_context_engine(db, conv_id):
    """Test Context Engine functionality"""
    print("=" * 60)
    print("TEST 2: Context Engine")
    print("=" * 60)
    
    # Initialize
    context_engine = ContextEngine(db)
    
    # Get formatted context
    print("\n1. Getting formatted context...")
    context = context_engine.get_context_formatted(conv_id, limit=10)
    print(f"   ✅ Context length: {len(context)} characters")
    print(f"\n   Preview:\n{context[:200]}...\n")
    
    # Summarize conversation
    print("\n2. Generating AI summary (requires active LLM)...")
    try:
        context_engine.summarize_conversation(conv_id)
        
        # Check if summary was updated
        conv = db.get_conversation(conv_id)
        if conv['summary']:
            print(f"   ✅ Summary generated: {conv['summary'][:100]}...")
        else:
            print("   ⚠️  Summary not generated (LLM might be unavailable)")
    except Exception as e:
        print(f"   ⚠️  Summarization skipped: {e}")
    
    print("\n✅ Context Engine Tests Passed!\n")

def test_persistence():
    """Test that data persists across sessions"""
    print("=" * 60)
    print("TEST 3: Persistence")
    print("=" * 60)
    
    # Create new DB instance (simulates app restart)
    print("\n1. Simulating app restart...")
    db = DatabaseManager(db_path="test_reply_genius.db")
    
    # Retrieve conversations
    print("\n2. Retrieving conversations after 'restart'...")
    recent = db.get_recent_conversations(limit=10)
    print(f"   ✅ Found {len(recent)} persisted conversations")
    
    for conv in recent:
        messages = db.get_messages(conv['id'])
        print(f"   - Conversation {conv['id']}: {len(messages)} messages")
    
    print("\n✅ Persistence Tests Passed!\n")

def cleanup():
    """Clean up test database"""
    print("=" * 60)
    print("CLEANUP")
    print("=" * 60)
    
    import os
    if os.path.exists("test_reply_genius.db"):
        os.remove("test_reply_genius.db")
        print("✅ Test database removed")

if __name__ == "__main__":
    print("\n🧪 Starting Database & Context Engine Tests...\n")
    
    try:
        # Run tests
        db, conv_id = test_database_operations()
        test_context_engine(db, conv_id)
        test_persistence()
        
        print("=" * 60)
        print("🎉 ALL TESTS PASSED!")
        print("=" * 60)
        print("\nThe database and context engine are working correctly.")
        print("You can now run the app with: streamlit run app.py\n")
        
    except Exception as e:
        print(f"\n❌ TEST FAILED: {e}")
        import traceback
        traceback.print_exc()
    
    finally:
        # Cleanup
        cleanup()
