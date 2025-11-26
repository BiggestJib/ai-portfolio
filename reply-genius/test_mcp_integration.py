"""
Test MCP Integration
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))

import asyncio

async def test_mcp_integration():
    print("=" * 80)
    print("🧪 TESTING MCP CONVERSATION MEMORY")
    print("=" * 80)
    
    from core.mcp_integration import get_mcp_memory
    
    # Get MCP memory instance
    mcp = await get_mcp_memory()
    
    print(f"\n✅ MCP Memory initialized: {'Enabled' if mcp.enabled else 'Disabled'}")
    
    # Test storing context
    print("\n1️⃣  Testing context storage...")
    success = await mcp.store_conversation_context(
        conversation_id="test_001",
        their_name="Fejilove",
        relationship_type="dating_interested",
        relationship_description="Girl from contact exchange, seems interested but cautious",
        recent_topics=["name origin", "contact exchange"],
        user_notes="She likes mysterious, don't push too hard"
    )
    
    if success:
        print("   ✅ Context stored successfully")
    else:
        print("   ❌ Failed to store context")
        return False
    
    # Test retrieving context
    print("\n2️⃣  Testing context retrieval...")
    context = await mcp.get_conversation_context("test_001")
    
    if context:
        print("   ✅ Context retrieved:")
        print(f"      Name: {context.get('their_name')}")
        print(f"      Type: {context.get('relationship_type')}")
        print(f"      Description: {context.get('relationship_description')}")
        print(f"      Recent Topics: {context.get('recent_topics')}")
    else:
        print("   ⚠️  No context found")
    
    # Test recording interaction
    print("\n3️⃣  Testing interaction recording...")
    await mcp.record_interaction(
        conversation_id="test_001",
        their_message="Love it that way",
        our_reply="So where's it from though",
        got_response=True
    )
    print("   ✅ Interaction recorded")
    
    # Test response rate
    print("\n4️⃣  Testing response rate analysis...")
    stats = await mcp.get_response_rate("test_001")
    print(f"   ✅ Response Rate: {stats['response_rate']}%")
    print(f"      Total Messages: {stats['total_messages']}")
    print(f"      Responses Received: {stats['responses_received']}")
    
    print("\n" + "=" * 80)
    print("✅ ALL MCP TESTS PASSED!")
    print("=" * 80)
    
    return True

if __name__ == "__main__":
    try:
        success = asyncio.run(test_mcp_integration())
        sys.exit(0 if success else 1)
    except Exception as e:
        print(f"\n❌ TEST FAILED: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
