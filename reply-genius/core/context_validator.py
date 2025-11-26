"""
Context Validator - Ensures replies make sense given conversation context
Prevents nonsensical replies that ignore what they just said.
"""

import logging
from typing import List, Tuple

logger = logging.getLogger(__name__)


class ContextValidator:
    """
    Validates that generated replies are contextually appropriate.
    Rejects replies that ignore what the other person said.
    """
    
    def validate_contextual_relevance(
        self, 
        reply: str, 
        their_message: str, 
        conversation_history: str = ""
    ) -> Tuple[bool, List[str]]:
        """
        Check if reply makes sense given their message and history.
        
        Returns:
            (is_valid, list_of_issues)
        """
        issues = []
        their_lower = their_message.lower()
        reply_lower = reply.lower()
        
        # Rule 1: If they apologized, reply should acknowledge it
        if any(word in their_lower for word in ['sorry', 'apologize', 'my bad']):
            if not any(phrase in reply_lower for phrase in [
                'no worries', "it's", "its", 'okay', 'ok', 'fine', 
                'np', 'all good', 'dont worry', "don't worry", 'no problem'
            ]):
                issues.append("They said 'sorry' but reply doesn't acknowledge it")
        
        # Rule 2: If message is incomplete/cut-off, ask for clarification
        if len(their_message.strip()) < 15 and not their_message.strip().endswith(('.', '!', '?')):
            # Looks incomplete
            if '?' not in reply:
                issues.append("Their message seems incomplete but reply doesn't ask for clarification")
        
        # Rule 3: If they asked a direct question, reply should address it
        if '?' in their_message:
            # Extract the question
            question_words = ['what', 'when', 'where', 'why', 'how', 'who', 'are you', 'do you', 'can you']
            has_question = any(word in their_lower for word in question_words)
            
            if has_question:
                # Reply should either answer or ask clarifying question
                if '?' not in reply and len(reply.split()) < 3:
                    issues.append("They asked a question but reply is too short to answer")
        
        # Rule 4: If they said they're busy/can't, don't suggest hanging out
        if any(phrase in their_lower for phrase in ["can't", 'busy', "i'm busy", 'not free', 'unavailable']):
            if any(phrase in reply_lower for phrase in ['want to', 'wanna', 'lets', "let's", 'should we']):
                issues.append("They said they're busy but reply suggests meeting up")
        
        # Rule 5: Don't completely change subject
        # Extract key words from their message
        their_words = set(their_lower.split())
        their_words.discard('the')
        their_words.discard('a')
        their_words.discard('and')
        their_words.discard('or')
        
        reply_words = set(reply_lower.split())
        
        # If no word overlap and not asking clarifying question
        overlap = their_words & reply_words
        if len(overlap) == 0 and '?' not in reply and len(their_message.split()) > 2:
            # Complete subject change might be bad
            if not any(transition in reply_lower for transition in ['anyway', 'btw', 'by the way', 'oh']):
                issues.append("Reply completely changes subject without acknowledging their message")
        
        # Rule 6: Generic greetings when they said something specific
        generic_greetings = ['hey', 'hi', 'hello', 'sup', "what's up", 'whats up', 'how are you', 'hows it going']
        if any(greeting == reply_lower.strip().rstrip('!?.') for greeting in generic_greetings):
            if len(their_message.split()) > 3:  # They said something substantial
                issues.append("Reply is just a greeting when they said something substantial")
        
        is_valid = len(issues) == 0
        
        if not is_valid:
            logger.warning(f"Context validation failed for: '{reply}'")
            for issue in issues:
                logger.warning(f"  - {issue}")
        
        return is_valid, issues
    
    def get_context_aware_suggestion(self, their_message: str) -> str:
        """Provide suggestion for what reply should include"""
        their_lower = their_message.lower()
        suggestions = []
        
        if 'sorry' in their_lower:
            suggestions.append("Acknowledge their apology (e.g., 'no worries', 'it's fine')")
        
        if '?' in their_message:
            suggestions.append("Answer their question or ask for clarification")
        
        if len(their_message.strip()) < 15:
            suggestions.append("Ask what they mean or for more context")
        
        if not suggestions:
            suggestions.append("Acknowledge what they said before changing subject")
        
        return " + ".join(suggestions)


# ==================== TESTING ====================

if __name__ == "__main__":
    print("="*80)
    print("🧪 Testing Context Validator")
    print("="*80)
    
    validator = ContextValidator()
    
    # Test cases
    test_cases = [
        {
            'their_msg': "Sorry\nAbout",
            'good_reply': "no worries! about what?",
            'bad_reply': "hey what are you up to",
        },
        {
            'their_msg': "sorry i can't make it today",
            'good_reply': "no worries! another time?",
            'bad_reply': "want to meet up later?",
        },
        {
            'their_msg': "are you free to talk?",
            'good_reply': "yeah what's up?",
            'bad_reply': "hey!",
        },
    ]
    
    for i, test in enumerate(test_cases, 1):
        print(f"\n{'='*80}")
        print(f"Test {i}: \"{test['their_msg']}\"")
        print(f"{'='*80}")
        
        # Test good reply
        valid, issues = validator.validate_contextual_relevance(
            test['good_reply'],
            test['their_msg']
        )
        print(f"\n✅ Good Reply: \"{test['good_reply']}\"")
        print(f"   Valid: {valid} {'✓' if valid else '✗'}")
        
        # Test bad reply
        valid, issues = validator.validate_contextual_relevance(
            test['bad_reply'],
            test['their_msg']
        )
        print(f"\n❌ Bad Reply: \"{test['bad_reply']}\"")
        print(f"   Valid: {valid} {'✓' if valid else '✗'}")
        if issues:
            print(f"   Issues:")
            for issue in issues:
                print(f"     - {issue}")
    
    print("\n" + "="*80)
    print("✅ Context Validator ready for production!")
    print("="*80)
