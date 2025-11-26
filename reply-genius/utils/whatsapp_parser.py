"""
WhatsApp Chat Parser
Automatically parses WhatsApp chat exports and separates "You" vs "Them"
"""

import re
from typing import List, Dict, Tuple, Optional
from datetime import datetime
import logging

logger = logging.getLogger(__name__)


class WhatsAppChatParser:
    """
    Parses WhatsApp chat exports and intelligently separates messages.
    
    Supports formats:
    - [22/11/2025, 17:40:06] Alex: Message here
    - [11/22/2025 5:40 PM] John Doe: Message here
    - 22/11/2025, 17:40 - Alex: Message here
    """
    
    def __init__(self):
        # Common WhatsApp export patterns
        self.patterns = [
            # [HH:MM AM/PM, MM/DD/YYYY] NAME: Message (your format!)
            r'\[(\d{1,2}:\d{2}\s*(?:AM|PM)?),\s*(\d{1,2}/\d{1,2}/\d{4})\]\s*([^:]+):\s*(.+)',
            # [DD/MM/YYYY, HH:MM:SS] NAME: Message
            r'\[(\d{1,2}/\d{1,2}/\d{4}),?\s+(\d{1,2}:\d{2}(?::\d{2})?)\]\s*([^:]+):\s*(.+)',
            # [MM/DD/YYYY HH:MM AM/PM] NAME: Message
            r'\[(\d{1,2}/\d{1,2}/\d{4})\s+(\d{1,2}:\d{2}\s*(?:AM|PM)?)\]\s*([^:]+):\s*(.+)',
            # DD/MM/YYYY, HH:MM - NAME: Message
            r'(\d{1,2}/\d{1,2}/\d{4}),?\s+(\d{1,2}:\d{2})\s*-\s*([^:]+):\s*(.+)',
        ]
    
    def is_whatsapp_format(self, text: str) -> bool:
        """Check if text looks like WhatsApp export"""
        for pattern in self.patterns:
            if re.search(pattern, text, re.MULTILINE):
                return True
        return False
    
    def parse_chat(
        self, 
        raw_text: str,
        user_name_hint: Optional[str] = None
    ) -> Dict[str, any]:
        """
        Parse WhatsApp chat and return structured data.
        
        Args:
            raw_text: Raw WhatsApp export text
            user_name_hint: Optional hint for user's name (e.g., "Alex", "Alex")
        
        Returns:
            {
                'is_whatsapp': bool,
                'user_name': str,
                'their_name': str,
                'messages': List[{
                    'timestamp': str,
                    'sender': 'user' or 'them',
                    'sender_name': str,
                    'content': str
                }],
                'formatted_history': str,
                'their_latest_message': str
            }
        """
        
        if not self.is_whatsapp_format(raw_text):
            return {'is_whatsapp': False}
        
        # Extract all messages
        messages = []
        for pattern in self.patterns:
            matches = re.finditer(pattern, raw_text, re.MULTILINE)
            for match in matches:
                date, time, sender, content = match.groups()
                messages.append({
                    'timestamp': f"{date} {time}",
                    'sender_name': sender.strip(),
                    'content': content.strip()
                })
        
        if not messages:
            return {'is_whatsapp': False}
        
        # Identify who is "user" vs "them"
        senders = [msg['sender_name'] for msg in messages]
        sender_counts = {}
        for sender in senders:
            sender_counts[sender] = sender_counts.get(sender, 0) + 1
        
        # Get unique senders
        unique_senders = list(sender_counts.keys())
        
        if len(unique_senders) < 2:
            # Only one person? Can't determine
            return {'is_whatsapp': False}
        
        # 🎯 NEW LOGIC: Phone numbers = THEM, Names = YOU
        def is_phone_number(name: str) -> bool:
            """Check if a name looks like a phone number"""
            # Remove common formatting
            cleaned = name.replace('+', '').replace('-', '').replace(' ', '').replace('(', '').replace(')', '')
            # If mostly digits, it's a phone number
            digit_count = sum(c.isdigit() for c in cleaned)
            return digit_count >= len(cleaned) * 0.7  # 70% digits = phone number
        
        user_name = None
        their_name = None
        
        # Separate phone numbers from names
        phone_numbers = [s for s in unique_senders if is_phone_number(s)]
        names = [s for s in unique_senders if not is_phone_number(s)]
        
        if names and phone_numbers:
            # Perfect scenario: one or more names (YOU) and one or more phone numbers (THEM)
            # If user_name_hint provided, use it
            if user_name_hint and names:
                for name in names:
                    if user_name_hint.lower() in name.lower():
                        user_name = name
                        break
            
            # Otherwise use the name with most messages (likely you)
            if not user_name and names:
                user_name = max(names, key=lambda n: sender_counts.get(n, 0))
            
            # Use phone number with most messages as THEM
            their_name = max(phone_numbers, key=lambda p: sender_counts.get(p, 0))
            
        else:
            # Fallback to old logic if no clear phone/name separation
            if user_name_hint:
                for sender in unique_senders:
                    if user_name_hint.lower() in sender.lower():
                        user_name = sender
                        break
            
            if not user_name:
                user_name = messages[0]['sender_name']
            
            other_senders = {s: sender_counts[s] for s in unique_senders if s != user_name}
            if other_senders:
                their_name = max(other_senders, key=other_senders.get)
        
        # Tag messages
        tagged_messages = []
        for msg in messages:
            tagged_msg = msg.copy()
            if msg['sender_name'] == user_name:
                tagged_msg['sender'] = 'user'
            elif msg['sender_name'] == their_name:
                tagged_msg['sender'] = 'them'
            else:
                # Skip group messages from other people
                continue
            tagged_messages.append(tagged_msg)
        
        # Format conversation history
        formatted_history = ""
        for msg in tagged_messages:
            role = "You" if msg['sender'] == 'user' else "Them"
            formatted_history += f"{role}: {msg['content']}\n"
        
        # Get their latest message
        their_messages = [m for m in tagged_messages if m['sender'] == 'them']
        their_latest = their_messages[-1]['content'] if their_messages else ""
        
        result = {
            'is_whatsapp': True,
            'user_name': user_name,
            'their_name': their_name,
            'messages': tagged_messages,
            'formatted_history': formatted_history.strip(),
            'their_latest_message': their_latest,
            'total_messages': len(tagged_messages),
            'user_message_count': len([m for m in tagged_messages if m['sender'] == 'user']),
            'their_message_count': len([m for m in tagged_messages if m['sender'] == 'them'])
        }
        
        logger.info(f"✅ Parsed WhatsApp chat: {user_name} ↔ {their_name} ({len(tagged_messages)} messages)")
        
        return result


def parse_whatsapp_if_needed(
    conversation_text: str,
    user_name_hint: Optional[str] = None
) -> Tuple[bool, str, str]:
    """
    Helper function to parse WhatsApp chat if detected.
    
    Returns:
        (is_whatsapp, formatted_history, their_latest_message)
    """
    parser = WhatsAppChatParser()
    result = parser.parse_chat(conversation_text, user_name_hint)
    
    if result.get('is_whatsapp'):
        return (
            True,
            result['formatted_history'],
            result['their_latest_message']
        )
    else:
        return (False, conversation_text, "")
