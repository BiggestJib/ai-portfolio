"""
Usage Tracker - Track Real-World Effectiveness
Records which replies users actually send and if they get responses.
"""

from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Dict, List, Optional
import json
from pathlib import Path
import logging

logger = logging.getLogger(__name__)


@dataclass
class ReplyUsage:
    """Record of a reply being used"""
    conversation_id: int
    timestamp: datetime
    their_message: str
    selected_variant: str  # safe/balanced/bold/custom
    reply_text: str
    
    # Outcome (updated later)
    got_response: bool = False
    response_time_hours: Optional[float] = None
    their_response_text: Optional[str] = None


class UsageTracker:
    """
    Track which replies users actually send and outcomes.
    This proves if the app helps you not get ignored!
    """
    
    def __init__(self, data_file: str = "user_usage_data.json"):
        self.data_file = Path(data_file)
        self.usages: List[ReplyUsage] = []
        self._load()
    
    def _load(self):
        """Load existing usage data"""
        if self.data_file.exists():
            try:
                with open(self.data_file, 'r') as f:
                    data = json.load(f)
                    for item in data:
                        self.usages.append(ReplyUsage(
                            conversation_id=item['conversation_id'],
                            timestamp=datetime.fromisoformat(item['timestamp']),
                            their_message=item['their_message'],
                            selected_variant=item['selected_variant'],
                            reply_text=item['reply_text'],
                            got_response=item.get('got_response', False),
                            response_time_hours=item.get('response_time_hours'),
                            their_response_text=item.get('their_response_text')
                        ))
                logger.info(f"Loaded {len(self.usages)} usage records")
            except Exception as e:
                logger.error(f"Failed to load usage data: {e}")
    
    def _save(self):
        """Save usage data"""
        try:
            data = [
                {
                    'conversation_id': u.conversation_id,
                    'timestamp': u.timestamp.isoformat(),
                    'their_message': u.their_message,
                    'selected_variant': u.selected_variant,
                    'reply_text': u.reply_text,
                    'got_response': u.got_response,
                    'response_time_hours': u.response_time_hours,
                    'their_response_text': u.their_response_text
                }
                for u in self.usages
            ]
            with open(self.data_file, 'w') as f:
                json.dump(data, f, indent=2)
        except Exception as e:
            logger.error(f"Failed to save usage data: {e}")
    
    def record_sent(self, conversation_id: int, their_message: str, 
                   selected_variant: str, reply_text: str):
        """Record that user sent a reply"""
        usage = ReplyUsage(
            conversation_id=conversation_id,
            timestamp=datetime.now(),
            their_message=their_message,
            selected_variant=selected_variant,
            reply_text=reply_text
        )
        self.usages.append(usage)
        self._save()
        logger.info(f"Recorded sent reply ({selected_variant})")
    
    def record_got_response(self, conversation_id: int, their_response: str):
        """Record that they replied back"""
        # Find most recent usage for this conversation
        conv_usages = [u for u in self.usages if u.conversation_id == conversation_id and not u.got_response]
        if conv_usages:
            latest = conv_usages[-1]
            latest.got_response = True
            latest.response_time_hours = (datetime.now() - latest.timestamp).total_seconds() / 3600
            latest.their_response_text = their_response
            self._save()
            logger.info(f"✅ They replied! ({latest.response_time_hours:.1f}h later)")
            return True
        return False
    
    def get_stats(self, days: int = 30) -> Dict:
        """Get effectiveness stats for last N days"""
        cutoff = datetime.now() - timedelta(days=days)
        recent = [u for u in self.usages if u.timestamp >= cutoff]
        
        if not recent:
            return {
                'total_sent': 0,
                'got_response': 0,
                'reply_rate': 0.0,
                'avg_response_time_hours': 0.0,
                'best_variant': 'balanced',
                'variant_performance': {}
            }
        
        got_response = [u for u in recent if u.got_response]
        reply_rate = len(got_response) / len(recent) if recent else 0.0
        
        # Average response time
        response_times = [u.response_time_hours for u in got_response if u.response_time_hours]
        avg_response_time = sum(response_times) / len(response_times) if response_times else 0.0
        
        # Variant performance
        variant_stats = {}
        for variant in ['safe', 'balanced', 'bold', 'custom']:
            variant_usages = [u for u in recent if u.selected_variant == variant]
            if variant_usages:
                variant_got_response = [u for u in variant_usages if u.got_response]
                variant_stats[variant] = {
                    'count': len(variant_usages),
                    'got_response': len(variant_got_response),
                    'reply_rate': len(variant_got_response) / len(variant_usages)
                }
        
        # Best variant
        best_variant = 'balanced'
        if variant_stats:
            best_variant = max(
                variant_stats.keys(),
                key=lambda v: variant_stats[v]['reply_rate'] if variant_stats[v]['count'] >= 3 else 0
            )
        
        return {
            'total_sent': len(recent),
            'got_response': len(got_response),
            'reply_rate': reply_rate,
            'avg_response_time_hours': avg_response_time,
            'best_variant': best_variant,
            'variant_performance': variant_stats,
            'days_since_ignored': self._days_since_last_ignore()
        }
    
    def _days_since_last_ignore(self) -> Optional[int]:
        """Calculate days since last time you got ignored"""
        # Find most recent usage that didn't get a response
        ignored = [u for u in self.usages if not u.got_response and 
                  (datetime.now() - u.timestamp).total_seconds() > 86400]  # > 24 hours
        
        if not ignored:
            return None
        
        latest_ignore = max(ignored, key=lambda u: u.timestamp)
        days = (datetime.now() - latest_ignore.timestamp).days
        return days


# ==================== TESTING ====================

if __name__ == "__main__":
    print("="*80)
    print("🧪 Testing Usage Tracker")
    print("="*80)
    
    tracker = UsageTracker("test_usage.json")
    
    # Simulate usage
    print("\n📝 Recording sent reply...")
    tracker.record_sent(
        conversation_id=1,
        their_message="hey what's up?",
        selected_variant="balanced",
        reply_text="not much just chillin, you?"
    )
    
    # Simulate getting a response
    print("✅ Recording they replied...")
    tracker.record_got_response(
        conversation_id=1,
        their_response="same haha, wanna grab food later?"
    )
    
    # Get stats
    print("\n📊 Stats:")
    stats = tracker.get_stats()
    print(f"  Total sent: {stats['total_sent']}")
    print(f"  Got response: {stats['got_response']}")
    print(f"  Reply rate: {stats['reply_rate']:.0%}")
    print(f"  Avg response time: {stats['avg_response_time_hours']:.1f}h")
    print(f"  Best variant: {stats['best_variant']}")
    
    if stats['days_since_ignored'] is not None:
        print(f"  Days since ignored: {stats['days_since_ignored']} 🎉")
    
    print("\n" + "="*80)
    print("✅ Usage Tracker ready for production!")
    print("="*80)
