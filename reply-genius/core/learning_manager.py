"""
Learning System Extension for DatabaseManager

Tracks reply outcomes, conversation patterns, and builds user intelligence over time.
"""

import json
import logging
from typing import Dict, List, Optional
from datetime import datetime, timedelta

logger = logging.getLogger(__name__)


class LearningManager:
    """
    Manages learning system - tracks what works and feeds insights back into generation.
    No extra API calls - uses database to learn patterns.
    """
    
    def __init__(self, db_manager):
        self.db = db_manager
        logger.info("🧠 LearningManager initialized")
    
    def track_reply_outcome(
        self,
        conversation_id: int,
        message_id: int,
        reply_variant: str,
        reply_text: str,
        quality_score: float,
        relationship_profile: str
    ) -> int:
        """
        Track a reply that was sent.
        Later, update with got_response=True when they reply back.
        """
        try:
            with self.db._get_connection() as conn:
                cursor = conn.cursor()
                cursor.execute("""
                    INSERT INTO reply_outcomes 
                    (conversation_id, message_id, reply_variant, reply_text, 
                     reply_quality_score, relationship_profile, got_response)
                    VALUES (?, ?, ?, ?, ?, ?, NULL)
                """, (conversation_id, message_id, reply_variant, reply_text,
                      quality_score, relationship_profile))
                conn.commit()
                return cursor.lastrowid
        except Exception as e:
            logger.error(f"Failed to track reply outcome: {e}")
            return -1
    
    def update_reply_response(
        self,
        outcome_id: int,
        got_response: bool,
        response_time_minutes: Optional[int] = None
    ):
        """
        Update when we know if they responded or not.
        """
        try:
            with self.db._get_connection() as conn:
                cursor = conn.cursor()
                cursor.execute("""
                    UPDATE reply_outcomes
                    SET got_response = ?, response_time_minutes = ?
                    WHERE id = ?
                """, (got_response, response_time_minutes, outcome_id))
                conn.commit()
                
                # Update patterns based on this outcome
                self._update_patterns_from_outcome(outcome_id)
                
        except Exception as e:
            logger.error(f"Failed to update reply response: {e}")
    
    def _update_patterns_from_outcome(self, outcome_id: int):
        """
        Learn from this outcome and update patterns.
        """
        try:
            with self.db._get_connection() as conn:
                cursor = conn.cursor()
                
                # Get outcome details
                cursor.execute("""
                    SELECT relationship_profile, reply_variant, got_response,
                           reply_quality_score
                    FROM reply_outcomes
                    WHERE id = ?
                """, (outcome_id,))
                
                outcome = cursor.fetchone()
                if not outcome:
                    return
                
                profile = outcome[0]
                variant = outcome[1]
                got_response = outcome[2]
                quality = outcome[3]
                
                # Update pattern for this variant success rate
                pattern_type = f"variant_{variant}_success"
                
                # Get current pattern if exists
                cursor.execute("""
                    SELECT success_rate, sample_count
                    FROM conversation_patterns
                    WHERE relationship_profile = ? AND pattern_type = ?
                """, (profile, pattern_type))
                
                existing = cursor.fetchone()
                
                if existing:
                    # Update running average
                    old_rate, old_count = existing[0], existing[1]
                    new_count = old_count + 1
                    new_rate = ((old_rate * old_count) + (1.0 if got_response else 0.0)) / new_count
                    
                    cursor.execute("""
                        UPDATE conversation_patterns
                        SET success_rate = ?, sample_count = ?, last_updated = CURRENT_TIMESTAMP
                        WHERE relationship_profile = ? AND pattern_type = ?
                    """, (new_rate, new_count, profile, pattern_type))
                else:
                    # Create new pattern
                    cursor.execute("""
                        INSERT INTO conversation_patterns
                        (relationship_profile, pattern_type, pattern_description, 
                         success_rate, sample_count)
                        VALUES (?, ?, ?, ?, 1)
                    """, (profile, pattern_type, 
                          f"{variant.title()} variant response rate",
                          1.0 if got_response else 0.0))
                
                conn.commit()
                
        except Exception as e:
            logger.error(f"Failed to update patterns: {e}")
    
    def get_learnings_for_profile(self, relationship_profile: str) -> Dict:
        """
        Get all learnings for this relationship type.
        Returns insights to feed into prompts.
        """
        try:
            with self.db._get_connection() as conn:
                cursor = conn.cursor()
                
                # Get variant performance
                cursor.execute("""
                    SELECT pattern_type, success_rate, sample_count, pattern_description
                    FROM conversation_patterns
                    WHERE relationship_profile = ?
                    AND pattern_type LIKE 'variant_%'
                    ORDER BY success_rate DESC
                """, (relationship_profile,))
                
                variants = cursor.fetchall()
                
                # Get overall stats
                cursor.execute("""
                    SELECT 
                        COUNT(*) as total_replies,
                        SUM(CASE WHEN got_response = 1 THEN 1 ELSE 0 END) as got_responses,
                        AVG(CASE WHEN got_response = 1 THEN response_time_minutes END) as avg_response_time,
                        AVG(reply_quality_score) as avg_quality
                    FROM reply_outcomes
                    WHERE relationship_profile = ?
                    AND got_response IS NOT NULL
                """, (relationship_profile,))
                
                stats = cursor.fetchone()
                
                learnings = {
                    "relationship_profile": relationship_profile,
                    "total_conversations": stats[0] if stats else 0,
                    "response_rate": (stats[1] / stats[0]) if stats and stats[0] > 0 else None,
                    "avg_response_time_minutes": stats[2] if stats else None,
                    "avg_quality": stats[3] if stats else None,
                    "variant_performance": []
                }
                
                for variant in variants:
                    learnings["variant_performance"].append({
                        "type": variant[0].replace("variant_", "").replace("_success", ""),
                        "success_rate": variant[1],
                        "sample_count": variant[2],
                        "description": variant[3]
                    })
                
                return learnings
                
        except Exception as e:
            logger.error(f"Failed to get learnings: {e}")
            return {}
    
    def get_best_performing_variant(self, relationship_profile: str) -> Optional[str]:
        """
        Get the variant that historically performs best for this profile.
        Returns: 'safe', 'balanced', or 'bold'
        """
        learnings = self.get_learnings_for_profile(relationship_profile)
        
        if not learnings.get("variant_performance"):
            return None
        
        # Return variant with highest success rate (minimum 3 samples for confidence)
        best = None
        best_rate = 0
        
        for variant in learnings["variant_performance"]:
            if variant["sample_count"] >= 3 and variant["success_rate"] > best_rate:
                best_rate = variant["success_rate"]
                best = variant["type"]
        
        return best
    
    def format_learnings_for_prompt(self, relationship_profile: str) -> str:
        """
        Format learnings as text to inject into prompts.
        This is how learning improves generation WITHOUT extra API calls.
        """
        learnings = self.get_learnings_for_profile(relationship_profile)
        
        if not learnings.get("total_conversations") or learnings["total_conversations"] < 3:
            return "📊 NEW RELATIONSHIP TYPE: No historical data yet. Use best judgment."
        
        response_rate = learnings.get("response_rate", 0) * 100 if learnings.get("response_rate") else 0
        
        prompt_text = f"""📊 HISTORICAL INTELLIGENCE ({relationship_profile}):
Based on {learnings['total_conversations']} past conversations:
• Overall response rate: {response_rate:.0f}%"""
        
        if learnings.get("variant_performance"):
            prompt_text += "\n• Variant performance:"
            for variant in learnings["variant_performance"]:
                if variant["sample_count"] >= 2:
                    prompt_text += f"\n  - {variant['type'].title()}: {variant['success_rate']*100:.0f}% success ({variant['sample_count']} samples)"
        
        if learnings.get("avg_response_time_minutes"):
            prompt_text += f"\n• Average response time: {learnings['avg_response_time_minutes']:.0f} minutes"
        
        # Add recommendation
        best_variant = self.get_best_performing_variant(relationship_profile)
        if best_variant:
            prompt_text += f"\n\n💡 RECOMMENDATION: {best_variant.title()} variant historically performs best for this profile."
        
        return prompt_text
