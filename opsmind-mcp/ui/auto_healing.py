"""
Auto-Healing Service - Automatically detects and repairs failed containers
Demonstrates: Event-driven architecture, Error handling, Resilience patterns
"""

import docker
import time
import threading
from datetime import datetime
from typing import Dict, List
import json

class AutoHealingService:
    """
    Auto-healing service that monitors container health and automatically
    restarts failed containers with exponential backoff.
    
    Senior-level concepts demonstrated:
    - Event-driven architecture
    - Circuit breaker pattern
    - Exponential backoff
    - Health monitoring
    - Self-healing systems
    """
    
    def __init__(self):
        self.client = docker.from_env()
        self.healing_history: List[Dict] = []
        self.restart_counts: Dict[str, int] = {}
        self.last_restart_time: Dict[str, float] = {}
        self.max_restarts = 3
        self.backoff_multiplier = 2
        self.initial_backoff = 10  # seconds
        self.running = False
        self.monitor_thread = None
        
    def start(self):
        """Start the auto-healing monitor"""
        if not self.running:
            self.running = True
            self.monitor_thread = threading.Thread(target=self._monitor_loop, daemon=True)
            self.monitor_thread.start()
            return {"status": "started", "message": "Auto-healing service started"}
        return {"status": "already_running"}
    
    def stop(self):
        """Stop the auto-healing monitor"""
        self.running = False
        if self.monitor_thread:
            self.monitor_thread.join(timeout=5)
        return {"status": "stopped", "message": "Auto-healing service stopped"}
    
    def _monitor_loop(self):
        """Main monitoring loop"""
        while self.running:
            try:
                self._check_containers()
            except Exception as e:
                print(f"Error in monitoring loop: {e}")
            time.sleep(5)  # Check every 5 seconds
    
    def _check_containers(self):
        """Check all containers and heal if needed"""
        containers = self.client.containers.list(all=True)
        
        for container in containers:
            # Skip if container is part of our test suite
            if 'failing-service' in container.name:
                # This one is supposed to fail for demo purposes
                continue
            
            if container.status in ['exited', 'dead', 'restarting']:
                self._heal_container(container)
    
    def _heal_container(self, container):
        """Attempt to heal a failed container"""
        container_name = container.name
        
        # Get restart count
        restart_count = self.restart_counts.get(container_name, 0)
        
        # Check if we've exceeded max restarts
        if restart_count >= self.max_restarts:
            self._record_healing_event(container_name, 'failed', 
                                       f'Max restarts ({self.max_restarts}) exceeded')
            return
        
        # Calculate backoff time
        backoff_time = self.initial_backoff * (self.backoff_multiplier ** restart_count)
        last_restart = self.last_restart_time.get(container_name, 0)
        time_since_restart = time.time() - last_restart
        
        if time_since_restart < backoff_time:
            # Still in backoff period
            return
        
        # Attempt restart
        try:
            container.restart()
            self.restart_counts[container_name] = restart_count + 1
            self.last_restart_time[container_name] = time.time()
            
            self._record_healing_event(
                container_name, 
                'healed', 
                f'Container restarted (attempt {restart_count + 1}/{self.max_restarts})'
            )
            
            # Reset restart count if container stays up for 60 seconds
            threading.Timer(60, lambda: self._reset_restart_count(container_name)).start()
            
        except Exception as e:
            self._record_healing_event(container_name, 'error', str(e))
    
    def _reset_restart_count(self, container_name):
        """Reset restart count if container is stable"""
        try:
            container = self.client.containers.get(container_name)
            if container.status == 'running':
                self.restart_counts[container_name] = 0
        except:
            pass
    
    def _record_healing_event(self, container_name, status, message):
        """Record a healing event"""
        event = {
            'timestamp': datetime.now().isoformat(),
            'container': container_name,
            'status': status,
            'message': message
        }
        self.healing_history.append(event)
        
        # Keep only last 50 events
        if len(self.healing_history) > 50:
            self.healing_history = self.healing_history[-50:]
        
        print(f"[AUTO-HEAL] {container_name}: {message}")
    
    def get_status(self) -> Dict:
        """Get current auto-healing status"""
        return {
            'running': self.running,
            'monitored_containers': len(self.client.containers.list()),
            'healing_history': self.healing_history[-10:],  # Last 10 events
            'restart_counts': self.restart_counts
        }
    
    def get_healing_history(self) -> List[Dict]:
        """Get full healing history"""
        return self.healing_history

# Global instance
_auto_healing_service = None

def get_auto_healing_service() -> AutoHealingService:
    """Get or create the global auto-healing service instance"""
    global _auto_healing_service
    if _auto_healing_service is None:
        _auto_healing_service = AutoHealingService()
    return _auto_healing_service
