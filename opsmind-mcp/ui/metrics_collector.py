"""
Real-Time Metrics Collector - Collects and stores container performance metrics
Demonstrates: API Integration, Time-series data, Performance monitoring
"""

import docker
import psutil
import threading
import time
from datetime import datetime, timedelta
from collections import deque
from typing import Dict, List
import json

class MetricsCollector:
    """
    Collects real-time performance metrics from Docker containers and system.
    
    Senior-level concepts demonstrated:
    - Time-series data management
    - API integration (Docker SDK)
    - Concurrent data collection
    - In-memory circular buffer
    - Performance optimization
    """
    
    def __init__(self, retention_minutes=30):
        self.client = docker.from_env()
        self.retention_minutes = retention_minutes
        self.max_data_points = retention_minutes * 12  # 5-second intervals
        
        # Time-series data storage (circular buffers)
        self.container_metrics: Dict[str, deque] = {}
        self.system_metrics = deque(maxlen=self.max_data_points)
        
        self.running = False
        self.collector_thread = None
    
    def start(self):
        """Start metrics collection"""
        if not self.running:
            self.running = True
            self.collector_thread = threading.Thread(target=self._collection_loop, daemon=True)
            self.collector_thread.start()
            return {"status": "started", "message": "Metrics collection started"}
        return {"status": "already_running"}
    
    def stop(self):
        """Stop metrics collection"""
        self.running = False
        if self.collector_thread:
            self.collector_thread.join(timeout=5)
        return {"status": "stopped"}
    
    def _collection_loop(self):
        """Main collection loop"""
        while self.running:
            try:
                self._collect_metrics()
            except Exception as e:
                print(f"Error collecting metrics: {e}")
            time.sleep(5)  # Collect every 5 seconds
    
    def _collect_metrics(self):
        """Collect metrics from all containers and system"""
        timestamp = datetime.now().isoformat()
        
        # Collect container metrics
        containers = self.client.containers.list()
        for container in containers:
            try:
                stats = container.stats(stream=False)
                metrics = self._parse_container_stats(stats, timestamp)
                
                # Initialize deque for new containers
                if container.name not in self.container_metrics:
                    self.container_metrics[container.name] = deque(maxlen=self.max_data_points)
                
                self.container_metrics[container.name].append(metrics)
            except Exception as e:
                print(f"Error collecting stats for {container.name}: {e}")
        
        # Collect system metrics
        system_data = {
            'timestamp': timestamp,
            'cpu_percent': psutil.cpu_percent(interval=0.1),
            'memory_percent': psutil.virtual_memory().percent,
            'disk_percent': psutil.disk_usage('/').percent,
        }
        self.system_metrics.append(system_data)
    
    def _parse_container_stats(self, stats: Dict, timestamp: str) -> Dict:
        """Parse Docker container stats into useful metrics"""
        # CPU calculation
        cpu_delta = stats['cpu_stats']['cpu_usage']['total_usage'] - \
                   stats['precpu_stats']['cpu_usage']['total_usage']
        system_delta = stats['cpu_stats']['system_cpu_usage'] - \
                      stats['precpu_stats']['system_cpu_usage']
        cpu_percent = 0.0
        if system_delta > 0:
            cpu_percent = (cpu_delta / system_delta) * 100.0
        
        # Memory calculation
        memory_usage = stats['memory_stats'].get('usage', 0)
        memory_limit = stats['memory_stats'].get('limit', 1)
        memory_percent = (memory_usage / memory_limit) * 100 if memory_limit > 0 else 0
        memory_mb = memory_usage / (1024 * 1024)
        
        # Network I/O
        networks = stats.get('networks', {})
        rx_bytes = sum(net['rx_bytes'] for net in networks.values())
        tx_bytes = sum(net['tx_bytes'] for net in networks.values())
        
        return {
            'timestamp': timestamp,
            'cpu_percent': round(cpu_percent, 2),
            'memory_percent': round(memory_percent, 2),
            'memory_mb': round(memory_mb, 2),
            'network_rx_mb': round(rx_bytes / (1024 * 1024), 2),
            'network_tx_mb': round(tx_bytes / (1024 * 1024), 2),
        }
    
    def get_container_metrics(self, container_name: str, minutes: int = 5) -> List[Dict]:
        """Get recent metrics for a specific container"""
        if container_name not in self.container_metrics:
            return []
        
        # Calculate how many data points to return
        data_points = minutes * 12  # 5-second intervals
        metrics = list(self.container_metrics[container_name])
        return metrics[-data_points:]
    
    def get_system_metrics(self, minutes: int = 5) -> List[Dict]:
        """Get recent system metrics"""
        data_points = minutes * 12
        metrics = list(self.system_metrics)
        return metrics[-data_points:]
    
    def get_current_snapshot(self) -> Dict:
        """Get current metrics snapshot for all containers"""
        snapshot = {
            'timestamp': datetime.now().isoformat(),
            'containers': {},
            'system': {}
        }
        
        # Get latest metrics for each container
        for container_name, metrics in self.container_metrics.items():
            if metrics:
                snapshot['containers'][container_name] = metrics[-1]
        
        # Get latest system metrics
        if self.system_metrics:
            snapshot['system'] = self.system_metrics[-1]
        
        return snapshot
    
    def get_alerts(self) -> List[Dict]:
        """Check for metric threshold violations"""
        alerts = []
        snapshot = self.get_current_snapshot()
        
        # Check container CPU
        for container_name, metrics in snapshot['containers'].items():
            if metrics['cpu_percent'] > 80:
                alerts.append({
                    'severity': 'high',
                    'type': 'cpu',
                    'container': container_name,
                    'message': f'CPU usage at {metrics["cpu_percent"]}%',
                    'value': metrics['cpu_percent']
                })
            
            if metrics['memory_percent'] > 85:
                alerts.append({
                    'severity': 'high',
                    'type': 'memory',
                    'container': container_name,
                    'message': f'Memory usage at {metrics["memory_percent"]}%',
                    'value': metrics['memory_percent']
                })
        
        # Check system metrics
        system = snapshot.get('system', {})
        if system.get('cpu_percent', 0) > 90:
            alerts.append({
                'severity': 'critical',
                'type': 'system_cpu',
                'message': f'System CPU at {system["cpu_percent"]}%',
                'value': system['cpu_percent']
            })
        
        return alerts

# Global instance
_metrics_collector = None

def get_metrics_collector() -> MetricsCollector:
    """Get or create the global metrics collector instance"""
    global _metrics_collector
    if _metrics_collector is None:
        _metrics_collector = MetricsCollector()
    return _metrics_collector
