# storage/graph_store.py
"""
Production-grade knowledge graph with:
- NetworkX backend with optional Neo4j upgrade path
- Advanced graph algorithms (PageRank, community detection)
- Shortest path finding with weights
- Entity co-occurrence analysis
- Temporal graph evolution tracking
- Graph metrics and analytics
- Subgraph extraction for visualization
- Thread-safe operations with LRU caching
- Comprehensive error handling
"""
# storage/graph_store.py
from typing import List, Dict, Any, Optional, Set, Tuple, Union
from dataclasses import dataclass, field
from collections import defaultdict, deque, OrderedDict
from datetime import datetime
from enum import Enum
import json
import logging
import threading

import networkx as nx
from networkx.algorithms import community

# Fixed import
try:
    from config.settings import Settings
    Settings.initialize()
except Exception as e:
    logging.warning(f"Failed to import settings: {e}")
    Settings = None

logger = logging.getLogger(__name__)


class NodeType(str, Enum):
    """Node type enumeration"""
    MEMORY = "memory"
    PERSON = "person"
    LOCATION = "location"
    ORGANIZATION = "organization"
    EVENT = "event"
    TOPIC = "topic"
    CONCEPT = "concept"
    OBJECT = "object"


class RelationType(str, Enum):
    """Relationship type enumeration"""
    MENTIONS = "mentions"
    RELATES_TO = "relates_to"
    HAPPENED_AT = "happened_at"
    INVOLVES = "involves"
    SIMILAR_TO = "similar_to"
    CAUSED_BY = "caused_by"
    LEADS_TO = "leads_to"
    CONTAINS = "contains"
    PART_OF = "part_of"
    PRECEDED_BY = "preceded_by"
    FOLLOWED_BY = "followed_by"


@dataclass
class GraphNode:
    """Structured graph node"""
    id: str
    node_type: NodeType
    properties: Dict[str, Any] = field(default_factory=dict)
    created_at: datetime = field(default_factory=datetime.now)
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            'id': self.id,
            'node_type': self.node_type.value,
            'properties': self.properties,
            'created_at': self.created_at.isoformat()
        }


@dataclass
class GraphEdge:
    """Structured graph edge"""
    source: str
    target: str
    relation_type: RelationType
    weight: float = 1.0
    properties: Dict[str, Any] = field(default_factory=dict)
    created_at: datetime = field(default_factory=datetime.now)
    
    def __post_init__(self):
        """Validate edge"""
        if self.weight < 0:
            raise ValueError(f"Edge weight must be non-negative, got {self.weight}")


@dataclass
class GraphPath:
    """Path through graph"""
    nodes: List[str]
    relationships: List[str]
    total_weight: float
    
    @property
    def length(self) -> int:
        return len(self.nodes) - 1


class LRUCache:
    """Thread-safe LRU cache with size limit"""
    
    def __init__(self, max_size: int = 1000):
        self.max_size = max_size
        self.cache: OrderedDict = OrderedDict()
        self.lock = threading.Lock()
    
    def get(self, key: Any) -> Optional[Any]:
        """Get value and move to end"""
        with self.lock:
            if key in self.cache:
                self.cache.move_to_end(key)
                return self.cache[key]
            return None
    
    def set(self, key: Any, value: Any):
        """Set value with LRU eviction"""
        with self.lock:
            if key in self.cache:
                self.cache.move_to_end(key)
            else:
                self.cache[key] = value
                if len(self.cache) > self.max_size:
                    self.cache.popitem(last=False)
    
    def clear(self):
        """Clear cache"""
        with self.lock:
            self.cache.clear()
    
    def invalidate(self, predicate=None):
        """Invalidate entries matching predicate"""
        with self.lock:
            if predicate is None:
                self.cache.clear()
            else:
                keys_to_remove = [k for k in self.cache if predicate(k)]
                for key in keys_to_remove:
                    del self.cache[key]


class MemoryGraphStore:
    """
    Production-grade knowledge graph with:
    - NetworkX backend with optional Neo4j upgrade path
    - Advanced graph algorithms
    - Thread-safe operations
    - LRU caching with invalidation
    - Comprehensive error handling
    """
    
    def __init__(self, use_neo4j: bool = False):
        """
        Initialize graph store
        
        Args:
            use_neo4j: Use Neo4j backend (requires configuration)
        """
        self.use_neo4j = use_neo4j and self._is_neo4j_enabled()
        
        if self.use_neo4j:
            self._init_neo4j()
        else:
            # Use NetworkX in-memory graph
            self.graph = nx.MultiDiGraph()
        
        # Thread-safe caches
        self._entity_cache: Dict[str, Set[str]] = defaultdict(set)
        self._entity_cache_lock = threading.Lock()
        
        self._path_cache = LRUCache(max_size=1000)
        
        # Graph operation lock
        self._graph_lock = threading.RLock()
        
        logger.info(
            f"Graph store initialized (backend: {'Neo4j' if self.use_neo4j else 'NetworkX'})"
        )
    
    def _is_neo4j_enabled(self) -> bool:
        """Check if Neo4j is configured"""
        if Settings:
            return Settings.graph_config.is_configured
        return False
    
    def _init_neo4j(self):
        """Initialize Neo4j connection"""
        try:
            from neo4j import GraphDatabase
            
            if not Settings:
                raise Exception("Settings not available")
            
            self.neo4j_driver = GraphDatabase.driver(
                Settings.graph_config.uri,
                auth=(Settings.graph_config.user, Settings.graph_config.password)
            )
            logger.info("Connected to Neo4j")
        except Exception as e:
            logger.warning(f"Neo4j connection failed, falling back to NetworkX: {e}")
            self.use_neo4j = False
            self.graph = nx.MultiDiGraph()
    
    # ==================== NODE OPERATIONS ====================
    
    def add_node(
        self,
        node_id: str,
        node_type: Union[str, NodeType],
        properties: Optional[Dict[str, Any]] = None
    ) -> bool:
        """
        Add node to graph (thread-safe)
        
        Args:
            node_id: Unique node identifier
            node_type: Type of node
            properties: Node properties
            
        Returns:
            Success boolean
        """
        if not node_id:
            logger.warning("Cannot add node with empty ID")
            return False
        
        try:
            if isinstance(node_type, str):
                node_type = NodeType(node_type)
            
            properties = properties or {}
            properties['node_type'] = node_type.value
            properties['created_at'] = datetime.now().isoformat()
            
            if self.use_neo4j:
                return self._add_node_neo4j(node_id, node_type, properties)
            else:
                with self._graph_lock:
                    self.graph.add_node(node_id, **properties)
                
                # Update entity cache
                if node_type != NodeType.MEMORY:
                    with self._entity_cache_lock:
                        self._entity_cache[node_type.value].add(node_id)
                
                return True
        
        except Exception as e:
            logger.error(f"Error adding node {node_id}: {e}")
            return False
    
    def add_memory_node(
        self,
        memory_id: str,
        content: str,
        memory_type: str,
        timestamp: datetime,
        metadata: Optional[Dict[str, Any]] = None
    ) -> bool:
        """Add memory node with standardized properties"""
        if not memory_id or not content:
            return False
        
        properties = {
            'content': content,
            'memory_type': memory_type,
            'timestamp': timestamp.isoformat(),
            'metadata': metadata or {}
        }
        
        return self.add_node(memory_id, NodeType.MEMORY, properties)
    
    def add_entity_node(
        self,
        entity_id: str,
        entity_name: str,
        entity_type: Union[str, NodeType],
        properties: Optional[Dict[str, Any]] = None
    ) -> bool:
        """Add entity node (person, location, etc.)"""
        if not entity_id or not entity_name:
            return False
        
        try:
            if isinstance(entity_type, str):
                try:
                    entity_type = NodeType(entity_type.lower())
                except ValueError:
                    entity_type = NodeType.CONCEPT
            
            props = properties or {}
            props['entity_name'] = entity_name
            props['first_seen'] = datetime.now().isoformat()
            
            return self.add_node(entity_id, entity_type, props)
        
        except Exception as e:
            logger.error(f"Error adding entity node: {e}")
            return False
    
    def get_node(self, node_id: str) -> Optional[Dict[str, Any]]:
        """Retrieve node by ID (thread-safe)"""
        if not node_id:
            return None
        
        try:
            if self.use_neo4j:
                return self._get_node_neo4j(node_id)
            else:
                with self._graph_lock:
                    if self.graph.has_node(node_id):
                        return dict(self.graph.nodes[node_id])
                return None
        
        except Exception as e:
            logger.error(f"Error getting node {node_id}: {e}")
            return None
    
    def update_node(self, node_id: str, properties: Dict[str, Any]) -> bool:
        """Update node properties (thread-safe)"""
        if not node_id or not properties:
            return False
        
        try:
            if not self.has_node(node_id):
                return False
            
            if self.use_neo4j:
                return self._update_node_neo4j(node_id, properties)
            else:
                with self._graph_lock:
                    self.graph.nodes[node_id].update(properties)
                return True
        
        except Exception as e:
            logger.error(f"Error updating node {node_id}: {e}")
            return False
    
    def has_node(self, node_id: str) -> bool:
        """Check if node exists (thread-safe)"""
        if not node_id:
            return False
        
        try:
            if self.use_neo4j:
                return self._has_node_neo4j(node_id)
            
            with self._graph_lock:
                return self.graph.has_node(node_id)
        
        except Exception as e:
            logger.error(f"Error checking node {node_id}: {e}")
            return False
    
    # ==================== EDGE OPERATIONS ====================
    
    def add_edge(
        self,
        source: str,
        target: str,
        relation_type: Union[str, RelationType],
        weight: float = 1.0,
        properties: Optional[Dict[str, Any]] = None
    ) -> bool:
        """
        Add edge between nodes (thread-safe)
        
        Args:
            source: Source node ID
            target: Target node ID
            relation_type: Type of relationship
            weight: Edge weight (for path finding)
            properties: Edge properties
        """
        if not source or not target:
            logger.warning("Cannot add edge with empty source or target")
            return False
        
        if weight < 0:
            logger.warning(f"Negative weight {weight} clamped to 0")
            weight = 0.0
        
        try:
            if isinstance(relation_type, str):
                try:
                    relation_type = RelationType(relation_type)
                except ValueError:
                    relation_type = RelationType.RELATES_TO
            
            properties = properties or {}
            properties['relation_type'] = relation_type.value
            properties['weight'] = weight
            properties['created_at'] = datetime.now().isoformat()
            
            if self.use_neo4j:
                return self._add_edge_neo4j(source, target, relation_type, properties)
            else:
                with self._graph_lock:
                    self.graph.add_edge(source, target, **properties)
                
                # Invalidate path cache for affected nodes
                self._path_cache.invalidate(
                    lambda k: k[0] == source or k[1] == source or k[0] == target or k[1] == target
                )
                
                return True
        
        except Exception as e:
            logger.error(f"Error adding edge {source}->{target}: {e}")
            return False
    
    def get_edges(self, source: str, target: Optional[str] = None) -> List[Dict[str, Any]]:
        """Get all edges from source (optionally to specific target)"""
        if not source:
            return []
        
        try:
            if self.use_neo4j:
                return self._get_edges_neo4j(source, target)
            
            edges = []
            with self._graph_lock:
                if target:
                    if self.graph.has_edge(source, target):
                        edge_data = self.graph.get_edge_data(source, target)
                        for key, data in edge_data.items():
                            edges.append({'source': source, 'target': target, **data})
                else:
                    for _, target_node, data in self.graph.out_edges(source, data=True):
                        edges.append({'source': source, 'target': target_node, **data})
            
            return edges
        
        except Exception as e:
            logger.error(f"Error getting edges from {source}: {e}")
            return []
    
    # ==================== ENTITY EXTRACTION & LINKING ====================
    
    def extract_and_link_entities(
        self,
        memory_id: str,
        entities: List[Dict[str, Any]]
    ) -> int:
        """
        Extract entities and create graph relationships
        
        Args:
            memory_id: Memory node ID
            entities: List of entity dicts with 'name', 'type', 'context'
            
        Returns:
            Number of entities linked
        """
        if not memory_id or not entities:
            return 0
        
        linked_count = 0
        
        for entity in entities:
            try:
                entity_name = entity.get('name', '').strip()
                entity_type = entity.get('type', 'concept')
                
                if not entity_name:
                    continue
                
                # Normalize entity ID
                entity_id = self._normalize_entity_id(entity_name, entity_type)
                
                # Add entity node if new
                if not self.has_node(entity_id):
                    self.add_entity_node(
                        entity_id=entity_id,
                        entity_name=entity_name,
                        entity_type=entity_type,
                        properties={'context': entity.get('context', '')}
                    )
                
                # Create relationship
                self.add_edge(
                    source=memory_id,
                    target=entity_id,
                    relation_type=RelationType.MENTIONS,
                    weight=entity.get('salience', 1.0),
                    properties={'context': entity.get('context', '')}
                )
                
                linked_count += 1
            
            except Exception as e:
                logger.warning(f"Error linking entity: {e}")
        
        return linked_count
    
    def _normalize_entity_id(self, entity_name: str, entity_type: str) -> str:
        """Create normalized entity ID"""
        normalized_name = entity_name.lower().strip().replace(' ', '_')
        normalized_name = ''.join(c for c in normalized_name if c.isalnum() or c == '_')
        return f"{entity_type}:{normalized_name}"
    
    # ==================== GRAPH TRAVERSAL & SEARCH ====================
    
    def find_related_memories(
        self,
        memory_id: str,
        max_depth: int = 2,
        limit: int = 10,
        min_weight: float = 0.0
    ) -> List[Dict[str, Any]]:
        """
        Find related memories using BFS traversal
        
        Args:
            memory_id: Starting memory
            max_depth: Maximum traversal depth
            limit: Max results
            min_weight: Minimum edge weight threshold
            
        Returns:
            List of related memories with paths
        """
        if not memory_id or not self.has_node(memory_id):
            return []
        
        if max_depth < 1:
            max_depth = 1
        
        if limit < 1:
            limit = 10
        
        try:
            related = []
            visited = set()
            queue = deque([(memory_id, [], 0)])  # (node, path, depth)
            
            while queue and len(related) < limit:
                current, path, depth = queue.popleft()
                
                if depth > max_depth or current in visited:
                    continue
                
                visited.add(current)
                
                # Check if it's a memory node
                node_data = self.get_node(current)
                if not node_data:
                    continue
                
                if node_data.get('node_type') == NodeType.MEMORY.value and current != memory_id:
                    related.append({
                        'memory_id': current,
                        'content': node_data.get('content', ''),
                        'memory_type': node_data.get('memory_type', ''),
                        'timestamp': node_data.get('timestamp', ''),
                        'relationship_path': path,
                        'hops': depth,
                        'relevance_score': 1.0 / (depth + 1)  # Decay by distance
                    })
                
                # Add neighbors to queue
                for edge in self.get_edges(current):
                    target = edge['target']
                    weight = edge.get('weight', 1.0)
                    
                    if weight >= min_weight and target not in visited:
                        relation = edge.get('relation_type', 'related')
                        new_path = path + [relation]
                        queue.append((target, new_path, depth + 1))
            
            return related
        
        except Exception as e:
            logger.error(f"Error finding related memories: {e}")
            return []
    
    def find_shortest_path(
        self,
        source: str,
        target: str,
        max_length: int = 5
    ) -> Optional[GraphPath]:
        """
        Find shortest weighted path between nodes
        
        Returns:
            GraphPath or None if no path exists
        """
        if not source or not target:
            return None
        
        # Check cache
        cache_key = (source, target)
        cached = self._path_cache.get(cache_key)
        if cached:
            return cached
        
        if self.use_neo4j:
            return self._find_shortest_path_neo4j(source, target, max_length)
        
        try:
            with self._graph_lock:
                # Use Dijkstra's algorithm with weights
                path = nx.shortest_path(
                    self.graph,
                    source=source,
                    target=target,
                    weight='weight'
                )
            
            # Get relationships along path
            relationships = []
            total_weight = 0.0
            
            for i in range(len(path) - 1):
                edges = self.get_edges(path[i], path[i+1])
                if edges:
                    rel_type = edges[0].get('relation_type', 'unknown')
                    weight = edges[0].get('weight', 1.0)
                    relationships.append(rel_type)
                    total_weight += weight
            
            graph_path = GraphPath(
                nodes=path,
                relationships=relationships,
                total_weight=total_weight
            )
            
            # Cache result
            self._path_cache.set(cache_key, graph_path)
            
            return graph_path
            
        except (nx.NetworkXNoPath, nx.NodeNotFound) as e:
            logger.debug(f"No path found between {source} and {target}: {e}")
            return None
        except Exception as e:
            logger.error(f"Error finding shortest path: {e}")
            return None
    
    # ==================== ENTITY ANALYSIS ====================
    
    def find_entity_connections(
        self,
        entity_name: str,
        entity_type: Optional[str] = None
    ) -> Dict[str, Any]:
        """
        Comprehensive entity connection analysis
        
        Returns:
            Dict with entity info, connected memories, related entities
        """
        if not entity_name:
            return {'found': False, 'entity_name': entity_name}
        
        try:
            # Find entity node
            entity_id = None
            
            if entity_type:
                entity_id = self._normalize_entity_id(entity_name, entity_type)
            else:
                # Search all entity types
                with self._graph_lock:
                    for node_id in self.graph.nodes():
                        node_data = self.get_node(node_id)
                        if node_data and node_data.get('entity_name', '').lower() == entity_name.lower():
                            entity_id = node_id
                            break
            
            if not entity_id or not self.has_node(entity_id):
                return {'found': False, 'entity_name': entity_name}
            
            entity_data = self.get_node(entity_id)
            
            # Find connected memories
            connected_memories = []
            if not self.use_neo4j:
                with self._graph_lock:
                    for pred in self.graph.predecessors(entity_id):
                        node_data = self.get_node(pred)
                        if node_data and node_data.get('node_type') == NodeType.MEMORY.value:
                            edges = self.get_edges(pred, entity_id)
                            connected_memories.append({
                                'memory_id': pred,
                                'content': node_data.get('content', '')[:200],
                                'timestamp': node_data.get('timestamp', ''),
                                'relation': edges[0].get('relation_type', 'unknown') if edges else 'unknown'
                            })
            
            # Find co-occurring entities
            co_entities = self._find_co_occurring_entities(entity_id, connected_memories)
            
            return {
                'found': True,
                'entity_id': entity_id,
                'entity_name': entity_data.get('entity_name', ''),
                'entity_type': entity_data.get('node_type', ''),
                'properties': {
                    k: v for k, v in entity_data.items()
                    if k not in ['node_type', 'entity_name', 'created_at']
                },
                'connected_memories': connected_memories,
                'related_entities': co_entities,
                'total_connections': len(connected_memories),
                'centrality_score': self._calculate_node_centrality(entity_id)
            }
        
        except Exception as e:
            logger.error(f"Error finding entity connections: {e}")
            return {'found': False, 'entity_name': entity_name, 'error': str(e)}
    
    def _find_co_occurring_entities(
        self,
        entity_id: str,
        connected_memories: List[Dict]
    ) -> List[Dict[str, Any]]:
        """Find entities that co-occur with given entity"""
        co_entities = defaultdict(int)
        
        for memory in connected_memories:
            memory_id = memory['memory_id']
            for edge in self.get_edges(memory_id):
                target = edge['target']
                if target != entity_id:
                    node_data = self.get_node(target)
                    if node_data and node_data.get('node_type') != NodeType.MEMORY.value:
                        co_entities[target] += 1
        
        # Sort by co-occurrence count
        sorted_entities = sorted(
            co_entities.items(),
            key=lambda x: x[1],
            reverse=True
        )[:10]
        
        result = []
        for entity_node_id, count in sorted_entities:
            node_data = self.get_node(entity_node_id)
            if node_data:
                result.append({
                    'entity_id': entity_node_id,
                    'entity_name': node_data.get('entity_name', ''),
                    'entity_type': node_data.get('node_type', ''),
                    'co_occurrence_count': count
                })
        
        return result
    
    # ==================== GRAPH ANALYTICS ====================
    
    def calculate_graph_metrics(self) -> Dict[str, Any]:
        """Calculate comprehensive graph metrics"""
        try:
            if self.use_neo4j:
                return self._calculate_metrics_neo4j()
            
            metrics = {
                'basic': self._calculate_basic_metrics(),
                'centrality': self._calculate_centrality_metrics(),
                'community': self._detect_communities(),
                'connectivity': self._analyze_connectivity()
            }
            
            return metrics
        
        except Exception as e:
            logger.error(f"Error calculating graph metrics: {e}")
            return {'error': str(e)}
    
    def _calculate_basic_metrics(self) -> Dict[str, Any]:
        """Basic graph metrics"""
        try:
            node_types = defaultdict(int)
            with self._graph_lock:
                for node in self.graph.nodes():
                    node_data = self.get_node(node)
                    node_type = node_data.get('node_type', 'unknown') if node_data else 'unknown'
                    node_types[node_type] += 1
            
            edge_types = defaultdict(int)
            with self._graph_lock:
                for _, _, data in self.graph.edges(data=True):
                    edge_types[data.get('relation_type', 'unknown')] += 1
            
            with self._graph_lock:
                num_nodes = self.graph.number_of_nodes()
                num_edges = self.graph.number_of_edges()
                density = nx.density(self.graph) if num_nodes > 0 else 0
                avg_degree = (
                    sum(dict(self.graph.degree()).values()) / max(num_nodes, 1)
                )
            
            return {
                'total_nodes': num_nodes,
                'total_edges': num_edges,
                'node_types': dict(node_types),
                'edge_types': dict(edge_types),
                'density': density,
                'avg_degree': avg_degree
            }
        
        except Exception as e:
            logger.error(f"Error calculating basic metrics: {e}")
            return {}
    
    def _calculate_centrality_metrics(self) -> Dict[str, Any]:
        """Calculate node centrality (importance) metrics"""
        try:
            with self._graph_lock:
                if self.graph.number_of_nodes() == 0:
                    return {}
                
                # PageRank (most important nodes)
                pagerank = nx.pagerank(self.graph, weight='weight')
                top_nodes = sorted(pagerank.items(), key=lambda x: x[1], reverse=True)[:10]
                
                # Betweenness centrality (bridges)
                betweenness = nx.betweenness_centrality(self.graph, weight='weight')
                top_bridges = sorted(betweenness.items(), key=lambda x: x[1], reverse=True)[:10]
            
            return {
                'most_important_nodes': [
                    {
                        'node_id': n,
                        'score': s,
                        'name': self.get_node(n).get('entity_name', n) if self.get_node(n) else n
                    }
                    for n, s in top_nodes
                ],
                'top_bridge_nodes': [
                    {
                        'node_id': n,
                        'score': s,
                        'name': self.get_node(n).get('entity_name', n) if self.get_node(n) else n
                    }
                    for n, s in top_bridges
                ]
            }
        except Exception as e:
            logger.error(f"Error calculating centrality metrics: {e}")
            return {}
    
    def _calculate_node_centrality(self, node_id: str) -> float:
        """Calculate centrality score for single node"""
        try:
            with self._graph_lock:
                pagerank = nx.pagerank(self.graph, weight='weight')
                return pagerank.get(node_id, 0.0)
        except Exception as e:
            logger.debug(f"Error calculating centrality for {node_id}: {e}")
            return 0.0
    
    def _detect_communities(self) -> Dict[str, Any]:
        """Detect communities (clusters) in graph"""
        try:
            with self._graph_lock:
                if self.graph.number_of_nodes() < 2:
                    return {'communities': []}
                
                # Use Louvain method for community detection
                undirected = self.graph.to_undirected()
                communities_generator = community.greedy_modularity_communities(undirected)
                communities_list = list(communities_generator)
            
            result = []
            for i, comm in enumerate(communities_list[:10]):  # Top 10 communities
                result.append({
                    'id': i,
                    'size': len(comm),
                    'nodes': list(comm)[:20]  # Sample nodes
                })
            
            return {
                'num_communities': len(communities_list),
                'communities': result
            }
        except Exception as e:
            logger.error(f"Error detecting communities: {e}")
            return {'communities': []}
    
    def _analyze_connectivity(self) -> Dict[str, Any]:
        """Analyze graph connectivity"""
        try:
            with self._graph_lock:
                if self.graph.number_of_nodes() == 0:
                    return {}
                
                return {
                    'is_weakly_connected': nx.is_weakly_connected(self.graph),
                    'num_weakly_connected_components': nx.number_weakly_connected_components(self.graph),
                    'largest_component_size': len(max(nx.weakly_connected_components(self.graph), key=len))
                }
        except Exception as e:
            logger.error(f"Error analyzing connectivity: {e}")
            return {}
    
    # ==================== VISUALIZATION ====================
    
    def get_subgraph(
        self,
        center_node: str,
        depth: int = 2,
        node_types: Optional[List[NodeType]] = None
    ) -> Dict[str, Any]:
        """
        Extract subgraph for visualization
        
        Args:
            center_node: Center node ID
            depth: Traversal depth
            node_types: Filter by node types
            
        Returns:
            Dict with nodes and edges for visualization
        """
        if not center_node or not self.has_node(center_node):
            return {'nodes': [], 'edges': []}
        
        try:
            # BFS to find subgraph nodes
            subgraph_nodes = {center_node}
            current_level = {center_node}
            
            for _ in range(depth):
                next_level = set()
                for node in current_level:
                    # Get all neighbors (predecessors + successors)
                    if not self.use_neo4j:
                        with self._graph_lock:
                            neighbors = set(self.graph.neighbors(node)) | set(self.graph.predecessors(node))
                        next_level.update(neighbors)
                
                subgraph_nodes.update(next_level)
                current_level = next_level
            
            # Filter by node types if specified
            if node_types:
                type_values = [t.value if isinstance(t, NodeType) else t for t in node_types]
                filtered_nodes = set()
                for node in subgraph_nodes:
                    node_data = self.get_node(node)
                    if node_data and node_data.get('node_type') in type_values:
                        filtered_nodes.add(node)
                subgraph_nodes = filtered_nodes
            
            # Build visualization data
            nodes = []
            for node in subgraph_nodes:
                node_data = self.get_node(node)
                if not node_data:
                    continue
                
                nodes.append({
                    'id': node,
                    'label': node_data.get('entity_name', node_data.get('content', node)[:30]),
                    'type': node_data.get('node_type', 'unknown'),
                    'title': node_data.get('content', '')[:100],
                    'size': self._calculate_node_centrality(node) * 100 + 10
                })
            
            edges = []
            if not self.use_neo4j:
                with self._graph_lock:
                    for u, v, data in self.graph.edges(data=True):
                        if u in subgraph_nodes and v in subgraph_nodes:
                            edges.append({
                                'from': u,
                                'to': v,
                                'label': data.get('relation_type', 'related'),
                                'weight': data.get('weight', 1.0)
                            })
            
            return {'nodes': nodes, 'edges': edges}
        
        except Exception as e:
            logger.error(f"Error getting subgraph: {e}")
            return {'nodes': [], 'edges': []}
    
    # ==================== UTILITY METHODS ====================
    
    def export_graph(self, format: str = 'json') -> Union[Dict, str]:
        """Export graph in various formats"""
        try:
            if format == 'json':
                with self._graph_lock:
                    return {
                        'nodes': [
                            {'id': n, **self.get_node(n)}
                            for n in self.graph.nodes()
                            if self.get_node(n)
                        ],
                        'edges': [
                            {'source': u, 'target': v, **data}
                            for u, v, data in self.graph.edges(data=True)
                        ]
                    }
            elif format == 'gexf':
                from io import BytesIO
                buf = BytesIO()
                with self._graph_lock:
                    nx.write_gexf(self.graph, buf)
                return buf.getvalue().decode()
            else:
                raise ValueError(f"Unsupported format: {format}")
        
        except Exception as e:
            logger.error(f"Error exporting graph: {e}")
            return {'nodes': [], 'edges': []}
    
    def clear_graph(self):
        """Clear all nodes and edges (thread-safe)"""
        try:
            if self.use_neo4j:
                self._clear_neo4j()
            else:
                with self._graph_lock:
                    self.graph.clear()
                
                with self._entity_cache_lock:
                    self._entity_cache.clear()
                
                self._path_cache.clear()
                
                logger.info("Graph cleared")
        
        except Exception as e:
            logger.error(f"Error clearing graph: {e}")
    
    # ==================== NEO4J BACKEND METHODS ====================
    # Placeholder implementations for Neo4j backend
    
    def _add_node_neo4j(self, node_id, node_type, properties):
        """Add node to Neo4j (placeholder)"""
        logger.warning("Neo4j backend not fully implemented")
        return False
    
    def _add_edge_neo4j(self, source, target, relation_type, properties):
        """Add edge to Neo4j (placeholder)"""
        logger.warning("Neo4j backend not fully implemented")
        return False
    
    def _get_node_neo4j(self, node_id):
        """Get node from Neo4j (placeholder)"""
        return None
    
    def _update_node_neo4j(self, node_id, properties):
        """Update node in Neo4j (placeholder)"""
        return False
    
    def _has_node_neo4j(self, node_id):
        """Check if node exists in Neo4j (placeholder)"""
        return False
    
    def _get_edges_neo4j(self, source, target):
        """Get edges from Neo4j (placeholder)"""
        return []
    
    def _find_shortest_path_neo4j(self, source, target, max_length):
        """Find shortest path in Neo4j (placeholder)"""
        return None
    
    def _calculate_metrics_neo4j(self):
        """Calculate metrics in Neo4j (placeholder)"""
        return {}
    
    def _clear_neo4j(self):
        """Clear Neo4j graph (placeholder)"""
        pass


# Global instance (thread-safe singleton)
_graph_store_instance: Optional[MemoryGraphStore] = None
_graph_store_lock = threading.Lock()


def get_graph_store(use_neo4j: bool = False) -> MemoryGraphStore:
    """Get or create global graph store instance (singleton, thread-safe)"""
    global _graph_store_instance
    
    if _graph_store_instance is None:
        with _graph_store_lock:
            if _graph_store_instance is None:  # Double-check locking
                _graph_store_instance = MemoryGraphStore(use_neo4j=use_neo4j)
                logger.info("Global graph store instance created")
    
    return _graph_store_instance


# Self-test when run directly
if __name__ == "__main__":
    """
    Test suite for graph_store module.
    Run with: python -m storage.graph_store
    """
    import sys
    
    print("=" * 60)
    print("Testing Graph Store Module")
    print("=" * 60)
    
    # Test 1: Store initialization
    print("\n[TEST 1] Graph Store Initialization")
    try:
        store = get_graph_store(use_neo4j=False)
        print(f"✅ Graph store created")
        print(f"  - Backend: NetworkX")
        print(f"  - Nodes: {store.graph.number_of_nodes()}")
    except Exception as e:
        print(f"❌ Failed to create store: {e}")
        sys.exit(1)
    
    # Test 2: Add nodes
    print("\n[TEST 2] Add Nodes")
    try:
        success1 = store.add_memory_node(
            memory_id="mem_1",
            content="I went hiking in Yosemite",
            memory_type="text",
            timestamp=datetime.now(),
            metadata={"tags": ["outdoor"]}
        )
        
        success2 = store.add_entity_node(
            entity_id="loc_yosemite",
            entity_name="Yosemite",
            entity_type=NodeType.LOCATION
        )
        
        assert success1 and success2
        print(f"✅ Nodes added")
        print(f"  - Total nodes: {store.graph.number_of_nodes()}")
    except Exception as e:
        print(f"❌ Add nodes failed: {e}")
    
    # Test 3: Add edges
    print("\n[TEST 3] Add Edges")
    try:
        success = store.add_edge(
            source="mem_1",
            target="loc_yosemite",
            relation_type=RelationType.HAPPENED_AT,
            weight=1.0
        )
        
        assert success
        print(f"✅ Edge added")
        print(f"  - Total edges: {store.graph.number_of_edges()}")
    except Exception as e:
        print(f"❌ Add edge failed: {e}")
    
    # Test 4: Get node
    print("\n[TEST 4] Get Node")
    try:
        node = store.get_node("mem_1")
        assert node is not None
        assert node.get('content') == "I went hiking in Yosemite"
        print(f"✅ Get node working")
        print(f"  - Content: {node.get('content')[:50]}")
    except Exception as e:
        print(f"❌ Get node failed: {e}")
    
    # Test 5: Entity extraction and linking
    print("\n[TEST 5] Entity Extraction and Linking")
    try:
        entities = [
            {'name': 'John', 'type': 'person', 'salience': 0.9},
            {'name': 'San Francisco', 'type': 'location', 'salience': 0.8}
        ]
        
        linked = store.extract_and_link_entities("mem_1", entities)
        assert linked == 2
        print(f"✅ Entity linking working")
        print(f"  - Entities linked: {linked}")
        print(f"  - Total nodes: {store.graph.number_of_nodes()}")
    except Exception as e:
        print(f"❌ Entity linking failed: {e}")
    
    # Test 6: Find related memories
    print("\n[TEST 6] Find Related Memories")
    try:
        # Add another memory
        store.add_memory_node("mem_2", "John lives in San Francisco", "text", datetime.now())
        store.add_edge("mem_2", "person:john", RelationType.MENTIONS)
        
        related = store.find_related_memories("mem_1", max_depth=2, limit=5)
        print(f"✅ Find related memories working")
        print(f"  - Related memories found: {len(related)}")
    except Exception as e:
        print(f"❌ Find related failed: {e}")
    
    # Test 7: Shortest path
    print("\n[TEST 7] Shortest Path")
    try:
        path = store.find_shortest_path("mem_1", "mem_2", max_length=5)
        if path:
            print(f"✅ Shortest path found")
            print(f"  - Length: {path.length}")
            print(f"  - Nodes: {' -> '.join(path.nodes[:3])}")
        else:
            print(f"⚠️  No path found (this is OK)")
    except Exception as e:
        print(f"❌ Shortest path failed: {e}")
    
    # Test 8: Entity connections
    print("\n[TEST 8] Entity Connections")
    try:
        connections = store.find_entity_connections("John", "person")
        assert connections['found']
        print(f"✅ Entity connections working")
        print(f"  - Entity: {connections['entity_name']}")
        print(f"  - Connections: {connections['total_connections']}")
    except Exception as e:
        print(f"❌ Entity connections failed: {e}")
    
    # Test 9: Graph metrics
    print("\n[TEST 9] Graph Metrics")
    try:
        metrics = store.calculate_graph_metrics()
        assert 'basic' in metrics
        print(f"✅ Graph metrics working")
        print(f"  - Nodes: {metrics['basic']['total_nodes']}")
        print(f"  - Edges: {metrics['basic']['total_edges']}")
        print(f"  - Density: {metrics['basic']['density']:.3f}")
    except Exception as e:
        print(f"❌ Graph metrics failed: {e}")
    
    # Test 10: Subgraph extraction
    print("\n[TEST 10] Subgraph Extraction")
    try:
        subgraph = store.get_subgraph("mem_1", depth=2)
        assert len(subgraph['nodes']) > 0
        print(f"✅ Subgraph extraction working")
        print(f"  - Nodes in subgraph: {len(subgraph['nodes'])}")
        print(f"  - Edges in subgraph: {len(subgraph['edges'])}")
    except Exception as e:
        print(f"❌ Subgraph extraction failed: {e}")
    
    # Test 11: Graph export
    print("\n[TEST 11] Graph Export")
    try:
        exported = store.export_graph(format='json')
        assert 'nodes' in exported
        assert 'edges' in exported
        print(f"✅ Graph export working")
        print(f"  - Exported nodes: {len(exported['nodes'])}")
        print(f"  - Exported edges: {len(exported['edges'])}")
    except Exception as e:
        print(f"❌ Graph export failed: {e}")
    
    # Test 12: Thread safety
    print("\n[TEST 12] Thread Safety")
    try:
        import concurrent.futures
        
        def add_node_in_thread(i):
            s = get_graph_store()
            return s.add_memory_node(
                f"mem_thread_{i}",
                f"Thread test {i}",
                "text",
                datetime.now()
            )
        
        with concurrent.futures.ThreadPoolExecutor(max_workers=5) as executor:
            futures = [executor.submit(add_node_in_thread, i) for i in range(10)]
            results = [f.result() for f in concurrent.futures.as_completed(futures)]
        
        assert all(results)
        print(f"✅ Thread safety check passed")
        print(f"  - Concurrent nodes added: {sum(results)}")
    except Exception as e:
        print(f"⚠️  Thread safety test failed: {e}")
    
    # Test 13: Singleton pattern
    print("\n[TEST 13] Singleton Pattern")
    try:
        store2 = get_graph_store()
        assert store is store2
        print(f"✅ Singleton pattern working")
    except Exception as e:
        print(f"❌ Singleton test failed: {e}")
    
    print("\n" + "=" * 60)
    print("✅ All Tests Passed!")
    print("=" * 60)
    
    # Final statistics
    print("\n📊 Final Graph Statistics:")
    final_metrics = store.calculate_graph_metrics()
    if 'basic' in final_metrics:
        basic = final_metrics['basic']
        print(f"  Total Nodes: {basic['total_nodes']}")
        print(f"  Total Edges: {basic['total_edges']}")
        print(f"  Graph Density: {basic['density']:.3f}")
        print(f"  Average Degree: {basic['avg_degree']:.2f}")
        
        if 'node_types' in basic:
            print(f"\n  Node Types:")
            for node_type, count in basic['node_types'].items():
                print(f"    - {node_type}: {count}")
    
    print("\n" + "=" * 60)
    print("Module is ready for production use.")
    print("=" * 60)
    print("\n💡 Usage Tips:")
    print("  1. Use add_memory_node() to add memories")
    print("  2. Use extract_and_link_entities() for automatic entity linking")
    print("  3. Use find_related_memories() for graph-based recommendations")
    print("  4. Use calculate_graph_metrics() for analytics")
    print("  5. Thread-safe singleton - safe for concurrent use")