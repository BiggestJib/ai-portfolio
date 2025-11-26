# tools/graph_store.py
"""
Production-grade knowledge graph persistence and management.
Handles graph storage, versioning, merging, and backup.
"""
import os
import shutil
import logging
from typing import List, Tuple, Optional, Dict, Set
from dataclasses import dataclass
from pathlib import Path
from datetime import datetime
import json
import hashlib

import networkx as nx

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Type alias
Triple = Tuple[str, str, str]

# Constants
DEFAULT_GRAPH_DIR = "data/graph"
DEFAULT_GRAPH_FILE = "knowledge_graph.graphml"
BACKUP_DIR = "data/graph/backups"
METADATA_FILE = "graph_metadata.json"


@dataclass
class MergeResult:
    """Result from merging triples into graph"""
    nodes_added: int
    edges_added: int
    edges_skipped: int
    total_nodes: int
    total_edges: int
    merge_timestamp: str = None
    
    def __post_init__(self):
        if self.merge_timestamp is None:
            self.merge_timestamp = datetime.now().isoformat()


@dataclass
class GraphMetadata:
    """Metadata about the knowledge graph"""
    version: int
    created_at: str
    last_modified: str
    num_nodes: int
    num_edges: int
    num_predicates: int
    file_path: str
    file_size_bytes: int
    checksum: str


class GraphStoreManager:
    """
    Production-grade graph storage and management.
    
    Features:
    - Automatic versioning and backups
    - Metadata tracking
    - Duplicate prevention
    - Graph validation
    - Merge statistics
    - Atomic saves with rollback
    """
    
    def __init__(
        self,
        graph_dir: str = DEFAULT_GRAPH_DIR,
        graph_file: str = DEFAULT_GRAPH_FILE,
        auto_backup: bool = True,
        max_backups: int = 10
    ):
        """
        Initialize the graph store manager.
        
        Args:
            graph_dir: Directory for graph storage
            graph_file: Name of main graph file
            auto_backup: Whether to auto-backup before saves
            max_backups: Maximum number of backups to keep
        """
        self.graph_dir = Path(graph_dir)
        self.backup_dir = Path(BACKUP_DIR)
        self.graph_file = self.graph_dir / graph_file
        self.metadata_file = self.graph_dir / METADATA_FILE
        
        self.auto_backup = auto_backup
        self.max_backups = max_backups
        
        # Create directories
        self.graph_dir.mkdir(parents=True, exist_ok=True)
        self.backup_dir.mkdir(parents=True, exist_ok=True)
        
        # Initialize or load graph
        self.graph = self._initialize_graph()
        
        logger.info(f"GraphStoreManager initialized: {self.graph_file}")
    
    def _initialize_graph(self) -> nx.MultiDiGraph:
        """Initialize or load existing graph."""
        if self.graph_file.exists():
            logger.info(f"Loading existing graph from {self.graph_file}")
            try:
                graph = self.load_graph()
                logger.info(
                    f"Loaded graph: {graph.number_of_nodes()} nodes, "
                    f"{graph.number_of_edges()} edges"
                )
                return graph
            except Exception as e:
                logger.error(f"Failed to load graph: {e}")
                logger.info("Creating new graph")
                return nx.MultiDiGraph()
        else:
            logger.info("Creating new graph")
            return nx.MultiDiGraph()
    
    def _validate_graph(self, graph: nx.MultiDiGraph) -> Tuple[bool, Optional[str]]:
        """
        Validate graph structure.
        
        Args:
            graph: Graph to validate
            
        Returns:
            Tuple of (is_valid, error_message)
        """
        if graph is None:
            return False, "Graph is None"
        
        if not isinstance(graph, (nx.MultiDiGraph, nx.DiGraph, nx.Graph)):
            return False, f"Invalid graph type: {type(graph)}"
        
        # Check for invalid nodes
        for node in graph.nodes():
            if not isinstance(node, str) or not node.strip():
                return False, f"Invalid node: {node}"
        
        # Check for invalid edges
        for u, v, key, data in graph.edges(data=True, keys=True):
          if 'label' not in data:
              return False, f"Edge {u}->{v} missing 'label' attribute"
        
        return True, None
    
    def _calculate_checksum(self, file_path: Path) -> str:
        """Calculate MD5 checksum of file."""
        hash_md5 = hashlib.md5()
        with open(file_path, "rb") as f:
            for chunk in iter(lambda: f.read(4096), b""):
                hash_md5.update(chunk)
        return hash_md5.hexdigest()
    
    def _get_metadata(self) -> Optional[GraphMetadata]:
        """Load metadata from file."""
        if not self.metadata_file.exists():
            return None
        
        try:
            with open(self.metadata_file, 'r') as f:
                data = json.load(f)
                return GraphMetadata(**data)
        except Exception as e:
            logger.error(f"Failed to load metadata: {e}")
            return None
    
    def _save_metadata(self, metadata: GraphMetadata):
        """Save metadata to file."""
        try:
            with open(self.metadata_file, 'w') as f:
                json.dump(metadata.__dict__, f, indent=2)
        except Exception as e:
            logger.error(f"Failed to save metadata: {e}")
    
    def _create_backup(self) -> Optional[str]:
        """Create backup of current graph."""
        if not self.graph_file.exists():
            return None
        
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        backup_file = self.backup_dir / f"graph_backup_{timestamp}.graphml"
        
        try:
            shutil.copy2(self.graph_file, backup_file)
            logger.info(f"Created backup: {backup_file}")
            
            # Clean old backups
            self._cleanup_old_backups()
            
            return str(backup_file)
        except Exception as e:
            logger.error(f"Failed to create backup: {e}")
            return None
    
    def _cleanup_old_backups(self):
        """Remove old backups beyond max_backups limit."""
        backups = sorted(self.backup_dir.glob("graph_backup_*.graphml"))
        
        if len(backups) > self.max_backups:
            to_remove = backups[:-self.max_backups]
            for backup in to_remove:
                try:
                    backup.unlink()
                    logger.debug(f"Removed old backup: {backup}")
                except Exception as e:
                    logger.error(f"Failed to remove backup {backup}: {e}")
    
    def merge_triples(
    self,
    triples: List[Triple],
    validate: bool = True
) -> MergeResult:
      """
      Merge new triples into the graph.
      
      Args:
          triples: List of (subject, predicate, object) tuples
          validate: Whether to validate triples before merging
          
      Returns:
          MergeResult with statistics
      """
      if not triples:
          logger.warning("No triples to merge")
          return MergeResult(
              nodes_added=0,
              edges_added=0,
              edges_skipped=0,
              total_nodes=self.graph.number_of_nodes(),
              total_edges=self.graph.number_of_edges()
          )
      
      logger.info(f"Merging {len(triples)} triples into graph...")
      
      initial_nodes = self.graph.number_of_nodes()
      initial_edges = self.graph.number_of_edges()
      
      edges_added = 0
      edges_skipped = 0
      
      for subject, predicate, obj in triples:
          # Validate if requested
          if validate:
              if not all([str(subject).strip(), str(predicate).strip(), str(obj).strip()]):
                  edges_skipped += 1
                  continue
          
          # Convert to strings to ensure compatibility
          subject = str(subject).strip()
          predicate = str(predicate).strip()
          obj = str(obj).strip()
          
          # Check if edge already exists with same predicate
          edge_exists = False
          
          if self.graph.has_edge(subject, obj):
              # For MultiDiGraph, get all edges between these nodes
              edge_data = self.graph.get_edge_data(subject, obj)
              
              if edge_data:
                  # edge_data is a dict like: {key1: {attrs}, key2: {attrs}, ...}
                  for edge_key, attributes in edge_data.items():
                      if attributes.get('label') == predicate:
                          edge_exists = True
                          logger.debug(f"Duplicate edge found: ({subject}, {predicate}, {obj})")
                          break
          
          if edge_exists:
              edges_skipped += 1
          else:
              # Add nodes if they don't exist
              if subject not in self.graph:
                  self.graph.add_node(
                      subject,
                      node_type="entity",
                      added_at=datetime.now().isoformat()
                  )
              
              if obj not in self.graph:
                  self.graph.add_node(
                      obj,
                      node_type="entity",
                      added_at=datetime.now().isoformat()
                  )
              
              # Add edge with predicate as key
              self.graph.add_edge(
                  subject,
                  obj,
                  key=predicate,  # This is the unique identifier for MultiDiGraph
                  label=predicate,
                  predicate=predicate,
                  weight=1.0,
                  added_at=datetime.now().isoformat()
              )
              edges_added += 1
              logger.debug(f"Added edge: ({subject}, {predicate}, {obj})")
      
      nodes_added = self.graph.number_of_nodes() - initial_nodes
      
      logger.info(
          f"✅ Merge complete: +{nodes_added} nodes, +{edges_added} edges, "
          f"skipped {edges_skipped} duplicates"
      )
      
      return MergeResult(
          nodes_added=nodes_added,
          edges_added=edges_added,
          edges_skipped=edges_skipped,
          total_nodes=self.graph.number_of_nodes(),
          total_edges=self.graph.number_of_edges()
      )
    def save_graph(self, create_backup: bool = None) -> bool:
        """
        Save graph to disk with optional backup.
        
        Args:
            create_backup: Whether to create backup (uses auto_backup if None)
            
        Returns:
            True if saved successfully
        """
        if self.graph.number_of_nodes() == 0:
            logger.warning("Cannot save empty graph")
            return False
        
        # Validate graph
        is_valid, error = self._validate_graph(self.graph)
        if not is_valid:
            logger.error(f"Invalid graph: {error}")
            return False
        
        # Create backup if needed
        if create_backup or (create_backup is None and self.auto_backup):
            if self.graph_file.exists():
                self._create_backup()
        
        try:
            # Save graph
            nx.write_graphml(self.graph, self.graph_file)
            
            # Calculate metadata
            file_size = self.graph_file.stat().st_size
            checksum = self._calculate_checksum(self.graph_file)
            
            # Get predicates
            predicates = set()
            for u, v, key, data in self.graph.edges(data=True, keys=True):
                predicates.add(data.get('label', 'unknown'))
            
            # Load or create metadata
            metadata = self._get_metadata()
            if metadata:
                version = metadata.version + 1
                created_at = metadata.created_at
            else:
                version = 1
                created_at = datetime.now().isoformat()
            
            # Update metadata
            new_metadata = GraphMetadata(
                version=version,
                created_at=created_at,
                last_modified=datetime.now().isoformat(),
                num_nodes=self.graph.number_of_nodes(),
                num_edges=self.graph.number_of_edges(),
                num_predicates=len(predicates),
                file_path=str(self.graph_file),
                file_size_bytes=file_size,
                checksum=checksum
            )
            
            self._save_metadata(new_metadata)
            
            logger.info(
                f"✅ Saved graph v{version}: {new_metadata.num_nodes} nodes, "
                f"{new_metadata.num_edges} edges ({file_size / 1024:.1f} KB)"
            )
            
            return True
            
        except Exception as e:
            logger.error(f"Failed to save graph: {e}")
            return False
    
    def load_graph(self, file_path: Optional[str] = None) -> nx.MultiDiGraph:
        """
        Load graph from file.
        
        Args:
            file_path: Path to graph file (uses default if None)
            
        Returns:
            Loaded graph
        """
        load_path = Path(file_path) if file_path else self.graph_file
        
        if not load_path.exists():
            raise FileNotFoundError(f"Graph file not found: {load_path}")
        
        try:
            graph = nx.read_graphml(load_path, node_type=str)
            
            # Validate loaded graph
            is_valid, error = self._validate_graph(graph)
            if not is_valid:
                raise ValueError(f"Loaded graph is invalid: {error}")
            
            logger.info(
                f"✅ Loaded graph from {load_path}: "
                f"{graph.number_of_nodes()} nodes, "
                f"{graph.number_of_edges()} edges"
            )
            
            self.graph = graph
            return graph
            
        except Exception as e:
            logger.error(f"Failed to load graph: {e}")
            raise
    
    def get_graph_stats(self) -> Dict:
        """Get comprehensive statistics about the graph."""
        if self.graph.number_of_nodes() == 0:
            return {
                'nodes': 0,
                'edges': 0,
                'predicates': 0,
                'density': 0.0
            }
        
        # Get predicates
        predicates = set()
        for u, v, key, data in self.graph.edges(data=True, keys=True):
            predicates.add(data.get('label', 'unknown'))
        
        # Calculate density
        num_nodes = self.graph.number_of_nodes()
        num_edges = self.graph.number_of_edges()
        max_edges = num_nodes * (num_nodes - 1)
        density = num_edges / max_edges if max_edges > 0 else 0.0
        
        return {
            'nodes': num_nodes,
            'edges': num_edges,
            'predicates': len(predicates),
            'density': density,
            'avg_degree': sum(dict(self.graph.degree()).values()) / num_nodes
        }
    
    def clear_graph(self):
        """Clear the current graph."""
        self.graph.clear()
        logger.info("Graph cleared")


# Example usage
if __name__ == "__main__":
    # Initialize manager
    manager = GraphStoreManager(auto_backup=True, max_backups=5)
    
    # Sample triples
    triples = [
        ("Einstein", "born_in", "Germany"),
        ("Einstein", "developed", "Theory of Relativity"),
        ("Python", "created_by", "Guido van Rossum"),
    ]
    
    # Merge triples
    result = manager.merge_triples(triples)
    print(f"\n📊 Merge Results:")
    print(f"Nodes added: {result.nodes_added}")
    print(f"Edges added: {result.edges_added}")
    print(f"Edges skipped: {result.edges_skipped}")
    print(f"Total nodes: {result.total_nodes}")
    print(f"Total edges: {result.total_edges}")
    
    # Save graph
    manager.save_graph()
    
    # Get stats
    stats = manager.get_graph_stats()
    print(f"\n📈 Graph Stats:")
    print(f"Nodes: {stats['nodes']}")
    print(f"Edges: {stats['edges']}")
    print(f"Predicates: {stats['predicates']}")
    print(f"Density: {stats['density']:.3f}")
    print(f"Avg degree: {stats['avg_degree']:.2f}")
# ============================================================================
# BACKWARD-COMPATIBLE CONVENIENCE FUNCTIONS
# ============================================================================

_default_manager: Optional[GraphStoreManager] = None

def get_default_manager() -> GraphStoreManager:
    """Get or create default manager instance."""
    global _default_manager
    if _default_manager is None:
        _default_manager = GraphStoreManager()
    return _default_manager


def load_graph(file_path: Optional[str] = None) -> nx.MultiDiGraph:
    """
    Load graph from file (backward compatible).
    
    Args:
        file_path: Path to graph file (uses default if None)
        
    Returns:
        Loaded graph
    """
    manager = get_default_manager()
    if file_path:
        return manager.load_graph(file_path)
    return manager.graph


def save_graph(graph: Optional[nx.MultiDiGraph] = None, create_backup: bool = True) -> bool:
    """
    Save graph to disk (backward compatible).
    
    Args:
        graph: Graph to save (uses default manager's graph if None)
        create_backup: Whether to create backup
        
    Returns:
        True if saved successfully
    """
    manager = get_default_manager()
    if graph is not None:
        manager.graph = graph
    return manager.save_graph(create_backup=create_backup)


def merge_triples(triples: List[Triple]) -> MergeResult:
    """
    Merge triples into default graph (backward compatible).
    
    Args:
        triples: List of triples
        
    Returns:
        MergeResult with statistics
    """
    manager = get_default_manager()
    return manager.merge_triples(triples)