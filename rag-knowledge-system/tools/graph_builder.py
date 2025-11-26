# tools/graph_builder.py
"""
Production-grade knowledge graph builder with multiple backend support.
Supports NetworkX (in-memory) and Neo4j (persistent graph database).
"""
import os
import logging
from typing import List, Tuple, Optional, Dict, Set
from dataclasses import dataclass
from pathlib import Path
from datetime import datetime

import networkx as nx
import matplotlib.pyplot as plt
from matplotlib.figure import Figure

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Type alias
Triple = Tuple[str, str, str]

# Constants
DEFAULT_GRAPH_DIR = "data/graph"
MAX_VISUALIZATION_NODES = 100  # Don't visualize huge graphs
DEFAULT_FIGSIZE = (14, 10)


@dataclass
class GraphStats:
    """Statistics about the knowledge graph"""
    num_nodes: int
    num_edges: int
    num_unique_predicates: int
    most_connected_nodes: List[Tuple[str, int]]
    predicates: Set[str]
    created_at: str = None
    
    def __post_init__(self):
        if self.created_at is None:
            self.created_at = datetime.now().isoformat()


class KnowledgeGraphBuilder:
    """
    Production-grade knowledge graph builder with validation and analytics.
    
    Features:
    - Triple validation
    - Duplicate detection
    - Graph statistics
    - Multiple export formats
    - Smart visualization
    - Comprehensive error handling
    """
    
    def __init__(
        self,
        graph_dir: str = DEFAULT_GRAPH_DIR,
        allow_self_loops: bool = False,
        allow_duplicates: bool = False
    ):
        """
        Initialize the graph builder.
        
        Args:
            graph_dir: Directory for storing graph files
            allow_self_loops: Whether to allow edges from node to itself
            allow_duplicates: Whether to allow duplicate triples
        """
        self.graph_dir = Path(graph_dir)
        self.graph_dir.mkdir(parents=True, exist_ok=True)
        
        self.allow_self_loops = allow_self_loops
        self.allow_duplicates = allow_duplicates
        
        # Initialize empty graph
        self.graph = nx.MultiDiGraph()
        
        # Track statistics
        self._triples_added = 0
        self._triples_rejected = 0
        self._rejection_reasons: Dict[str, int] = {}
        
        logger.info(f"KnowledgeGraphBuilder initialized: {self.graph_dir}")
    
    def _validate_triple(self, triple: Triple) -> Tuple[bool, Optional[str]]:
        """
        Validate a single triple before adding to graph.
        
        Args:
            triple: Tuple of (subject, predicate, object)
            
        Returns:
            Tuple of (is_valid, error_message)
        """
        if len(triple) != 3:
            return False, f"Triple must have 3 elements, got {len(triple)}"
        
        subject, predicate, obj = triple
        
        # Check for empty strings
        if not all([str(subject).strip(), str(predicate).strip(), str(obj).strip()]):
            return False, "Triple contains empty elements"
        
        # Check for self-loops
        if not self.allow_self_loops and subject == obj:
            return False, f"Self-loop not allowed: {subject} -> {subject}"
        
        # Check for duplicate (if not allowed)
        if not self.allow_duplicates:
            if self.graph.has_edge(subject, obj):
                # Check if same predicate exists BETWEEN THESE TWO NODES
                edge_data = self.graph.get_edge_data(subject, obj)
                if edge_data:
                    for edge_key, attributes in edge_data.items():
                        if attributes.get('label') == predicate:
                            return False, f"Duplicate triple: ({subject}, {predicate}, {obj})"
        
        # Validate predicate format
        if not str(predicate).replace('_', '').replace('-', '').isalnum():
            return False, f"Invalid predicate format: {predicate}"
        
        return True, None
    
    def add_triple(self, subject: str, predicate: str, obj: str) -> bool:
        """
        Add a single triple to the graph with validation.
        
        Args:
            subject: Source node
            predicate: Relationship type
            obj: Target node
            
        Returns:
            True if added successfully, False otherwise
        """
        triple = (subject, predicate, obj)
        
        # Validate
        is_valid, error = self._validate_triple(triple)
        
        if not is_valid:
            self._triples_rejected += 1
            self._rejection_reasons[error] = self._rejection_reasons.get(error, 0) + 1
            logger.debug(f"Rejected triple: {error}")
            return False
        
        # Add nodes (if they don't exist)
        if subject not in self.graph:
            self.graph.add_node(subject, node_type="entity", added_at=datetime.now().isoformat())
        
        if obj not in self.graph:
            self.graph.add_node(obj, node_type="entity", added_at=datetime.now().isoformat())
        
        # Add edge with metadata
        self.graph.add_edge(
            subject,
            obj,
            label=predicate,
            predicate=predicate,
            weight=1.0,
            added_at=datetime.now().isoformat()
        )
        
        self._triples_added += 1
        return True
    
    def build_from_triples(self, triples: List[Triple]) -> GraphStats:
        """
        Build knowledge graph from list of triples.
        
        Args:
            triples: List of (subject, predicate, object) tuples
            
        Returns:
            GraphStats object with statistics
        """
        if not triples:
            logger.warning("No triples provided")
            return self.get_stats()
        
        logger.info(f"Building graph from {len(triples)} triples...")
        
        initial_count = self._triples_added
        
        for triple in triples:
            self.add_triple(*triple)
        
        added = self._triples_added - initial_count
        
        logger.info(f"✅ Added {added}/{len(triples)} triples")
        
        if self._triples_rejected > 0:
            logger.warning(f"⚠️ Rejected {self._triples_rejected} triples:")
            for reason, count in self._rejection_reasons.items():
                logger.warning(f"  - {reason}: {count}")
        
        return self.get_stats()
    
    def get_stats(self) -> GraphStats:
        """Get comprehensive statistics about the graph."""
        if self.graph.number_of_nodes() == 0:
            return GraphStats(
                num_nodes=0,
                num_edges=0,
                num_unique_predicates=0,
                most_connected_nodes=[],
                predicates=set()
            )
        
        # Get predicates
        predicates = set()
        for u, v, key, data in self.graph.edges(data=True, keys=True):
            predicates.add(data.get('label', 'unknown'))
        
        # Get most connected nodes (by degree)
        degrees = dict(self.graph.degree())
        most_connected = sorted(degrees.items(), key=lambda x: x[1], reverse=True)[:10]
        
        return GraphStats(
            num_nodes=self.graph.number_of_nodes(),
            num_edges=self.graph.number_of_edges(),
            num_unique_predicates=len(predicates),
            most_connected_nodes=most_connected,
            predicates=predicates
        )
    
    def visualize(
        self,
        output_path: Optional[str] = None,
        figsize: Tuple[int, int] = DEFAULT_FIGSIZE,
        show: bool = True
    ) -> Optional[Figure]:
        """
        Visualize the knowledge graph.
        
        Args:
            output_path: Path to save figure (optional)
            figsize: Figure size
            show: Whether to display the plot
            
        Returns:
            matplotlib Figure object
        """
        if self.graph.number_of_nodes() == 0:
            logger.warning("Cannot visualize empty graph")
            return None
        
        if self.graph.number_of_nodes() > MAX_VISUALIZATION_NODES:
            logger.warning(
                f"Graph has {self.graph.number_of_nodes()} nodes "
                f"(max {MAX_VISUALIZATION_NODES} for visualization). "
                f"Showing top nodes only."
            )
            # Create subgraph with most connected nodes
            degrees = dict(self.graph.degree())
            top_nodes = sorted(degrees.items(), key=lambda x: x[1], reverse=True)
            top_nodes = [node for node, _ in top_nodes[:MAX_VISUALIZATION_NODES]]
            subgraph = self.graph.subgraph(top_nodes)
        else:
            subgraph = self.graph
        
        # Create figure
        fig = plt.figure(figsize=figsize)
        
        # Layout
        try:
            pos = nx.spring_layout(subgraph, k=1.5, iterations=50, seed=42)
        except Exception as e:
            logger.warning(f"Spring layout failed: {e}, using circular layout")
            pos = nx.circular_layout(subgraph)
        
        # Draw nodes
        nx.draw_networkx_nodes(
            subgraph, pos,
            node_color='lightblue',
            node_size=2000,
            alpha=0.9,
            edgecolors='navy',
            linewidths=2
        )
        
        # Draw edges
        nx.draw_networkx_edges(
            subgraph, pos,
            edge_color='gray',
            arrows=True,
            arrowsize=20,
            arrowstyle='->',
            width=2,
            alpha=0.6,
            connectionstyle='arc3,rad=0.1'  # Curved edges
        )
        
        # Draw labels
        nx.draw_networkx_labels(
            subgraph, pos,
            font_size=10,
            font_weight='bold',
            font_color='darkblue'
        )
        
        # Draw edge labels (predicates)
        edge_labels = {}
        for u, v, data in subgraph.edges(data=True):
            label = data.get('label', '')
            key = (u, v)
            if key in edge_labels:
                edge_labels[key] += f", {label}"
            else:
                edge_labels[key] = label
        
        nx.draw_networkx_edge_labels(
            subgraph, pos,
            edge_labels=edge_labels,
            font_size=8,
            font_color='green',
            bbox=dict(boxstyle='round,pad=0.3', facecolor='white', alpha=0.7)
        )
        
        plt.title(
            f"Knowledge Graph\n{subgraph.number_of_nodes()} nodes, "
            f"{subgraph.number_of_edges()} edges",
            fontsize=16,
            fontweight='bold'
        )
        plt.axis('off')
        plt.tight_layout()
        
        # Save if path provided
        if output_path:
            plt.savefig(output_path, dpi=300, bbox_inches='tight')
            logger.info(f"✅ Saved visualization to {output_path}")
        
        # Show if requested
        if show:
            plt.show()
        
        return fig
    
    def save_graphml(self, filename: str = "knowledge_graph.graphml") -> str:
        """
        Save graph as GraphML format.
        
        Args:
            filename: Name of output file
            
        Returns:
            Path to saved file
        """
        if self.graph.number_of_nodes() == 0:
            logger.warning("Cannot save empty graph")
            return ""
        
        output_path = self.graph_dir / filename
        
        try:
            nx.write_graphml(self.graph, output_path)
            logger.info(f"✅ Saved graph to {output_path}")
            return str(output_path)
        except Exception as e:
            logger.error(f"Failed to save graph: {e}")
            return ""
    
    def load_graphml(self, filename: str = "knowledge_graph.graphml") -> bool:
        """
        Load graph from GraphML file.
        
        Args:
            filename: Name of file to load
            
        Returns:
            True if loaded successfully
        """
        input_path = self.graph_dir / filename
        
        if not input_path.exists():
            logger.error(f"File not found: {input_path}")
            return False
        
        try:
            self.graph = nx.read_graphml(input_path, node_type=str)
            logger.info(
                f"✅ Loaded graph from {input_path}: "
                f"{self.graph.number_of_nodes()} nodes, "
                f"{self.graph.number_of_edges()} edges"
            )
            return True
        except Exception as e:
            logger.error(f"Failed to load graph: {e}")
            return False
    
    def export_to_dict(self) -> Dict:
        """Export graph as dictionary for JSON serialization."""
        return {
            'nodes': [
                {
                    'id': node,
                    'attributes': dict(self.graph.nodes[node])
                }
                for node in self.graph.nodes()
            ],
            'edges': [
                {
                    'source': u,
                    'target': v,
                    'predicate': data.get('label', 'unknown'),
                    'attributes': dict(data)
                }
                for u, v, key, data in self.graph.edges(data=True, keys=True)
            ],
            'stats': {
                'num_nodes': self.graph.number_of_nodes(),
                'num_edges': self.graph.number_of_edges()
            }
        }
    
    def clear(self):
        """Clear the current graph."""
        self.graph.clear()
        self._triples_added = 0
        self._triples_rejected = 0
        self._rejection_reasons.clear()
        logger.info("Graph cleared")


# Example usage
if __name__ == "__main__":
    # Sample triples
    triples = [
        ("Albert Einstein", "born_in", "Germany"),
        ("Albert Einstein", "developed", "Theory of Relativity"),
        ("Theory of Relativity", "is_a", "Physics Theory"),
        ("Germany", "located_in", "Europe"),
        ("Python", "created_by", "Guido van Rossum"),
        ("Python", "is_a", "Programming Language"),
    ]
    
    # Build graph
    builder = KnowledgeGraphBuilder(allow_duplicates=False)
    stats = builder.build_from_triples(triples)
    
    # Print statistics
    print("\n📊 Graph Statistics:")
    print(f"Nodes: {stats.num_nodes}")
    print(f"Edges: {stats.num_edges}")
    print(f"Unique predicates: {stats.num_unique_predicates}")
    print(f"Predicates: {stats.predicates}")
    print(f"\nMost connected nodes:")
    for node, degree in stats.most_connected_nodes[:5]:
        print(f"  {node}: {degree} connections")
    
    # Save graph
    path = builder.save_graphml()
    print(f"\n✅ Saved to: {path}")
    
    # Visualize
    builder.visualize(output_path="graph_visualization.png", show=False)
    
    # Export to dict
    graph_dict = builder.export_to_dict()
    print(f"\n📦 Exported graph with {len(graph_dict['nodes'])} nodes")