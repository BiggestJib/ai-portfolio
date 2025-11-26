# tools/graph_visualizer.py
"""
Production-grade interactive graph visualization for Streamlit.
Supports NetworkX graphs with PyVis rendering and advanced customization.
"""
import os
import tempfile
import logging
from typing import Optional, Dict, List, Tuple
from dataclasses import dataclass
from pathlib import Path

import streamlit as st
import networkx as nx
from pyvis.network import Network

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Constants
MAX_NODES_FOR_FULL_RENDER = 500
MAX_NODES_FOR_LABELS = 100
DEFAULT_HEIGHT = "600px"
DEFAULT_WIDTH = "100%"


@dataclass
class VisualizationConfig:
    """Configuration for graph visualization"""
    height: str = DEFAULT_HEIGHT
    width: str = DEFAULT_WIDTH
    node_size: int = 25
    edge_width: int = 2
    node_color: str = "#97C2FC"
    edge_color: str = "#848484"
    font_size: int = 14
    show_buttons: bool = True
    physics_enabled: bool = True
    hierarchical: bool = False


class GraphVisualizer:
    """
    Production-grade graph visualizer with PyVis.
    
    Features:
    - Automatic layout optimization
    - Smart labeling (hide labels for large graphs)
    - Node size based on degree centrality
    - Edge thickness based on weight
    - Interactive legend
    - Performance optimization
    - Error handling
    """
    
    def __init__(self, config: Optional[VisualizationConfig] = None):
        """
        Initialize the visualizer.
        
        Args:
            config: Visualization configuration (uses defaults if None)
        """
        self.config = config or VisualizationConfig()
        logger.info("GraphVisualizer initialized")
    
    def _validate_graph(self, graph: nx.Graph) -> Tuple[bool, Optional[str]]:
        """
        Validate graph before visualization.
        
        Args:
            graph: NetworkX graph
            
        Returns:
            Tuple of (is_valid, error_message)
        """
        if graph is None:
            return False, "Graph is None"
        
        if not isinstance(graph, (nx.Graph, nx.DiGraph, nx.MultiDiGraph)):
            return False, f"Invalid graph type: {type(graph)}"
        
        if graph.number_of_nodes() == 0:
            return False, "Graph has no nodes"
        
        if graph.number_of_nodes() > MAX_NODES_FOR_FULL_RENDER:
            return False, (
                f"Graph too large ({graph.number_of_nodes()} nodes, "
                f"max {MAX_NODES_FOR_FULL_RENDER})"
            )
        
        return True, None
    
    def _calculate_node_sizes(self, graph: nx.Graph) -> Dict[str, int]:
        """
        Calculate node sizes based on degree centrality.
        
        Args:
            graph: NetworkX graph
            
        Returns:
            Dictionary mapping node IDs to sizes
        """
        if graph.number_of_nodes() == 0:
            return {}
        
        # Calculate degree centrality
        centrality = nx.degree_centrality(graph)
        
        # Scale to reasonable sizes (10-50)
        min_size = 15
        max_size = 50
        
        if len(centrality) > 0:
            min_cent = min(centrality.values())
            max_cent = max(centrality.values())
            
            if max_cent > min_cent:
                sizes = {
                    node: min_size + (cent - min_cent) / (max_cent - min_cent) * (max_size - min_size)
                    for node, cent in centrality.items()
                }
            else:
                sizes = {node: (min_size + max_size) / 2 for node in centrality}
        else:
            sizes = {node: self.config.node_size for node in graph.nodes()}
        
        return sizes
    
    def _get_edge_weights(self, graph: nx.Graph) -> Dict[Tuple, float]:
        """
        Extract edge weights from graph.
        
        Args:
            graph: NetworkX graph
            
        Returns:
            Dictionary mapping edge tuples to weights
        """
        weights = {}
        
        for u, v, key, data in graph.edges(data=True, keys=True):
            weight = data.get('weight', 1.0)
            weights[(u, v)] = weight
        
        return weights
    
    def _create_network(
        self,
        graph: nx.Graph,
        show_labels: bool = True
    ) -> Network:
        """
        Create PyVis Network from NetworkX graph.
        
        Args:
            graph: NetworkX graph
            show_labels: Whether to show node labels
            
        Returns:
            PyVis Network object
        """
        # Initialize PyVis network
        net = Network(
            height=self.config.height,
            width=self.config.width,
            directed=isinstance(graph, (nx.DiGraph, nx.MultiDiGraph)),
            notebook=False,
            bgcolor="#ffffff",
            font_color="#000000"
        )
        
        # Calculate node sizes
        node_sizes = self._calculate_node_sizes(graph)
        
        # Get edge weights
        edge_weights = self._get_edge_weights(graph)
        
        # Add nodes with styling
        for node in graph.nodes():
            label = str(node) if show_labels else ""
            size = node_sizes.get(node, self.config.node_size)
            
            net.add_node(
                str(node),
                label=label,
                title=str(node),  # Tooltip
                size=size,
                color=self.config.node_color,
                font={'size': self.config.font_size}
            )
        
        # Add edges with styling
        for u, v, key, data in graph.edges(data=True, keys=True):
            weight = edge_weights.get((u, v), 1.0)
            predicate = data.get('label', '')
            
            # Scale edge width based on weight
            edge_width = self.config.edge_width * weight
            
            net.add_edge(
                str(u),
                str(v),
                title=predicate,  # Tooltip
                label=predicate if show_labels else "",
                width=edge_width,
                color=self.config.edge_color,
                arrows='to' if isinstance(graph, (nx.DiGraph, nx.MultiDiGraph)) else None
            )
        
        # Configure physics
        if self.config.physics_enabled:
            if self.config.hierarchical:
                net.set_options("""
                {
                    "physics": {
                        "hierarchicalRepulsion": {
                            "centralGravity": 0.0,
                            "springLength": 200,
                            "springConstant": 0.01,
                            "nodeDistance": 150,
                            "damping": 0.09
                        },
                        "solver": "hierarchicalRepulsion"
                    },
                    "layout": {
                        "hierarchical": {
                            "enabled": true,
                            "direction": "UD",
                            "sortMethod": "directed"
                        }
                    }
                }
                """)
            else:
                net.repulsion(
                    node_distance=200,
                    central_gravity=0.33,
                    spring_length=200,
                    spring_strength=0.05,
                    damping=0.09
                )
        else:
            net.toggle_physics(False)
        
        # Show buttons for interaction
        if self.config.show_buttons:
            net.show_buttons(filter_=['physics'])
        
        return net
    
    def visualize(
        self,
        graph: nx.Graph,
        container: Optional[st.delta_generator.DeltaGenerator] = None
    ) -> bool:
        """
        Visualize graph in Streamlit.
        
        Args:
            graph: NetworkX graph to visualize
            container: Streamlit container (uses st if None)
            
        Returns:
            True if visualization succeeded
        """
        # Use default streamlit if no container provided
        if container is None:
            container = st
        
        # Validate graph
        is_valid, error = self._validate_graph(graph)
        
        if not is_valid:
            container.error(f"❌ Cannot visualize graph: {error}")
            
            # Suggest solutions for large graphs
            if "too large" in error.lower():
                container.info(
                    "💡 **Tip:** For large graphs, try:\n"
                    "- Filtering to show only important nodes\n"
                    "- Using a subgraph of most connected nodes\n"
                    "- Exporting to Gephi or Neo4j Browser"
                )
            
            return False
        
        try:
            # Determine if we should show labels
            show_labels = graph.number_of_nodes() <= MAX_NODES_FOR_LABELS
            
            if not show_labels:
                container.info(
                    f"ℹ️ Graph has {graph.number_of_nodes()} nodes. "
                    "Labels hidden for performance. Hover over nodes to see names."
                )
            
            # Create network
            logger.info(f"Creating visualization for {graph.number_of_nodes()} nodes...")
            net = self._create_network(graph, show_labels=show_labels)
            
            # Save to temporary file
            with tempfile.NamedTemporaryFile(
                mode='w',
                suffix='.html',
                delete=False,
                encoding='utf-8'
            ) as tmp_file:
                tmp_path = tmp_file.name
                net.save_graph(tmp_path)
            
            # Read and display
            with open(tmp_path, 'r', encoding='utf-8') as f:
                html_content = f.read()
            
            # Extract height value for component
            height_value = int(self.config.height.replace('px', ''))
            
            # Display in Streamlit
            container.components.v1.html(
                html_content,
                height=height_value,
                scrolling=False
            )
            
            # Cleanup
            try:
                os.unlink(tmp_path)
            except Exception as e:
                logger.warning(f"Failed to delete temp file {tmp_path}: {e}")
            
            logger.info("✅ Visualization rendered successfully")
            
            # Show graph statistics
            with container.expander("📊 Graph Statistics"):
                col1, col2, col3, col4 = st.columns(4)
                col1.metric("Nodes", graph.number_of_nodes())
                col2.metric("Edges", graph.number_of_edges())
                
                if graph.number_of_nodes() > 0:
                    avg_degree = sum(dict(graph.degree()).values()) / graph.number_of_nodes()
                    col3.metric("Avg Degree", f"{avg_degree:.2f}")
                    
                    # Get predicates
                    predicates = set()
                    for u, v, key, data in graph.edges(data=True, keys=True):
                        predicates.add(data.get('label', 'unknown'))
                    col4.metric("Predicates", len(predicates))
            
            return True
            
        except Exception as e:
            logger.error(f"Visualization failed: {e}")
            container.error(f"❌ Visualization error: {str(e)}")
            return False
    
    def create_subgraph_visualization(
        self,
        graph: nx.Graph,
        center_node: str,
        depth: int = 2,
        container: Optional[st.delta_generator.DeltaGenerator] = None
    ) -> bool:
        """
        Visualize a subgraph around a center node.
        
        Args:
            graph: Full NetworkX graph
            center_node: Node to center the subgraph on
            depth: How many hops to include
            container: Streamlit container
            
        Returns:
            True if visualization succeeded
        """
        if center_node not in graph:
            if container:
                container.error(f"Node '{center_node}' not found in graph")
            return False
        
        # Get subgraph using BFS
        nodes_to_include = set([center_node])
        
        for _ in range(depth):
            new_nodes = set()
            for node in nodes_to_include:
                new_nodes.update(graph.neighbors(node))
            nodes_to_include.update(new_nodes)
        
        subgraph = graph.subgraph(nodes_to_include).copy()
        
        # Visualize subgraph
        return self.visualize(subgraph, container)


# Convenience function for backward compatibility
def display_graph_pyvis(
    graph: nx.Graph,
    height: str = "600px",
    width: str = "100%"
) -> None:
    """
    Simple wrapper for backward compatibility.
    
    Args:
        graph: NetworkX graph
        height: Display height
        width: Display width
    """
    config = VisualizationConfig(height=height, width=width)
    visualizer = GraphVisualizer(config)
    visualizer.visualize(graph)


# Example usage in Streamlit
if __name__ == "__main__":
    st.title("🕸️ Knowledge Graph Visualizer")
    
    # Create sample graph
    sample_graph = nx.DiGraph()
    sample_graph.add_edges_from([
        ("Einstein", "Germany", {'label': 'born_in'}),
        ("Einstein", "Physics", {'label': 'field_of'}),
        ("Einstein", "Relativity", {'label': 'developed'}),
        ("Relativity", "Physics", {'label': 'part_of'}),
        ("Newton", "England", {'label': 'born_in'}),
        ("Newton", "Physics", {'label': 'field_of'}),
        ("Newton", "Gravity", {'label': 'discovered'}),
    ])
    
    # Visualize
    visualizer = GraphVisualizer(
        config=VisualizationConfig(
            height="700px",
            physics_enabled=True,
            hierarchical=False
        )
    )
    
    visualizer.visualize(sample_graph)