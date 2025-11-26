from tools.graph_builder import (
    build_knowledge_graph, 
    save_graph_to_graphml, 
    load_graph_from_graphml, 
    visualize_graph
)
from tools.graph_extractor import extract_triples_bulk
from tools.document_processor import load_documents, split_documents

docs = load_documents("data/uploads")
chunks = split_documents(docs)
triples = extract_triples_bulk(chunks)

# Build and save graph
graph = build_knowledge_graph(triples)
save_graph_to_graphml(graph)

# Later...
loaded_graph = load_graph_from_graphml()
visualize_graph(loaded_graph)