from tools.document_processor import load_documents, split_documents
from tools.graph_extractor import extract_triples_bulk

docs = load_documents("data/uploads")
chunks = split_documents(docs)
triples = extract_triples_bulk(chunks)

for t in triples:
    print(t)