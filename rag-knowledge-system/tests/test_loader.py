from tools.document_processor import load_documents, split_documents

docs = load_documents("data/uploads")
chunks = split_documents(docs)
print(chunks[0].page_content)