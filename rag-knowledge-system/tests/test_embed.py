# tests/test_embed.py

import os
import sys

# Set environment variables FIRST
os.environ['TOKENIZERS_PARALLELISM'] = 'false'
os.environ['OMP_NUM_THREADS'] = '1'

# Add error handling for imports
try:
    from tools.document_processor import load_documents, split_documents
    from tools.vector_store import store_embeddings
except ImportError as e:
    print(f"Import error: {e}")
    print("\nTry running:")
    print("pip install --upgrade huggingface-hub transformers langchain-huggingface")
    sys.exit(1)

def main():
    try:
        docs = load_documents("data/uploads")
        print(f"✅ Loaded {len(docs)} pages")
        
        chunks = split_documents(docs)
        print(f"📚 Split into {len(chunks)} chunks")
        
        store_embeddings(chunks)
    except Exception as e:
        print(f"❌ Error: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()