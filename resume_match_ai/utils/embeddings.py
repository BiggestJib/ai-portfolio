from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

# Load once and reuse
embedding_model = SentenceTransformer("all-MiniLM-L6-v2")

def get_embeddings(text: str):
    """
    Converts input text into a dense embedding vector.

    Args:
        text (str): Cleaned text (resume or job description)

    Returns:
        ndarray: Embedding vector (1 x dim)
    """
    return embedding_model.encode([text], convert_to_tensor=False)

def compute_similarity(embedding1, embedding2):
    """
    Computes cosine similarity between two embeddings.

    Returns:
        float: Similarity score between 0 and 1
    """
    score = cosine_similarity(embedding1, embedding2)[0][0]
    return round(score * 100, 2)  # as percentage