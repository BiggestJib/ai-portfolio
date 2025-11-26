# tools/rag_engine.py
"""
Production-grade RAG engine with multi-context support.
Fully backward compatible with existing code.
"""
import os
import logging
from typing import Dict, List, Any, Optional

from dotenv import load_dotenv

from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import (
    RunnablePassthrough,
    RunnableParallel,
    RunnableLambda
)
from langchain_core.documents import Document
from langchain_openai import ChatOpenAI
from langchain_groq import ChatGroq

# Import your existing modules
# To:
from tools.vector_store import load_vector_store
from tools.logger import log_query
from tools.user_profile import format_profile_context, default_profile

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

load_dotenv()

# Constants
DEFAULT_LLM_PROVIDER = "groq"
DEFAULT_K = 4


# ============================================================================
# BACKWARD-COMPATIBLE FUNCTIONS (Your original interface)
# ============================================================================

def get_llm():
    """
    Initialize LLM based on provider setting (backward compatible).
    Supports: openai, groq
    """
    provider = os.getenv("LLM_PROVIDER", DEFAULT_LLM_PROVIDER)
    
    try:
        if provider == "openai":
            api_key = os.getenv("OPENAI_API_KEY")
            if not api_key:
                raise ValueError("OPENAI_API_KEY not found in environment variables")
            
            logger.info("Using OpenAI for RAG")
            return ChatOpenAI(
                model="gpt-4o-mini",
                temperature=0.3,
                openai_api_key=api_key
            )
        
        elif provider == "groq":
            groq_api_key = os.getenv("GROQ_API_KEY")
            if not groq_api_key:
                raise ValueError("GROQ_API_KEY not found in environment variables")
            
            logger.info("Using Groq for RAG")
            return ChatGroq(
                model="moonshotai/kimi-k2-instruct-0905",
                temperature=0.3,
                groq_api_key=groq_api_key
            )
        
        else:
            raise ValueError(f"Unsupported LLM provider: {provider}")
    
    except Exception as e:
        logger.error(f"Failed to initialize LLM: {e}")
        raise


def format_docs(docs: List[Document]) -> str:
    """
    Format retrieved documents into a single string (backward compatible).
    
    Args:
        docs: List of documents
        
    Returns:
        Formatted string
    """
    if not docs:
        return "No documents found."
    
    return "\n\n".join(doc.page_content for doc in docs)


def merge_contexts(inputs: Dict[str, Any]) -> Dict[str, Any]:
    """
    Merge multiple context sources (backward compatible).
    
    Args:
        inputs: Dictionary with context1, context2, and question
        
    Returns:
        Merged context dictionary
    """
    context1 = inputs.get("context1", "")
    context2 = inputs.get("context2", "")
    
    merged = {
        "context": f"{context1}\n\n{context2}".strip(),
        "question": inputs.get("question", "")
    }
    
    # Include persona if available
    if "persona" in inputs:
        merged["persona"] = inputs["persona"]
    
    return merged


def get_prompt(user_profile: Optional[Dict[str, str]] = None) -> PromptTemplate:
    """
    Get prompt template with optional personalization (backward compatible).
    
    Args:
        user_profile: Optional user profile for personalization
        
    Returns:
        PromptTemplate object
    """
    if user_profile is None:
        user_profile = {}
    
    tone = user_profile.get("tone", "neutral")
    fmt = user_profile.get("format", "default")
    
    style_instructions = ""
    
    # Tone instructions
    if tone == "casual":
        style_instructions += "Use a friendly, approachable tone.\n"
    elif tone == "technical":
        style_instructions += "Use a technical tone suitable for advanced users.\n"
    elif tone == "formal":
        style_instructions += "Use a formal, professional tone.\n"
    
    # Format instructions
    if fmt == "bullets":
        style_instructions += "Present the answer as bullet points.\n"
    elif fmt == "structured":
        style_instructions += "Present the answer in a structured format.\n"
    elif fmt == "narrative":
        style_instructions += "Present the answer as a flowing narrative.\n"
    
    template = f"""You are a helpful assistant. Use the following context to answer the question.

{style_instructions.strip()}

If you don't know the answer, say: "I don't have enough information to answer that."

Context:
{{context}}

Question: {{question}}

Answer:"""
    
    return PromptTemplate.from_template(template)


def run_rag_pipeline(
    query: str,
    k: int = DEFAULT_K,
    context_mode: str = "Public KB",
    user_profile: Optional[Dict[str, str]] = None
) -> Dict[str, Any]:
    """
    Run RAG pipeline using LCEL (backward compatible).
    
    Args:
        query: User question
        k: Number of documents to retrieve
        context_mode: "Public KB", "Personal Only", or "Hybrid"
        user_profile: Optional user profile for personalization
        
    Returns:
        Dictionary containing answer and source documents
    """
    try:
        logger.info(f"🔍 Query: {query}")
        logger.info(f"Context mode: {context_mode}")
        
        # Get user profile (use default if not provided)
        if user_profile is None:
            user_profile = default_profile()
        
        # Initialize retriever based on context mode
        if context_mode == "Personal Only":
            vectorstore = load_vector_store("user_private_knowledge")
            retriever = vectorstore.as_retriever(
                search_type="similarity",
                search_kwargs={"k": k}
            )
            
        elif context_mode == "Hybrid":
            # Load both public and personal knowledge bases
            try:
                public = load_vector_store("rag_knowledge").as_retriever(
                    search_kwargs={"k": k}
                )
                personal = load_vector_store("user_private_knowledge").as_retriever(
                    search_kwargs={"k": k}
                )
                
                # Create parallel retriever
                retriever = RunnableParallel(
                    context1=public | RunnableLambda(format_docs),
                    context2=personal | RunnableLambda(format_docs),
                    question=RunnablePassthrough()
                ) | RunnableLambda(merge_contexts)
                
            except Exception as e:
                logger.warning(f"Hybrid mode failed, falling back to public: {e}")
                vectorstore = load_vector_store("rag_knowledge")
                retriever = vectorstore.as_retriever(
                    search_type="similarity",
                    search_kwargs={"k": k}
                )
        
        else:  # Default: Public KB
            vectorstore = load_vector_store("rag_knowledge")
            
            # Apply user preferences if available
            search_kwargs = {"k": k}
            if user_profile and "preferred_files" in user_profile:
                preferred = user_profile["preferred_files"]
                if preferred:
                    search_kwargs["filter"] = {
                        "file": {"$in": preferred}
                    }
            
            retriever = vectorstore.as_retriever(
                search_type="similarity",
                search_kwargs=search_kwargs
            )
        
        # Initialize LLM
        llm = get_llm()
        
        # Get prompt with personalization
        prompt = get_prompt(user_profile=user_profile)
        
        # Format persona context
        persona_context = format_profile_context(user_profile)
        
        # Build LCEL chain
        if context_mode == "Hybrid":
            # For hybrid, context already merged
            chain = retriever | prompt | llm | StrOutputParser()
            answer = chain.invoke(query)
            
            # Get sources from both retrievers
            try:
                public_docs = load_vector_store("rag_knowledge").similarity_search(query, k=k)
                personal_docs = load_vector_store("user_private_knowledge").similarity_search(query, k=k)
                sources = public_docs + personal_docs
            except:
                sources = []
        
        else:
            # Standard single-source retrieval
            chain = (
                RunnableParallel(
                    context=retriever | RunnableLambda(format_docs),
                    question=RunnablePassthrough()
                )
                | prompt
                | llm
                | StrOutputParser()
            )
            
            answer = chain.invoke(query)
            
            # Get source documents
            sources = retriever.invoke(query)
            if isinstance(sources, str):  # If already formatted
                sources = []
        
        # Log query
        try:
            log_query(query, answer, len(sources), sources)
        except Exception as e:
            logger.warning(f"Failed to log query: {e}")
        
        logger.info(f"✅ Generated answer using {len(sources)} source documents")
        
        # Format sources
        formatted_sources = []
        for doc in sources:
            if isinstance(doc, Document):
                metadata = doc.metadata
                formatted_sources.append({
                    "filename": metadata.get("filename") or metadata.get("source", "Unknown"),
                    "page_number": metadata.get("page_number") or metadata.get("page", "N/A"),
                    "snippet": doc.page_content[:200] + "..."
                })
        
        return {
            "answer": answer,
            "sources": formatted_sources,
            "num_sources": len(formatted_sources)
        }
    
    except Exception as e:
        logger.error(f"❌ Error in RAG pipeline: {e}")
        raise


def multi_doc_chain(
    query: str,
    k: int = DEFAULT_K,
    user_profile: Optional[Dict[str, str]] = None
) -> Dict[str, Any]:
    """
    Advanced RAG with multi-document summarization (backward compatible).
    
    Steps:
        1. Retrieve documents
        2. Summarize each chunk individually
        3. Combine summaries
        4. Run final QA prompt
    
    Args:
        query: User question
        k: Number of documents to retrieve
        user_profile: Optional user profile
        
    Returns:
        Dictionary with answer, sources, and summary
    """
    try:
        logger.info(f"🔍 Running multi-doc chain for: {query}")
        
        # Get user profile
        if user_profile is None:
            user_profile = default_profile()
        
        # Load vector store and retrieve
        vectorstore = load_vector_store()
        retriever = vectorstore.as_retriever(
            search_type="similarity",
            search_kwargs={"k": k}
        )
        
        llm = get_llm()
        
        # 1. Retrieve documents
        source_docs: List[Document] = retriever.invoke(query)
        logger.info(f"📄 Retrieved {len(source_docs)} documents")
        
        if not source_docs:
            return {
                "answer": "No relevant documents found.",
                "sources": [],
                "num_sources": 0,
                "summarized_context": ""
            }
        
        # 2. Define chunk summarizer
        chunk_summarizer_prompt = PromptTemplate.from_template(
            "Summarize the following document concisely:\n\n{doc_content}"
        )
        
        # 3. LCEL chain to summarize each doc
        summarize_chain = (
            {"doc_content": lambda doc: doc.page_content}
            | chunk_summarizer_prompt
            | llm
            | StrOutputParser()
        )
        
        # 4. Run summarizer on each doc
        summarizer = RunnableLambda(
            lambda docs: [summarize_chain.invoke(doc) for doc in docs]
        )
        summaries: List[str] = summarizer.invoke(source_docs)
        full_summary = "\n\n".join(summaries)
        
        logger.info(f"🧠 Combined summary length: {len(full_summary)} characters")
        
        # 5. QA prompt using summary
        qa_prompt = get_prompt(user_profile=user_profile)
        
        qa_chain = (
            RunnableParallel(
                context=lambda _: full_summary,
                question=RunnablePassthrough()
            )
            | qa_prompt
            | llm
            | StrOutputParser()
        )
        
        # 6. Final answer
        final_answer = qa_chain.invoke(query)
        
        # Log query
        try:
            log_query(query, final_answer, len(source_docs), source_docs)
        except Exception as e:
            logger.warning(f"Failed to log query: {e}")
        
        # Format sources
        formatted_sources = []
        for doc in source_docs:
            metadata = doc.metadata
            formatted_sources.append({
                "filename": metadata.get("filename") or metadata.get("source", "Unknown"),
                "page_number": metadata.get("page_number") or metadata.get("page", "N/A"),
                "snippet": doc.page_content[:200] + "..."
            })
        
        return {
            "answer": final_answer,
            "sources": formatted_sources,
            "num_sources": len(formatted_sources),
            "summarized_context": full_summary
        }
    
    except Exception as e:
        logger.error(f"❌ Error in multi_doc_chain: {e}")
        raise


# ============================================================================
# EXAMPLE USAGE
# ============================================================================

if __name__ == "__main__":
    # Test basic RAG
    print("\n=== Test 1: Basic RAG ===")
    try:
        result = run_rag_pipeline(
            query="What is machine learning?",
            k=3
        )
        print(f"Answer: {result['answer'][:200]}...")
        print(f"Sources: {result['num_sources']}")
    except Exception as e:
        print(f"Error: {e}")
    
    # Test with user profile
    print("\n=== Test 2: With User Profile ===")
    custom_profile = {
        "name": "Alice",
        "role": "Expert",
        "tone": "technical",
        "format": "bullets",
        "domain": "AI"
    }
    
    try:
        result = run_rag_pipeline(
            query="Explain neural networks",
            k=3,
            user_profile=custom_profile
        )
        print(f"Answer: {result['answer'][:200]}...")
    except Exception as e:
        print(f"Error: {e}")
    
    # Test multi-doc chain
    print("\n=== Test 3: Multi-Doc Chain ===")
    try:
        result = multi_doc_chain(
            query="What are the key concepts?",
            k=3
        )
        print(f"Answer: {result['answer'][:200]}...")
        print(f"Summary length: {len(result.get('summarized_context', ''))} chars")
    except Exception as e:
        print(f"Error: {e}")