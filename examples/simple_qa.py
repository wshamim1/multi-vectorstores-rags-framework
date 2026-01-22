"""Example: Simple Q&A without interactive chat.

This script demonstrates a simple one-shot question answering using RAG.
"""
import sys
from pathlib import Path
from typing import List

# Add parent directory to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))

from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

from config import AppConfig
from utils import get_embedding_model, get_llm_model
from vectorstores import create_vector_store
from utils.logger import get_logger

logger = get_logger(__name__)

def answer_question(question: str, vector_store, llm, k: int = 3) -> tuple[str, List[Document]]:
    """Answer a question using RAG.
    
    Args:
        question: The question to answer
        vector_store: Vector store instance
        llm: Language model instance
        k: Number of documents to retrieve
    
    Returns:
        Tuple of (answer, retrieved_documents)
    """
    # Retrieve relevant documents
    logger.info(f"Retrieving {k} relevant documents...")
    docs = vector_store.similarity_search(question, k=k)
    
    if not docs:
        logger.warning("No documents found!")
        return "I couldn't find any relevant information to answer your question.", []
    
    # Format context
    context = "\n\n".join(doc.page_content for doc in docs)
    
    # Create prompt
    template = """You are a helpful assistant that answers questions based on the provided context.
Use the following pieces of context to answer the question at the end.
If you don't know the answer based on the context, just say that you don't know, don't try to make up an answer.
Keep your answer concise and relevant to the question.

Context:
{context}

Question: {question}

Answer:"""
    
    prompt = ChatPromptTemplate.from_template(template)
    
    # Create chain
    chain = prompt | llm | StrOutputParser()
    
    # Generate answer
    logger.info("Generating answer...")
    answer = chain.invoke({"context": context, "question": question})
    
    return answer, docs

def main():
    """Main function for simple Q&A."""
    # Load configuration from environment
    config = AppConfig.from_env()
    
    logger.info("=== Simple RAG Q&A ===")
    logger.info(f"Embedding Provider: {config.embedding.provider}")
    logger.info(f"Vector Store: {config.vector_store.provider}")
    logger.info(f"LLM Provider: {config.embedding.provider}")
    
    # Initialize components
    logger.info("\nInitializing components...")
    embedding = get_embedding_model(config.embedding)
    vector_store = create_vector_store(config.vector_store, embedding)
    llm = get_llm_model(config.embedding)
    
    # Example questions
    questions = [
        "What is the main topic of the document?",
        "Can you summarize the key points?",
        "What are the important details mentioned?",
    ]
    
    # Get question from user or use examples
    print("\n" + "="*60)
    print("Enter your question (or press Enter to use example questions):")
    user_question = input("Question: ").strip()
    
    if user_question:
        questions = [user_question]
    else:
        logger.info("\nUsing example questions...")
    
    # Answer questions
    for i, question in enumerate(questions, 1):
        logger.info(f"\n{'='*60}")
        logger.info(f"Question {i}: {question}")
        logger.info("="*60)
        
        try:
            answer, docs = answer_question(question, vector_store, llm)
            
            logger.info("\n💡 Answer:")
            logger.info("-" * 60)
            print(answer)
            logger.info("-" * 60)
            
            logger.info(f"\n📚 Retrieved {len(docs)} documents:")
            for j, doc in enumerate(docs, 1):
                preview = doc.page_content[:200].replace('\n', ' ')
                logger.info(f"  {j}. {preview}...")
                if doc.metadata:
                    logger.info(f"     Metadata: {doc.metadata}")
        
        except Exception as e:
            logger.error(f"Error answering question: {e}")
            continue
    
    logger.info("\n" + "="*60)
    logger.info("Done! ✓")

if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        logger.info("\nOperation cancelled by user")
        sys.exit(0)
    except Exception as e:
        logger.error(f"Error: {e}", exc_info=True)
        sys.exit(1)