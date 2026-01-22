"""Example: Q&A Chat with RAG.

This script demonstrates how to use RAG for question-answering with context
from retrieved documents. It supports both OpenAI and Ollama models.
"""
import sys
from pathlib import Path
from typing import List

# Add parent directory to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))

from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough

from config import AppConfig
from utils import get_embedding_model, get_llm_model
from vectorstores import create_vector_store
from utils.logger import get_logger

logger = get_logger(__name__)

def format_docs(docs: List[Document]) -> str:
    """Format documents into a single string for context.
    
    Args:
        docs: List of retrieved documents
    
    Returns:
        Formatted string with all document contents
    """
    return "\n\n".join(doc.page_content for doc in docs)

def create_rag_chain(vector_store, llm):
    """Create a RAG chain for question answering.
    
    Args:
        vector_store: Vector store instance
        llm: Language model instance
    
    Returns:
        RAG chain that can be invoked with questions
    """
    # Create prompt template
    template = """You are a helpful assistant that answers questions based on the provided context.
Use the following pieces of context to answer the question at the end.
If you don't know the answer based on the context, just say that you don't know, don't try to make up an answer.
Keep your answer concise and relevant to the question.

Context:
{context}

Question: {question}

Answer:"""
    
    prompt = ChatPromptTemplate.from_template(template)
    
    # Create retriever
    def retrieve_docs(question: str) -> List[Document]:
        return vector_store.similarity_search(question, k=3)
    
    # Create chain
    rag_chain = (
        {
            "context": lambda x: format_docs(retrieve_docs(x["question"])),
            "question": lambda x: x["question"]
        }
        | prompt
        | llm
        | StrOutputParser()
    )
    
    return rag_chain

def main():
    """Main function for Q&A chat."""
    # Load configuration from environment
    config = AppConfig.from_env()
    
    logger.info("=== RAG Q&A Chat ===")
    logger.info(f"Embedding Provider: {config.embedding.provider}")
    logger.info(f"Embedding Model: {config.embedding.model}")
    logger.info(f"Vector Store: {config.vector_store.provider}")
    logger.info(f"LLM Provider: {config.embedding.provider}")
    
    # Initialize components
    logger.info("\nInitializing components...")
    embedding = get_embedding_model(config.embedding)
    vector_store = create_vector_store(config.vector_store, embedding)
    llm = get_llm_model(config.embedding)
    
    # Create RAG chain
    logger.info("Creating RAG chain...")
    rag_chain = create_rag_chain(vector_store, llm)
    
    logger.info("\n" + "="*60)
    logger.info("RAG Q&A Chat is ready!")
    logger.info("Ask questions about your documents.")
    logger.info("Type 'quit', 'exit', or 'q' to exit.")
    logger.info("="*60 + "\n")
    
    # Chat loop
    while True:
        try:
            # Get user question
            question = input("\n🤔 Your question: ").strip()
            
            if not question:
                continue
            
            # Check for exit commands
            if question.lower() in ['quit', 'exit', 'q']:
                logger.info("\nGoodbye! 👋")
                break
            
            # Get answer
            logger.info("\n🔍 Searching documents and generating answer...\n")
            
            try:
                answer = rag_chain.invoke({"question": question})
                
                logger.info("💡 Answer:")
                logger.info("-" * 60)
                print(answer)
                logger.info("-" * 60)
                
            except Exception as e:
                logger.error(f"Error generating answer: {e}")
                logger.info("Please try rephrasing your question.")
        
        except KeyboardInterrupt:
            logger.info("\n\nGoodbye! 👋")
            break
        except EOFError:
            logger.info("\n\nGoodbye! 👋")
            break

if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        logger.error(f"Error: {e}", exc_info=True)
        sys.exit(1)