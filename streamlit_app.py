"""Streamlit RAG Chatbot Application.
A comprehensive chatbot interface with:
- Multiple LLM provider support (OpenAI, Ollama, Anthropic, Google)
- Multiple vector database support (Chroma, Pinecone, Milvus, etc.)
- File upload and processing
- Chat history management
- Real-time configuration switching
"""
import streamlit as st
import tempfile
import os
from pathlib import Path
from typing import List, Optional
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from config import EmbeddingConfig, VectorStoreConfig, LoaderConfig
from utils import get_embedding_model, get_llm_model
from vectorstores import create_vector_store
from loaders.pdf_loader import PDFLoader
from utils.logger import get_logger
from utils.db_management import (
    PineconeManager,
    AstraDBManager,
    ChromaDBManager,
    get_embedding_dimension
)
from utils.container_management import ContainerManager
logger = get_logger(__name__)
# Page configuration
st.set_page_config(
    page_title="RAG Chatbot",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded"
)
# Custom CSS
st.markdown("""
<style>
    .stChatMessage {
        padding: 1rem;
        border-radius: 0.5rem;
    }
    .upload-section {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 0.5rem;
        margin-bottom: 1rem;
    }
    .config-section {
        background-color: #e8eaf6;
        padding: 1rem;
        border-radius: 0.5rem;
        margin-bottom: 1rem;
    }
</style>
""", unsafe_allow_html=True)

def initialize_session_state():
    """Initialize Streamlit session state variables."""
    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "vector_store" not in st.session_state:
        st.session_state.vector_store = None
    if "embedding_model" not in st.session_state:
        st.session_state.embedding_model = None
    if "llm_model" not in st.session_state:
        st.session_state.llm_model = None
    if "documents_loaded" not in st.session_state:
        st.session_state.documents_loaded = False
    if "current_config" not in st.session_state:
        st.session_state.current_config = {}

def format_docs(docs: List[Document]) -> str:
    """Format documents for context."""
    return "\n\n".join(doc.page_content for doc in docs)

def get_rag_response(question: str, vector_store, llm) -> str:
    """Get RAG response for a question."""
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
    
    # Retrieve relevant documents
    docs = vector_store.similarity_search(question, k=3)
    context = format_docs(docs)
    
    # Create chain and get response
    chain = prompt | llm | StrOutputParser()
    response = chain.invoke({"context": context, "question": question})
    
    return response

def process_uploaded_file(uploaded_file, loader_config: LoaderConfig) -> List[Document]:
    """Process uploaded PDF file."""
    # Save uploaded file to temporary location
    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp_file:
        tmp_file.write(uploaded_file.getvalue())
        tmp_path = tmp_file.name
    
    try:
        # Load and split PDF
        loader = PDFLoader(
            chunk_size=loader_config.chunk_size,
            chunk_overlap=loader_config.chunk_overlap
        )
        documents = loader.load_and_split(tmp_path)
        return documents
    finally:
        # Clean up temporary file
        os.unlink(tmp_path)

def create_llm_from_config(provider: str, model: str, api_key: Optional[str] = None, base_url: Optional[str] = None):
    """Create LLM instance from configuration."""
    if provider == "OpenAI":
        from langchain_openai import ChatOpenAI
        kwargs = {"model": model, "temperature": 0.7}
        if api_key:
            kwargs["api_key"] = api_key
        return ChatOpenAI(**kwargs)
    
    elif provider == "Ollama":
        from langchain_ollama import ChatOllama
        kwargs = {"model": model, "temperature": 0.7}
        if base_url:
            kwargs["base_url"] = base_url
        return ChatOllama(**kwargs)
    
    elif provider == "Anthropic":
        from langchain_anthropic import ChatAnthropic
        kwargs = {"model": model, "temperature": 0.7}
        if api_key:
            kwargs["api_key"] = api_key
        return ChatAnthropic(**kwargs)
    
    elif provider == "Google":
        from langchain_google_genai import ChatGoogleGenerativeAI
        kwargs = {"model": model, "temperature": 0.7}
        if api_key:
            kwargs["google_api_key"] = api_key
        return ChatGoogleGenerativeAI(**kwargs)
    
    else:
        raise ValueError(f"Unsupported LLM provider: {provider}")

def create_embedding_from_config(provider: str, model: str, api_key: Optional[str] = None, base_url: Optional[str] = None):
    """Create embedding instance from configuration."""
    if provider == "OpenAI":
        from langchain_openai import OpenAIEmbeddings
        kwargs = {"model": model}
        if api_key:
            kwargs["api_key"] = api_key
        return OpenAIEmbeddings(**kwargs)
    
    elif provider == "Ollama":
        from langchain_ollama import OllamaEmbeddings
        kwargs = {"model": model}
        if base_url:
            kwargs["base_url"] = base_url
        return OllamaEmbeddings(**kwargs)
    
    else:
        raise ValueError(f"Unsupported embedding provider: {provider}")

def main():
    """Main Streamlit application."""
    initialize_session_state()
    
    # Title
    st.title("🤖 RAG Chatbot")
    st.markdown("Ask questions about your documents using AI-powered retrieval")
    
    # Sidebar configuration
    with st.sidebar:
        st.header("⚙️ Configuration")
        
        # LLM Configuration
        st.subheader("🧠 Language Model")
        llm_provider = st.selectbox(
            "LLM Provider",
            ["OpenAI", "Ollama", "Anthropic", "Google"],
            help="Select the language model provider"
        )
        
        # Model selection based on provider
        if llm_provider == "OpenAI":
            llm_model = st.selectbox(
                "Model",
                ["gpt-4o", "gpt-4o-mini", "gpt-4-turbo", "gpt-3.5-turbo"],
                index=1
            )
            llm_api_key = st.text_input("OpenAI API Key", type="password", value=os.getenv("OPENAI_API_KEY", ""))
            llm_base_url = None
        elif llm_provider == "Ollama":
            llm_model = st.text_input("Model", value="llama3.2")
            llm_base_url = st.text_input("Base URL", value="http://localhost:11434")
            llm_api_key = None
        elif llm_provider == "Anthropic":
            llm_model = st.selectbox(
                "Model",
                ["claude-3-5-sonnet-20241022", "claude-3-opus-20240229", "claude-3-sonnet-20240229"],
                index=0
            )
            llm_api_key = st.text_input("Anthropic API Key", type="password", value=os.getenv("ANTHROPIC_API_KEY", ""))
            llm_base_url = None
        else:  # Google
            llm_model = st.selectbox(
                "Model",
                ["gemini-1.5-pro", "gemini-1.5-flash", "gemini-pro"],
                index=1
            )
            llm_api_key = st.text_input("Google API Key", type="password", value=os.getenv("GOOGLE_API_KEY", ""))
            llm_base_url = None
        
        st.divider()
        
        # Embedding Configuration
        st.subheader("📊 Embeddings")
        embedding_provider = st.selectbox(
            "Embedding Provider",
            ["OpenAI", "Ollama"],
            help="Select the embedding model provider"
        )
        
        if embedding_provider == "OpenAI":
            embedding_model = st.selectbox(
                "Embedding Model",
                ["text-embedding-3-large", "text-embedding-3-small", "text-embedding-ada-002"],
                index=0
            )
            embedding_api_key = st.text_input("Embedding API Key", type="password", value=os.getenv("OPENAI_API_KEY", ""))
            embedding_base_url = None
        else:  # Ollama
            embedding_model = st.text_input("Embedding Model", value="nomic-embed-text")
            embedding_base_url = st.text_input("Embedding Base URL", value="http://localhost:11434")
            embedding_api_key = None
        
        st.divider()
        
        # Vector Store Configuration
        st.subheader("🗄️ Vector Database")
        vector_store_provider = st.selectbox(
            "Vector Store",
            ["chroma", "pinecone", "milvus", "elasticsearch", "mongodb", "astra"],
            help="Select the vector database"
        )
        
        # Provider-specific configuration
        vector_store_config = {"provider": vector_store_provider}
        
        # Local/Cloud option for Milvus, Elasticsearch, MongoDB
        deployment_type = "cloud"
        if vector_store_provider in ["milvus", "elasticsearch", "mongodb"]:
            deployment_type = st.radio(
                "Deployment Type",
                ["local", "cloud"],
                horizontal=True,
                help="Local: Run in Podman container | Cloud: Use hosted service"
            )
        
        # Container Management for Local Deployments
        if deployment_type == "local" and vector_store_provider in ["milvus", "elasticsearch", "mongodb"]:
            st.info("🐳 Local deployment using Podman containers")
            
            if vector_store_provider == "milvus":
                st.warning("⚠️ **Milvus Note**: Milvus containers can be slow to start and may require significant resources. Consider using **Elasticsearch** or **MongoDB** for easier local development, or use **ChromaDB** (no container needed).")
            
            container_names = {
                "milvus": "milvus-standalone",
                "elasticsearch": "elasticsearch-local",
                "mongodb": "mongodb-atlas-local"
            }
            container_name = container_names[vector_store_provider]
            
            # Show container status
            status = ContainerManager.get_container_status(container_name)
            st.markdown(f"**Status:** {status}")
            
            # Container control buttons
            col1, col2, col3 = st.columns(3)
            
            with col1:
                if st.button("▶️ Start", key=f"start_{vector_store_provider}", use_container_width=True):
                    with st.spinner(f"Starting {vector_store_provider}..."):
                        if vector_store_provider == "milvus":
                            port = int(os.getenv("MILVUS_PORT", "19530"))
                            success, message = ContainerManager.start_milvus(container_name, port)
                        elif vector_store_provider == "elasticsearch":
                            port = int(os.getenv("ELASTICSEARCH_PORT", "9200"))
                            password = os.getenv("ELASTICSEARCH_PASSWORD", "changeme")
                            success, message = ContainerManager.start_elasticsearch(container_name, port, password)
                        else:  # mongodb
                            port = int(os.getenv("MONGODB_PORT", "27017"))
                            username = os.getenv("MONGODB_USERNAME", "admin")
                            password = os.getenv("MONGODB_PASSWORD", "password")
                            success, message = ContainerManager.start_mongodb(container_name, port, username, password)
                        
                        if success:
                            st.success(message)
                            st.rerun()
                        else:
                            st.error(message)
            
            with col2:
                if st.button("⏹️ Stop & Remove", key=f"stop_{vector_store_provider}", use_container_width=True):
                    # Stop and remove in one action
                    success, message = ContainerManager.remove_container(container_name)
                    if success:
                        st.success(message)
                        st.rerun()
                    else:
                        st.error(message)
            
            with col3:
                if st.button("🔄 Restart", key=f"restart_{vector_store_provider}", use_container_width=True):
                    # Stop, remove, and start fresh
                    with st.spinner("Restarting container..."):
                        # Remove first
                        ContainerManager.remove_container(container_name)
                        
                        # Start fresh
                        if vector_store_provider == "milvus":
                            port = int(os.getenv("MILVUS_PORT", "19530"))
                            success, message = ContainerManager.start_milvus(container_name, port)
                        elif vector_store_provider == "elasticsearch":
                            port = int(os.getenv("ELASTICSEARCH_PORT", "9200"))
                            password = os.getenv("ELASTICSEARCH_PASSWORD", "changeme")
                            success, message = ContainerManager.start_elasticsearch(container_name, port, password)
                        else:  # mongodb
                            port = int(os.getenv("MONGODB_PORT", "27017"))
                            username = os.getenv("MONGODB_USERNAME", "admin")
                            password = os.getenv("MONGODB_PASSWORD", "password")
                            success, message = ContainerManager.start_mongodb(container_name, port, username, password)
                        
                        if success:
                            st.success(message)
                            st.rerun()
                        else:
                            st.error(message)
            
            st.divider()
        
        # Database-specific configuration
        if vector_store_provider == "milvus":
            if deployment_type == "local":
                vector_store_config["milvus_host"] = "localhost"
                vector_store_config["milvus_port"] = int(os.getenv("MILVUS_PORT", "19530"))
                st.info(f"📍 Using local Milvus at localhost:{vector_store_config['milvus_port']}")
            else:
                vector_store_config["milvus_host"] = st.text_input(
                    "Milvus Host",
                    value=os.getenv("MILVUS_HOST", "localhost")
                )
                vector_store_config["milvus_port"] = st.number_input(
                    "Milvus Port",
                    value=int(os.getenv("MILVUS_PORT", "19530")),
                    min_value=1,
                    max_value=65535
                )
            vector_store_config["milvus_collection_name"] = st.text_input(
                "Collection Name",
                value="rag_collection"
            )
        
        elif vector_store_provider == "elasticsearch":
            if deployment_type == "local":
                port = int(os.getenv("ELASTICSEARCH_PORT", "9200"))
                vector_store_config["elasticsearch_url"] = f"http://localhost:{port}"
                st.info(f"📍 Using local Elasticsearch at http://localhost:{port}")
            else:
                vector_store_config["elasticsearch_url"] = st.text_input(
                    "Elasticsearch URL",
                    value=os.getenv("ELASTICSEARCH_URL", "http://localhost:9200")
                )
            vector_store_config["elasticsearch_index_name"] = st.text_input(
                "Index Name",
                value="rag_index"
            )
        
        elif vector_store_provider == "mongodb":
            st.info("💡 **MongoDB Vector Search Options:**")
            st.markdown("""
            - **Local**: Uses `mongodb/mongodb-atlas-local` container (✅ vector search supported)
            - **Cloud**: Uses MongoDB Atlas connection string (✅ vector search supported)
            """)
            
            if deployment_type == "local":
                st.success("✅ Using MongoDB Atlas Local container - vector search supported!")
                port = int(os.getenv("MONGODB_PORT", "27017"))
                vector_store_config["mongodb_connection_string"] = f"mongodb://localhost:{port}/?directConnection=true"
                st.info(f"📍 MongoDB Atlas Local at localhost:{port}")
                st.caption("Note: Uses `mongodb/mongodb-atlas-local` Docker image")
            else:
                st.success("✅ Using MongoDB Atlas (cloud) - vector search supported")
                vector_store_config["mongodb_connection_string"] = st.text_input(
                    "MongoDB Atlas Connection String",
                    type="password",
                    value=os.getenv("MONGODB_CONNECTION_STRING", ""),
                    help="Get this from MongoDB Atlas: mongodb+srv://..."
                )
            vector_store_config["mongodb_database"] = st.text_input(
                "Database Name",
                value="db1",
                help="Database name (default: db1)"
            )
            vector_store_config["mongodb_collection"] = st.text_input(
                "Collection Name",
                value="collection1",
                help="Collection name (default: collection1)"
            )
            vector_store_config["mongodb_index_name"] = st.text_input(
                "Vector Search Index Name",
                value="index1",
                help="Index name for vector search (default: index1)"
            )
        
        elif vector_store_provider == "pinecone":
            vector_store_config["pinecone_api_key"] = st.text_input(
                "Pinecone API Key",
                type="password",
                value=os.getenv("PINECONE_API_KEY", "")
            )
            vector_store_config["pinecone_index_name"] = st.text_input("Index Name", value="rag-index")
            
            # Dimension mapping for different embedding models
            dimension_map = {
                "text-embedding-3-large": 3072,
                "text-embedding-3-small": 1536,
                "text-embedding-ada-002": 1536,
                "nomic-embed-text": 768
            }
            
            # Auto-detect dimension based on selected embedding model
            auto_dimension = dimension_map.get(embedding_model, 1536)
            
            vector_store_config["pinecone_dimension"] = st.number_input(
                "Vector Dimension",
                min_value=1,
                max_value=4096,
                value=auto_dimension,
                help=f"Must match your embedding model dimension. Auto-detected: {auto_dimension}"
            )
            
            st.warning(
                f"⚠️ **Important**: Your embedding model `{embedding_model}` produces **{auto_dimension}-dimensional** vectors.\n\n"
                f"Your Pinecone index MUST be created with **{auto_dimension} dimensions**, or you'll get errors.\n\n"
                f"**Solutions:**\n"
                f"- Use `text-embedding-3-small` (1536 dims) if your index is 1536\n"
                f"- Use `text-embedding-3-large` (3072 dims) if your index is 3072\n"
                f"- Or create a new Pinecone index with {auto_dimension} dimensions"
            )
            
        elif vector_store_provider == "mongodb":
            vector_store_config["mongodb_connection_string"] = st.text_input(
                "MongoDB Connection String",
                type="password",
                value=os.getenv("MONGODB_CONNECTION_STRING", "")
            )
        elif vector_store_provider == "astra":
            vector_store_config["astra_token"] = st.text_input(
                "Astra DB Token",
                type="password",
                value=os.getenv("ASTRA_DB_TOKEN", "")
            )
            vector_store_config["astra_api_endpoint"] = st.text_input(
                "Astra API Endpoint",
                value=os.getenv("ASTRA_DB_API_ENDPOINT", "")
            )
            vector_store_config["astra_collection_name"] = st.text_input(
                "Collection Name",
                value="rag_collection",
                help="Use a unique name if you change embedding models"
            )
            
            # Dimension info for Astra
            dimension_map = {
                "text-embedding-3-large": 3072,
                "text-embedding-3-small": 1536,
                "text-embedding-ada-002": 1536,
                "nomic-embed-text": 768
            }
            auto_dimension = dimension_map.get(embedding_model, 1536)
            
            st.warning(
                f"⚠️ **Astra DB Collection Configuration**\n\n"
                f"Your embedding model `{embedding_model}` uses **{auto_dimension} dimensions**.\n\n"
                f"If you get a 'configured differently' error:\n"
                f"1. Use a **different collection name** (e.g., `rag_collection_{auto_dimension}`)\n"
                f"2. Or delete the existing collection in Astra DB console\n"
                f"3. Or use the same embedding model as before"
            )
        
        st.divider()
        
        # Document Processing Configuration
        st.subheader("📄 Document Processing")
        chunk_size = st.slider("Chunk Size", 500, 2000, 1000, 100)
        chunk_overlap = st.slider("Chunk Overlap", 0, 500, 200, 50)
        
        st.divider()
        
        # Index/Collection Management
        st.subheader("🔧 Database Management")
        
        if vector_store_provider == "pinecone":
            col1, col2 = st.columns(2)
            
            with col1:
                if st.button("🗑️ Delete Index", use_container_width=True):
                    if vector_store_config.get("pinecone_api_key") and vector_store_config.get("pinecone_index_name"):
                        try:
                            from pinecone import Pinecone
                            pc = Pinecone(api_key=vector_store_config["pinecone_api_key"])
                            pc.delete_index(vector_store_config["pinecone_index_name"])
                            st.success(f"✅ Deleted index: {vector_store_config['pinecone_index_name']}")
                        except Exception as e:
                            st.error(f"❌ Error deleting index: {str(e)}")
                    else:
                        st.warning("⚠️ Please enter API key and index name first")
            
            with col2:
                if st.button("➕ Create Index", use_container_width=True):
                    if vector_store_config.get("pinecone_api_key") and vector_store_config.get("pinecone_index_name"):
                        try:
                            from pinecone import Pinecone, ServerlessSpec
                            pc = Pinecone(api_key=vector_store_config["pinecone_api_key"])
                            
                            dimension = int(vector_store_config.get("pinecone_dimension", 1536))
                            
                            pc.create_index(
                                name=vector_store_config["pinecone_index_name"],
                                dimension=dimension,
                                metric="cosine",
                                spec=ServerlessSpec(cloud="aws", region="us-east-1")
                            )
                            st.success(f"✅ Created index: {vector_store_config['pinecone_index_name']} with {dimension} dimensions")
                        except Exception as e:
                            st.error(f"❌ Error creating index: {str(e)}")
                    else:
                        st.warning("⚠️ Please enter API key and index name first")
            
            if st.button("🔄 Delete & Recreate Index", type="secondary", use_container_width=True):
                if vector_store_config.get("pinecone_api_key") and vector_store_config.get("pinecone_index_name"):
                    try:
                        from pinecone import Pinecone, ServerlessSpec
                        import time
                        
                        pc = Pinecone(api_key=vector_store_config["pinecone_api_key"])
                        index_name = vector_store_config["pinecone_index_name"]
                        dimension = int(vector_store_config.get("pinecone_dimension", 1536))
                        
                        # Delete if exists
                        if index_name in pc.list_indexes().names():
                            with st.spinner(f"Deleting index {index_name}..."):
                                pc.delete_index(index_name)
                                time.sleep(2)  # Wait for deletion
                        
                        # Create new index
                        with st.spinner(f"Creating index {index_name} with {dimension} dimensions..."):
                            pc.create_index(
                                name=index_name,
                                dimension=dimension,
                                metric="cosine",
                                spec=ServerlessSpec(cloud="aws", region="us-east-1")
                            )
                        
                        st.success(f"✅ Recreated index: {index_name} with {dimension} dimensions")
                    except Exception as e:
                        st.error(f"❌ Error: {str(e)}")
                else:
                    st.warning("⚠️ Please enter API key and index name first")
        
        elif vector_store_provider == "astra":
            col1, col2 = st.columns(2)
            
            with col1:
                if st.button("🗑️ Delete Collection", use_container_width=True):
                    if vector_store_config.get("astra_token") and vector_store_config.get("astra_api_endpoint"):
                        collection_name = vector_store_config.get("astra_collection_name", "rag_collection")
                        success, message = AstraDBManager.delete_collection(
                            vector_store_config["astra_token"],
                            vector_store_config["astra_api_endpoint"],
                            collection_name
                        )
                        if success:
                            st.success(f"✅ {message}")
                        else:
                            st.error(f"❌ {message}")
                    else:
                        st.warning("⚠️ Please enter token and API endpoint first")
            
            with col2:
                if st.button("➕ Create Collection", use_container_width=True):
                    collection_name = vector_store_config.get("astra_collection_name", "rag_collection")
                    dimension = get_embedding_dimension(embedding_model)
                    success, message = AstraDBManager.create_collection(
                        vector_store_config.get("astra_token", ""),
                        vector_store_config.get("astra_api_endpoint", ""),
                        collection_name,
                        dimension
                    )
                    if success:
                        st.info(f"ℹ️ {message}")
                    else:
                        st.error(f"❌ {message}")
            
            if st.button("🔄 Delete & Recreate Collection", type="secondary", use_container_width=True):
                if vector_store_config.get("astra_token") and vector_store_config.get("astra_api_endpoint"):
                    collection_name = vector_store_config.get("astra_collection_name", "rag_collection")
                    dimension = get_embedding_dimension(embedding_model)
                    
                    with st.spinner(f"Deleting collection {collection_name}..."):
                        success, message = AstraDBManager.recreate_collection(
                            vector_store_config["astra_token"],
                            vector_store_config["astra_api_endpoint"],
                            collection_name,
                            dimension
                        )
                    
                    if success:
                        st.success(f"✅ {message}")
                        st.info("💡 Now click 'Apply Configuration' and upload documents")
                    else:
                        st.error(f"❌ {message}")
                else:
                    st.warning("⚠️ Please enter token and API endpoint first")
        
        elif vector_store_provider == "chroma":
            if st.button("🗑️ Clear ChromaDB Data", use_container_width=True):
                try:
                    import shutil
                    persist_dir = "./local-dbs/chroma_data"
                    if os.path.exists(persist_dir):
                        shutil.rmtree(persist_dir)
                        st.success(f"✅ Cleared ChromaDB data from {persist_dir}")
                    else:
                        st.info("ℹ️ No ChromaDB data to clear")
                except Exception as e:
                    st.error(f"❌ Error clearing data: {str(e)}")
        
        st.divider()
        
        # Apply Configuration Button
        if st.button("🔄 Apply Configuration", type="primary", use_container_width=True):
            try:
                with st.spinner("Initializing models and vector store..."):
                    # Create embedding model
                    st.session_state.embedding_model = create_embedding_from_config(
                        embedding_provider, embedding_model, embedding_api_key, embedding_base_url
                    )
                    
                    # Create LLM model
                    st.session_state.llm_model = create_llm_from_config(
                        llm_provider, llm_model, llm_api_key, llm_base_url
                    )
                    
                    # Create vector store config
                    # Convert types for VectorStoreConfig
                    config_kwargs = {}
                    for key, value in vector_store_config.items():
                        if key == "provider":
                            config_kwargs[key] = value
                        elif key == "pinecone_dimension":
                            config_kwargs[key] = int(value)
                        else:
                            config_kwargs[key] = value
                    
                    vs_config = VectorStoreConfig(**config_kwargs)
                    
                    # Create vector store
                    st.session_state.vector_store = create_vector_store(
                        vs_config,
                        st.session_state.embedding_model
                    )
                    
                    # Store current config
                    st.session_state.current_config = {
                        "llm_provider": llm_provider,
                        "llm_model": llm_model,
                        "embedding_provider": embedding_provider,
                        "embedding_model": embedding_model,
                        "vector_store": vector_store_provider,
                        "chunk_size": chunk_size,
                        "chunk_overlap": chunk_overlap
                    }
                    
                    st.success("✅ Configuration applied successfully!")
            except Exception as e:
                st.error(f"❌ Error applying configuration: {str(e)}")
                logger.error(f"Configuration error: {e}", exc_info=True)
        
        # Display current configuration
        if st.session_state.current_config:
            st.divider()
            st.subheader("📋 Current Config")
            st.json(st.session_state.current_config)
        
        # Clear chat button
        st.divider()
        if st.button("🗑️ Clear Chat History", use_container_width=True):
            st.session_state.messages = []
            st.rerun()
    
    # Main content area
    col1, col2 = st.columns([2, 1])
    
    with col2:
        st.subheader("📤 Upload Documents")
        
        uploaded_files = st.file_uploader(
            "Upload PDF files",
            type=["pdf"],
            accept_multiple_files=True,
            help="Upload one or more PDF files to add to the knowledge base"
        )
        
        if uploaded_files and st.button("Process Documents", type="primary", use_container_width=True):
            if not st.session_state.embedding_model or not st.session_state.vector_store:
                st.error("⚠️ Please apply configuration first!")
            else:
                try:
                    with st.spinner("Processing documents..."):
                        loader_config = LoaderConfig(
                            chunk_size=st.session_state.current_config.get("chunk_size", 1000),
                            chunk_overlap=st.session_state.current_config.get("chunk_overlap", 200)
                        )
                        
                        all_documents = []
                        for uploaded_file in uploaded_files:
                            st.info(f"Processing: {uploaded_file.name}")
                            documents = process_uploaded_file(uploaded_file, loader_config)
                            all_documents.extend(documents)
                        
                        # Add documents to vector store
                        st.session_state.vector_store.add_documents(all_documents)
                        st.session_state.documents_loaded = True
                        
                        st.success(f"✅ Processed {len(all_documents)} chunks from {len(uploaded_files)} file(s)")
                except Exception as e:
                    st.error(f"❌ Error processing documents: {str(e)}")
                    logger.error(f"Document processing error: {e}", exc_info=True)
        
        # Document status
        st.divider()
        if st.session_state.documents_loaded:
            st.success("📚 Documents loaded and ready")
        else:
            st.info("📭 No documents loaded yet")
    
    with col1:
        st.subheader("💬 Chat")
        
        # Display chat messages
        for message in st.session_state.messages:
            with st.chat_message(message["role"]):
                st.markdown(message["content"])
        
        # Chat input
        if prompt := st.chat_input("Ask a question about your documents..."):
            if not st.session_state.llm_model or not st.session_state.vector_store:
                st.error("⚠️ Please apply configuration first!")
            elif not st.session_state.documents_loaded:
                st.warning("⚠️ Please upload and process documents first!")
            else:
                # Add user message
                st.session_state.messages.append({"role": "user", "content": prompt})
                with st.chat_message("user"):
                    st.markdown(prompt)
                
                # Get assistant response
                with st.chat_message("assistant"):
                    with st.spinner("Thinking..."):
                        try:
                            response = get_rag_response(
                                prompt,
                                st.session_state.vector_store,
                                st.session_state.llm_model
                            )
                            st.markdown(response)
                            st.session_state.messages.append({"role": "assistant", "content": response})
                        except Exception as e:
                            error_msg = f"Error generating response: {str(e)}"
                            st.error(error_msg)
                            logger.error(f"Response generation error: {e}", exc_info=True)

if __name__ == "__main__":
    main()
