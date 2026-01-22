# RAG Implementation with Multiple Vector Stores

A production-ready Retrieval-Augmented Generation (RAG) system with support for multiple embedding providers (OpenAI, Ollama) and vector stores (ChromaDB, Pinecone, and more).

## Features

- 🚀 **Streamlit Web UI**: Interactive chatbot interface with file upload and real-time configuration
- 🤖 **Multiple LLM Providers**: OpenAI (GPT-4, GPT-3.5), Ollama (Llama, Mistral), Anthropic (Claude), Google (Gemini)
- 🔌 **Multiple Embedding Providers**: OpenAI and Ollama support
- 🗄️ **Multiple Vector Stores**: ChromaDB, Pinecone, Milvus, Elasticsearch, MongoDB, Astra DB
- 📄 **PDF Processing**: Automatic PDF loading and intelligent text chunking
- 💬 **Chat History**: Persistent conversation history within sessions
- ⚙️ **Dynamic Configuration**: Switch LLMs and vector databases without restarting
- 📝 **Comprehensive Logging**: Detailed logging for debugging and monitoring
- 🏗️ **Clean Architecture**: Modular, maintainable, and extensible codebase
- 🔒 **Type Safety**: Full type hints for better IDE support

## Project Structure

```
rags-implementations/
├── streamlit_app.py         # 🚀 Streamlit chatbot UI (START HERE!)
├── config.py                # Configuration management
├── loaders/                 # Document loaders
│   ├── __init__.py
│   └── pdf_loader.py        # PDF loading and splitting
├── vectorstores/            # Vector store implementations
│   ├── __init__.py
│   ├── base_store.py        # Base interface
│   ├── chroma_store.py      # ChromaDB implementation
│   ├── pinecone_store.py    # Pinecone implementation
│   ├── astra_store.py       # Astra DB implementation
│   ├── milvus_store.py      # Milvus implementation
│   ├── elastic_store.py     # Elasticsearch implementation
│   ├── mongo_store.py       # MongoDB implementation
│   └── factory.py           # Vector store factory
├── utils/                   # Utility modules
│   ├── __init__.py
│   ├── logger.py            # Logging configuration
│   ├── embeddings.py        # Embedding model factory
│   └── llm.py               # LLM model factory
├── examples/                # Example scripts
│   ├── store_documents.py   # Store documents example
│   ├── retrieve_documents.py # Retrieve documents example
│   ├── qa_chat.py           # Interactive Q&A chat
│   └── simple_qa.py         # Simple one-shot Q&A
├── data/                    # Data directory
│   └── *.pdf                # Your PDF files
├── local-dbs/              # Local database storage
│   └── chroma_data/        # ChromaDB persistence
├── requirements.txt         # Python dependencies
├── .env.example            # Example environment configuration
└── README.md               # This file
```

## Installation

### 1. Clone the Repository

```bash
git clone <repository-url>
cd rags-implementations
```

### 2. Create Virtual Environment

```bash
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure Environment

Copy the example environment file and configure it:

```bash
cp .env.example .env

### Using Astra DB (DataStax)

Run everything in the cloud with DataStax Astra DB!

**1. Create an Astra DB account and database:**
- Sign up at https://astra.datastax.com/
- Create a new database
- Get your Application Token and API Endpoint

**2. Configure `.env`:**
```env
EMBEDDING_PROVIDER=openai
OPENAI_API_KEY=your-openai-api-key
OPENAI_EMBEDDING_MODEL=text-embedding-3-small
VECTOR_STORE_PROVIDER=astra
ASTRA_DB_TOKEN=your-astra-token
ASTRA_DB_API_ENDPOINT=your-api-endpoint
ASTRA_DB_COLLECTION_NAME=rag_collection
```

**3. Run the examples**

```

Edit `.env` with your configuration:

```env
# Choose embedding provider
EMBEDDING_PROVIDER=openai  # or "ollama"

# OpenAI configuration (if using OpenAI)
OPENAI_API_KEY=your-api-key-here
OPENAI_EMBEDDING_MODEL=text-embedding-3-large

# Choose vector store
VECTOR_STORE_PROVIDER=chroma  # or "pinecone"

# ChromaDB configuration (local)
CHROMA_PERSIST_DIR=./local-dbs/chroma_data
```
## 🚀 Streamlit Chatbot UI

The easiest way to use this RAG system is through the interactive Streamlit web interface!

### Quick Start

```bash
# Install dependencies (if not already done)
pip install -r requirements.txt

# Run the Streamlit app
streamlit run streamlit_app.py
```

The app will open in your browser at `http://localhost:8501`

### Features

- 🤖 **Multiple LLM Support**: Choose from OpenAI (GPT-4, GPT-3.5), Ollama (Llama, Mistral), Anthropic (Claude), or Google (Gemini)
- 📊 **Multiple Embedding Models**: OpenAI or Ollama embeddings
- 🗄️ **Vector Database Selection**: Switch between ChromaDB, Pinecone, Milvus, Elasticsearch, MongoDB, or Astra DB
- 📤 **File Upload**: Upload and process multiple PDF files
- 💬 **Chat Interface**: Interactive chat with conversation history
- ⚙️ **Real-time Configuration**: Change settings on the fly without restarting
- 🎨 **Clean UI**: Modern, responsive interface

### Using the Streamlit App

1. **Configure Settings** (in the sidebar):
   - Select your LLM provider and model
   - Choose embedding provider and model
   - Select vector database
   - Enter API keys if needed
   - Click "Apply Configuration"

2. **Upload Documents**:
   - Click "Browse files" to upload PDF documents
   - Click "Process Documents" to add them to the knowledge base
   - Wait for processing to complete

3. **Start Chatting**:
   - Type your question in the chat input
   - Get AI-powered answers based on your documents
   - Continue the conversation with follow-up questions

### Configuration Examples

#### OpenAI + ChromaDB (Local)
```
LLM Provider: OpenAI
Model: gpt-4o-mini
OpenAI API Key: sk-...

Embedding Provider: OpenAI
Embedding Model: text-embedding-3-large
Embedding API Key: sk-...

Vector Store: chroma
```

#### Ollama (Fully Local)
```
LLM Provider: Ollama
Model: llama3.2
Base URL: http://localhost:11434

Embedding Provider: Ollama
Embedding Model: nomic-embed-text
Embedding Base URL: http://localhost:11434

Vector Store: chroma
```

#### Claude + Pinecone (Cloud)
```
LLM Provider: Anthropic
Model: claude-3-5-sonnet-20241022
Anthropic API Key: sk-ant-...

Embedding Provider: OpenAI
Embedding Model: text-embedding-3-large
Embedding API Key: sk-...

Vector Store: pinecone
Pinecone API Key: your-pinecone-key
Index Name: rag-index
```

### Optional LLM Providers

To use additional LLM providers, install the corresponding packages:

```bash
# For Anthropic Claude
pip install langchain-anthropic

# For Google Gemini
pip install langchain-google-genai
```

## Usage

### Using OpenAI Embeddings with ChromaDB (Local)

This is the simplest setup - no external services required except OpenAI API.

**1. Configure `.env`:**
```env
EMBEDDING_PROVIDER=openai
OPENAI_API_KEY=your-openai-api-key
VECTOR_STORE_PROVIDER=chroma
CHROMA_PERSIST_DIR=./local-dbs/chroma_data
```

**2. Store documents:**
```bash
python examples/store_documents.py
```

**3. Query with Q&A:**
```bash
# Interactive chat
python examples/qa_chat.py

# Or simple Q&A
python examples/simple_qa.py
```

### Using Ollama Embeddings (Fully Local)

Run everything locally without any API keys!

**1. Install and start Ollama:**
```bash
# Install Ollama from https://ollama.ai
ollama pull nomic-embed-text
```

**2. Configure `.env`:**
```env
EMBEDDING_PROVIDER=ollama
OLLAMA_BASE_URL=http://localhost:11434
OLLAMA_EMBEDDING_MODEL=nomic-embed-text
VECTOR_STORE_PROVIDER=chroma
```

## Q&A Examples

### Interactive Chat (qa_chat.py)

An interactive chat interface where you can ask multiple questions:

```bash
python examples/qa_chat.py
```

Features:
- Continuous conversation loop
- Real-time document retrieval
- Context-aware answers
- Type 'quit' or 'exit' to end

Example session:
```
🤔 Your question: What is the main topic?
🔍 Searching documents and generating answer...

💡 Answer:
------------------------------------------------------------
The main topic is about implementing RAG systems...
------------------------------------------------------------

🤔 Your question: Can you provide more details?
...
```

### Simple Q&A (simple_qa.py)

One-shot question answering with detailed output:

```bash
python examples/simple_qa.py
```

Features:
- Single or multiple questions
- Shows retrieved documents
- Displays document metadata
- Good for testing and debugging

Example:
```bash
# With custom question
python examples/simple_qa.py
Question: What are the key features?

# With example questions
python examples/simple_qa.py
# Press Enter to use predefined questions
```

### Q&A System

```python
from config import AppConfig
from utils import get_embedding_model, get_llm_model
from vectorstores import create_vector_store

# Initialize
config = AppConfig.from_env()
embedding = get_embedding_model(config.embedding)
vector_store = create_vector_store(config.vector_store, embedding)
llm = get_llm_model(config.embedding)

# Retrieve and answer
question = "What is this document about?"
docs = vector_store.similarity_search(question, k=3)

# Create prompt and get answer
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

template = """Answer based on context:
Context: {context}
Question: {question}
Answer:"""

prompt = ChatPromptTemplate.from_template(template)
chain = prompt | llm | StrOutputParser()

context = "\n".join(doc.page_content for doc in docs)
answer = chain.invoke({"context": context, "question": question})
print(answer)
```
**3. Run the examples as above**

### Using Pinecone (Cloud Vector Store)

**1. Create a Pinecone account and index:**
- Sign up at https://www.pinecone.io/
- Create an index with appropriate dimensions (1536 for OpenAI text-embedding-3-large)

**2. Configure `.env`:**
```env
EMBEDDING_PROVIDER=openai
OPENAI_API_KEY=your-openai-api-key
VECTOR_STORE_PROVIDER=pinecone
PINECONE_API_KEY=your-pinecone-api-key
PINECONE_INDEX_NAME=rag-index
```

**3. Run the examples:**
```bash
# Store documents
python examples/store_documents.py

# Interactive Q&A chat
python examples/qa_chat.py
```

## Configuration Options

### Embedding Providers

| Provider | Model Options | Requirements |
|----------|--------------|--------------|
| OpenAI | text-embedding-3-small, text-embedding-3-large, text-embedding-ada-002 | OpenAI API key |
| Ollama | nomic-embed-text, llama2, mistral, etc. | Local Ollama installation |

### Vector Stores

| Store | Type | Requirements |
|-------|------|--------------|
| ChromaDB | Local | None (included) |
| Pinecone | Cloud | Pinecone API key |
| Astra DB | Cloud | DataStax Astra account |
| Milvus | Self-hosted | Milvus server |
| Elasticsearch | Self-hosted | Elasticsearch server |
| MongoDB | Cloud/Self-hosted | MongoDB Atlas or server |

### Document Loader Settings

```env
CHUNK_SIZE=1000          # Size of text chunks
CHUNK_OVERLAP=200        # Overlap between chunks
```

## API Reference

### PDFLoader

```python
from loaders import PDFLoader

loader = PDFLoader(chunk_size=1000, chunk_overlap=200)
documents = loader.load_and_split("path/to/file.pdf")
```

### Embedding Models

```python
from config import EmbeddingConfig
from utils import get_embedding_model

config = EmbeddingConfig.from_env()
embedding = get_embedding_model(config)
```

### Vector Stores

```python
from config import VectorStoreConfig
from utils import get_embedding_model
from vectorstores import create_vector_store

embedding_config = EmbeddingConfig.from_env()
embedding = get_embedding_model(embedding_config)

vector_config = VectorStoreConfig.from_env()
vector_store = create_vector_store(vector_config, embedding)

# Add documents
vector_store.add_documents(documents)

# Search
results = vector_store.similarity_search("query", k=5)
```

## Common Issues and Solutions

### Pinecone Index Not Found

**Error**: `Resource chatbot-index not found`

**Solution**: Enable automatic index creation in `.env`:
```env
PINECONE_CREATE_INDEX=true
PINECONE_DIMENSION=1536  # Must match your embedding model
```

The system will automatically create the index on first use. Alternatively, create the index manually in the Pinecone console.

### Pinecone Dimension Mismatch

**Error**: `Vector dimension 3072 does not match the dimension of the index 1536`

**Solution**: Your Pinecone index dimensions must match your embedding model:

| Embedding Model | Dimensions | Compatible with Pinecone Index |
|----------------|------------|-------------------------------|
| text-embedding-3-small | 1536 | ✅ Standard 1536-dim index |
| text-embedding-ada-002 | 1536 | ✅ Standard 1536-dim index |
| text-embedding-3-large | 3072 | ❌ Requires 3072-dim index |

**Fix**: Update your `.env` file:
```env
OPENAI_EMBEDDING_MODEL=text-embedding-3-small
```

Or create a new Pinecone index with 3072 dimensions if you want to use `text-embedding-3-large`.

### PDF Loading Errors

**Error**: `'bbox'` or other PDF parsing errors

**Solution**: The system automatically tries multiple PDF loading methods:
1. PyPDFLoader (default)
2. PyPDF2 (fallback)
3. pdfplumber (if installed)

Make sure all dependencies are installed:
```bash
pip install pypdf PyPDF2 pdfplumber
```

|----------|--------------|--------------|
| OpenAI | text-embedding-3-small, text-embedding-3-large, text-embedding-ada-002 | OpenAI API key |
| Ollama | nomic-embed-text, llama2, mistral, etc. | Local Ollama installation |

### Vector Stores

| Store | Type | Requirements |
|-------|------|--------------|
| ChromaDB | Local | None (included) |
| Pinecone | Cloud | Pinecone API key |
| Milvus | Self-hosted | Milvus server |
| Elasticsearch | Self-hosted | Elasticsearch server |
| MongoDB | Cloud/Self-hosted | MongoDB Atlas or server |

### Document Loader Settings

```env
CHUNK_SIZE=1000          # Size of text chunks
CHUNK_OVERLAP=200        # Overlap between chunks
```

## API Reference

### PDFLoader

```python
from loaders import PDFLoader

loader = PDFLoader(chunk_size=1000, chunk_overlap=200)
documents = loader.load_and_split("path/to/file.pdf")
```

### Embedding Models

```python
from config import EmbeddingConfig
from utils import get_embedding_model

config = EmbeddingConfig.from_env()
embedding = get_embedding_model(config)
```

### Vector Stores

```python
from config import VectorStoreConfig
from utils import get_embedding_model
from vectorstores import create_vector_store

embedding_config = EmbeddingConfig.from_env()
embedding = get_embedding_model(embedding_config)

vector_config = VectorStoreConfig.from_env()
vector_store = create_vector_store(vector_config, embedding)

# Add documents
vector_store.add_documents(documents)

# Search
results = vector_store.similarity_search("query", k=5)
```

## Development

### Adding a New Vector Store

1. Create a new file in `vectorstores/` (e.g., `my_store.py`)
2. Inherit from `BaseVectorStore`
3. Implement `add_documents()` and `similarity_search()`
4. Add to factory in `vectorstores/factory.py`

Example:

```python
from .base_store import BaseVectorStore

class MyVectorStore(BaseVectorStore):
    def __init__(self, embedding, **kwargs):
        super().__init__(embedding)
        # Initialize your store
    
    def add_documents(self, documents):
        # Implementation
        pass
    
    def similarity_search(self, query, k=4, **kwargs):
        # Implementation
        pass
```

### Running Tests

```bash
# Install test dependencies
pip install pytest pytest-cov

# Run tests
pytest tests/
```

## Troubleshooting

### ChromaDB Issues

If you encounter ChromaDB errors, try:
```bash
pip install --upgrade chromadb langchain-chroma
```

### Ollama Connection Issues

Ensure Ollama is running:
```bash
ollama serve
```

### Import Errors

Make sure you're in the project root and virtual environment is activated:
```bash
source .venv/bin/activate  # On Windows: .venv\Scripts\activate
```

## Contributing

Contributions are welcome! Please:

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests if applicable
5. Submit a pull request

## License

MIT License - see LICENSE file for details

## Acknowledgments

- Built with [LangChain](https://github.com/langchain-ai/langchain)
- Supports [OpenAI](https://openai.com/) and [Ollama](https://ollama.ai/)
- Vector stores: [ChromaDB](https://www.trychroma.com/), [Pinecone](https://www.pinecone.io/)
