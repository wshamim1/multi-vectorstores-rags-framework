"""PDF document loader with text splitting capabilities."""
from typing import List
from pathlib import Path
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from utils.logger import get_logger

logger = get_logger(__name__)

class PDFLoader:
    """Load and split PDF documents into chunks.
    
    This class handles PDF loading and text splitting with configurable
    chunk sizes and overlap for optimal retrieval performance.
    Supports multiple PDF loading strategies for compatibility.
    """

    def __init__(self, chunk_size: int = 1000, chunk_overlap: int = 200):
        """Initialize PDF loader.
        
        Args:
            chunk_size: Maximum size of each text chunk
            chunk_overlap: Number of characters to overlap between chunks
        """
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        logger.info(
            f"Initialized PDFLoader with chunk_size={chunk_size}, "
            f"chunk_overlap={chunk_overlap}"
        )

    def _load_with_pypdf(self, pdf_path: str) -> List[Document]:
        """Load PDF using PyPDFLoader (primary method).
        
        Args:
            pdf_path: Path to the PDF file
        
        Returns:
            List of Document objects
        """
        from langchain_community.document_loaders import PyPDFLoader
        
        loader = PyPDFLoader(str(pdf_path))
        return loader.load()

    def _load_with_pypdf2(self, pdf_path: str) -> List[Document]:
        """Load PDF using PyPDF2 directly (fallback method).
        
        Args:
            pdf_path: Path to the PDF file
        
        Returns:
            List of Document objects
        """
        import PyPDF2
        
        documents = []
        with open(pdf_path, 'rb') as file:
            pdf_reader = PyPDF2.PdfReader(file)
            for page_num, page in enumerate(pdf_reader.pages):
                try:
                    text = page.extract_text()
                    if text.strip():  # Only add non-empty pages
                        doc = Document(
                            page_content=text,
                            metadata={
                                "source": str(pdf_path),
                                "page": page_num + 1
                            }
                        )
                        documents.append(doc)
                except Exception as e:
                    logger.warning(f"Error extracting page {page_num + 1}: {e}")
                    continue
        
        return documents

    def _load_with_pdfplumber(self, pdf_path: str) -> List[Document]:
        """Load PDF using pdfplumber (alternative fallback).
        
        Args:
            pdf_path: Path to the PDF file
        
        Returns:
            List of Document objects
        """
        import pdfplumber
        
        documents = []
        with pdfplumber.open(pdf_path) as pdf:
            for page_num, page in enumerate(pdf.pages):
                try:
                    text = page.extract_text()
                    if text and text.strip():
                        doc = Document(
                            page_content=text,
                            metadata={
                                "source": str(pdf_path),
                                "page": page_num + 1
                            }
                        )
                        documents.append(doc)
                except Exception as e:
                    logger.warning(f"Error extracting page {page_num + 1}: {e}")
                    continue
        
        return documents

    def load_and_split(self, pdf_path: str) -> List[Document]:
        """Load a PDF file and split it into chunks.
        
        Tries multiple loading strategies for maximum compatibility:
        1. PyPDFLoader (langchain default)
        2. PyPDF2 (direct extraction)
        3. pdfplumber (if installed)
        
        Args:
            pdf_path: Path to the PDF file
        
        Returns:
            List of Document objects with split text
        
        Raises:
            FileNotFoundError: If PDF file doesn't exist
            Exception: If all PDF loading methods fail
        """
        path = Path(pdf_path)
        
        if not path.exists():
            logger.error(f"PDF file not found: {pdf_path}")
            raise FileNotFoundError(f"PDF file not found: {pdf_path}")
        
        if not path.suffix.lower() == '.pdf':
            logger.warning(f"File may not be a PDF: {pdf_path}")
        
        docs = None
        errors = []
        
        # Try PyPDFLoader first
        try:
            logger.info(f"Loading PDF with PyPDFLoader: {pdf_path}")
            docs = self._load_with_pypdf(str(path))
            logger.info(f"✓ Loaded {len(docs)} pages with PyPDFLoader")
        except Exception as e:
            error_msg = f"PyPDFLoader failed: {e}"
            logger.warning(error_msg)
            errors.append(error_msg)
        
        # Try PyPDF2 as fallback
        if docs is None:
            try:
                logger.info("Trying PyPDF2 as fallback...")
                docs = self._load_with_pypdf2(str(path))
                logger.info(f"✓ Loaded {len(docs)} pages with PyPDF2")
            except Exception as e:
                error_msg = f"PyPDF2 failed: {e}"
                logger.warning(error_msg)
                errors.append(error_msg)
        
        # Try pdfplumber as last resort
        if docs is None:
            try:
                logger.info("Trying pdfplumber as last resort...")
                docs = self._load_with_pdfplumber(str(path))
                logger.info(f"✓ Loaded {len(docs)} pages with pdfplumber")
            except ImportError:
                error_msg = "pdfplumber not installed (optional)"
                logger.info(error_msg)
                errors.append(error_msg)
            except Exception as e:
                error_msg = f"pdfplumber failed: {e}"
                logger.warning(error_msg)
                errors.append(error_msg)
        
        # If all methods failed
        if docs is None or len(docs) == 0:
            error_summary = "\n".join(errors)
            logger.error(f"All PDF loading methods failed:\n{error_summary}")
            raise Exception(
                f"Failed to load PDF with all available methods. "
                f"Errors:\n{error_summary}"
            )
        
        # Split documents
        try:
            splitter = RecursiveCharacterTextSplitter(
                chunk_size=self.chunk_size,
                chunk_overlap=self.chunk_overlap,
                length_function=len,
                is_separator_regex=False,
            )
            
            split_docs = splitter.split_documents(docs)
            logger.info(f"✓ Split into {len(split_docs)} chunks")
            
            return split_docs
        
        except Exception as e:
            logger.error(f"Error splitting documents: {e}")
            raise

