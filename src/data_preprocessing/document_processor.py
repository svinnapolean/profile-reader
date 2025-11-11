"""
Advanced Document Processing System with LangChain Integration
Enhanced version of document_reader_demo.py with LangChain components
"""

import os
import logging
from pathlib import Path
from typing import Dict, List, Optional, Any, Union
from dataclasses import dataclass
from enum import Enum

# Document Processing Libraries
import fitz  # PyMuPDF
import pdfplumber
from docx import Document
import docx2txt

# LangChain Components
from langchain_core.documents import Document as LangChainDocument
from langchain_community.document_loaders import (
    PyMuPDFLoader,
    UnstructuredPDFLoader,
    Docx2txtLoader,
    TextLoader
)
from langchain_text_splitters import (
    RecursiveCharacterTextSplitter,
    TokenTextSplitter,
    MarkdownTextSplitter
)
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma

# ML and Processing
import pandas as pd
import numpy as np
from sentence_transformers import SentenceTransformer

# Logging setup
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class DocumentType(Enum):
    """Supported document types for resume processing"""
    PDF = "pdf"
    DOCX = "docx"
    DOC = "doc"
    TXT = "txt"
    
@dataclass
class ExtractionResult:
    """Structured result from document extraction"""
    file_path: str
    document_type: DocumentType
    raw_text: str
    structured_sections: Dict[str, str]
    metadata: Dict[str, Any]
    langchain_documents: List[LangChainDocument]
    extraction_method: str
    success: bool
    error_message: Optional[str] = None

class ResumeDocumentProcessor:
    """
    Advanced document processor specifically designed for resumes
    Integrates LangChain components for enhanced document processing
    """
    
    def __init__(self, 
                 vector_store_path: str = "./chroma_db",
                 embedding_model: str = "all-MiniLM-L6-v2"):
        """
        Initialize the document processor
        
        Args:
            vector_store_path: Path to store vector embeddings
            embedding_model: HuggingFace embedding model name
        """
        self.vector_store_path = vector_store_path
        self.embedding_model_name = embedding_model
        
        # Initialize embeddings
        self.embeddings = HuggingFaceEmbeddings(
            model_name=embedding_model,
            model_kwargs={'device': 'cpu'}  # Use CPU for compatibility
        )
        
        # Initialize text splitters
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=200,
            separators=["\n\n", "\n", ". ", " ", ""]
        )
        
        self.resume_splitter = RecursiveCharacterTextSplitter(
            chunk_size=500,
            chunk_overlap=100,
            separators=[
                "\n\nEXPERIENCE", "\n\nEDUCATION", "\n\nSKILLS",
                "\n\nPROJECTS", "\n\nCERTIFICATIONS",
                "\n\n", "\n", ". ", " ", ""
            ]
        )
        
        # Vector store for similar resume matching
        self.vector_store = None
        
        # Resume section patterns
        self.section_patterns = {
            'contact': ['email', 'phone', 'address', 'linkedin', 'github'],
            'summary': ['summary', 'objective', 'profile'],
            'experience': ['experience', 'work', 'employment', 'career'],
            'education': ['education', 'academic', 'degree', 'university', 'college'],
            'skills': ['skills', 'technical', 'programming', 'technologies'],
            'projects': ['projects', 'portfolio', 'work samples'],
            'certifications': ['certifications', 'certificates', 'licenses']
        }
    
    def process_document(self, file_path: str) -> ExtractionResult:
        """
        Process a single document using LangChain loaders and custom extraction
        
        Args:
            file_path: Path to the document file
            
        Returns:
            ExtractionResult with processed information
        """
        try:
            file_path = Path(file_path)
            if not file_path.exists():
                return ExtractionResult(
                    file_path=str(file_path),
                    document_type=DocumentType.PDF,  # Default
                    raw_text="",
                    structured_sections={},
                    metadata={},
                    langchain_documents=[],
                    extraction_method="none",
                    success=False,
                    error_message=f"File not found: {file_path}"
                )
            
            # Determine document type
            doc_type = self._get_document_type(file_path)
            
            # Extract using LangChain loaders first
            langchain_docs = self._extract_with_langchain(file_path, doc_type)
            
            # Extract with custom methods for better structure
            raw_text, custom_metadata = self._extract_with_custom_methods(file_path, doc_type)
            
            # Structure the content into resume sections
            structured_sections = self._structure_resume_content(raw_text)
            
            # Combine metadata
            combined_metadata = {
                **custom_metadata,
                'file_size': file_path.stat().st_size,
                'processing_timestamp': pd.Timestamp.now(),
                'sections_found': list(structured_sections.keys())
            }
            
            return ExtractionResult(
                file_path=str(file_path),
                document_type=doc_type,
                raw_text=raw_text,
                structured_sections=structured_sections,
                metadata=combined_metadata,
                langchain_documents=langchain_docs,
                extraction_method="hybrid_langchain_custom",
                success=True
            )
            
        except Exception as e:
            logger.error(f"Error processing document {file_path}: {str(e)}")
            return ExtractionResult(
                file_path=str(file_path),
                document_type=DocumentType.PDF,  # Default
                raw_text="",
                structured_sections={},
                metadata={},
                langchain_documents=[],
                extraction_method="none",
                success=False,
                error_message=str(e)
            )
    
    def _get_document_type(self, file_path: Path) -> DocumentType:
        """Determine document type from file extension"""
        suffix = file_path.suffix.lower()
        if suffix == '.pdf':
            return DocumentType.PDF
        elif suffix == '.docx':
            return DocumentType.DOCX
        elif suffix == '.doc':
            return DocumentType.DOC
        elif suffix == '.txt':
            return DocumentType.TXT
        else:
            return DocumentType.TXT  # Default fallback
    
    def _extract_with_langchain(self, file_path: Path, doc_type: DocumentType) -> List[LangChainDocument]:
        """Extract document content using LangChain loaders"""
        try:
            if doc_type == DocumentType.PDF:
                # Try PyMuPDF loader first
                try:
                    loader = PyMuPDFLoader(str(file_path))
                    documents = loader.load()
                except Exception:
                    # Fallback to unstructured loader
                    loader = UnstructuredPDFLoader(str(file_path))
                    documents = loader.load()
                    
            elif doc_type == DocumentType.DOCX:
                loader = Docx2txtLoader(str(file_path))
                documents = loader.load()
                
            elif doc_type in [DocumentType.DOC, DocumentType.TXT]:
                loader = TextLoader(str(file_path), encoding='utf-8')
                documents = loader.load()
                
            else:
                documents = []
            
            # Split documents into chunks for better processing
            if documents:
                split_docs = self.resume_splitter.split_documents(documents)
                return split_docs
            
            return documents
            
        except Exception as e:
            logger.warning(f"LangChain extraction failed for {file_path}: {str(e)}")
            return []
    
    def _extract_with_custom_methods(self, file_path: Path, doc_type: DocumentType) -> tuple[str, Dict[str, Any]]:
        """Extract using custom methods for enhanced accuracy"""
        text = ""
        metadata = {}
        
        try:
            if doc_type == DocumentType.PDF:
                text, metadata = self._extract_pdf_custom(file_path)
            elif doc_type == DocumentType.DOCX:
                text, metadata = self._extract_docx_custom(file_path)
            elif doc_type == DocumentType.TXT:
                with open(file_path, 'r', encoding='utf-8') as f:
                    text = f.read()
                metadata = {'method': 'text_file'}
            
        except Exception as e:
            logger.warning(f"Custom extraction failed for {file_path}: {str(e)}")
        
        return text, metadata
    
    def _extract_pdf_custom(self, file_path: Path) -> tuple[str, Dict[str, Any]]:
        """Enhanced PDF extraction with multiple methods"""
        text_content = []
        metadata = {'pages': 0, 'extraction_method': 'hybrid'}
        
        # Method 1: pdfplumber for better structure preservation
        try:
            with pdfplumber.open(file_path) as pdf:
                metadata['pages'] = len(pdf.pages)
                for page_num, page in enumerate(pdf.pages):
                    page_text = page.extract_text()
                    if page_text:
                        # Preserve page structure
                        text_content.append(f"--- PAGE {page_num + 1} ---\n{page_text}\n")
                        
                    # Extract tables if present
                    tables = page.extract_tables()
                    if tables:
                        for table in tables:
                            table_text = "\n".join([" | ".join(row) for row in table if row])
                            text_content.append(f"[TABLE]\n{table_text}\n[/TABLE]\n")
                            
                metadata['extraction_method'] = 'pdfplumber'
                
        except Exception as e1:
            # Fallback to PyMuPDF
            try:
                doc = fitz.open(file_path)
                metadata['pages'] = len(doc)
                
                for page_num in range(len(doc)):
                    page = doc[page_num]
                    page_text = page.get_text()
                    if page_text:
                        text_content.append(f"--- PAGE {page_num + 1} ---\n{page_text}\n")
                
                doc.close()
                metadata['extraction_method'] = 'pymupdf'
                
            except Exception as e2:
                logger.error(f"Both PDF extraction methods failed: {e1}, {e2}")
                raise e2
        
        return '\n'.join(text_content), metadata
    
    def _extract_docx_custom(self, file_path: Path) -> tuple[str, Dict[str, Any]]:
        """Enhanced DOCX extraction with structure preservation"""
        text_content = []
        metadata = {'paragraphs': 0, 'tables': 0, 'extraction_method': 'python-docx'}
        
        try:
            doc = Document(file_path)
            
            # Extract paragraphs with formatting
            for paragraph in doc.paragraphs:
                if paragraph.text.strip():
                    # Check if it's a heading
                    style = paragraph.style.name
                    if 'Heading' in style:
                        text_content.append(f"## {paragraph.text}")
                    else:
                        text_content.append(paragraph.text)
                    metadata['paragraphs'] += 1
            
            # Extract tables
            for table in doc.tables:
                metadata['tables'] += 1
                table_text = []
                for row in table.rows:
                    row_text = []
                    for cell in row.cells:
                        if cell.text.strip():
                            row_text.append(cell.text.strip())
                    if row_text:
                        table_text.append(" | ".join(row_text))
                
                if table_text:
                    text_content.append("[TABLE]")
                    text_content.extend(table_text)
                    text_content.append("[/TABLE]")
            
        except Exception as e:
            logger.warning(f"python-docx extraction failed, falling back to docx2txt: {e}")
            try:
                text = docx2txt.process(file_path)
                text_content = [text]
                metadata['extraction_method'] = 'docx2txt'
            except Exception as e2:
                raise e2
        
        return '\n'.join(text_content), metadata
    
    def _structure_resume_content(self, raw_text: str) -> Dict[str, str]:
        """
        Structure raw text into resume sections using pattern matching
        """
        sections = {}
        lines = raw_text.split('\n')
        current_section = 'general'
        current_content = []
        
        for line in lines:
            line_lower = line.lower().strip()
            
            # Check if line is a section header
            section_found = None
            for section_name, patterns in self.section_patterns.items():
                if any(pattern in line_lower for pattern in patterns):
                    if len(line_lower) < 50:  # Likely a header
                        section_found = section_name
                        break
            
            if section_found:
                # Save previous section
                if current_content:
                    sections[current_section] = '\n'.join(current_content).strip()
                
                # Start new section
                current_section = section_found
                current_content = [line]
            else:
                current_content.append(line)
        
        # Save last section
        if current_content:
            sections[current_section] = '\n'.join(current_content).strip()
        
        return sections
    
    def create_vector_store(self, documents: List[LangChainDocument]) -> Chroma:
        """
        Create or update vector store with processed documents
        """
        try:
            if self.vector_store is None:
                self.vector_store = Chroma.from_documents(
                    documents=documents,
                    embedding=self.embeddings,
                    persist_directory=self.vector_store_path
                )
            else:
                self.vector_store.add_documents(documents)
            
            # Persist the vector store
            self.vector_store.persist()
            logger.info(f"Vector store updated with {len(documents)} documents")
            
            return self.vector_store
            
        except Exception as e:
            logger.error(f"Error creating vector store: {e}")
            raise e
    
    def find_similar_resumes(self, query_text: str, k: int = 5) -> List[LangChainDocument]:
        """
        Find similar resumes using vector similarity search
        """
        if self.vector_store is None:
            logger.warning("Vector store not initialized")
            return []
        
        try:
            similar_docs = self.vector_store.similarity_search(query_text, k=k)
            return similar_docs
        except Exception as e:
            logger.error(f"Error finding similar resumes: {e}")
            return []
    
    def batch_process_directory(self, directory_path: str) -> List[ExtractionResult]:
        """
        Process all resumes in a directory
        """
        directory = Path(directory_path)
        if not directory.exists():
            logger.error(f"Directory not found: {directory_path}")
            return []
        
        results = []
        all_documents = []
        
        # Supported file extensions
        supported_extensions = {'.pdf', '.docx', '.doc', '.txt'}
        
        for file_path in directory.rglob('*'):
            if file_path.suffix.lower() in supported_extensions:
                logger.info(f"Processing: {file_path}")
                result = self.process_document(str(file_path))
                results.append(result)
                
                # Collect documents for vector store
                if result.success and result.langchain_documents:
                    all_documents.extend(result.langchain_documents)
        
        # Create vector store with all processed documents
        if all_documents:
            try:
                self.create_vector_store(all_documents)
                logger.info(f"Created vector store with {len(all_documents)} document chunks")
            except Exception as e:
                logger.error(f"Failed to create vector store: {e}")
        
        return results

# Example usage and testing
if __name__ == "__main__":
    # Initialize the processor
    processor = ResumeDocumentProcessor(
        vector_store_path="./data/chroma_db",
        embedding_model="all-MiniLM-L6-v2"
    )
    
    print("Resume Document Processor initialized successfully!")
    print(f"Supported document types: {[dt.value for dt in DocumentType]}")
    print(f"Vector store path: {processor.vector_store_path}")
    print(f"Embedding model: {processor.embedding_model_name}")
    
    # Test with development folder if it exists
    dev_folder = "./data/samples"
    if Path(dev_folder).exists():
        print(f"\nProcessing development samples from: {dev_folder}")
        results = processor.batch_process_directory(dev_folder)
        print(f"Processed {len(results)} documents")
        
        for result in results:
            if result.success:
                print(f"✅ {result.file_path}: {len(result.structured_sections)} sections found")
            else:
                print(f"❌ {result.file_path}: {result.error_message}")
    else:
        print(f"\nDevelopment folder not found: {dev_folder}")
        print("Place sample resumes in the data/samples folder for testing")