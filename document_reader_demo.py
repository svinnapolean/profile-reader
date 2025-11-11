"""
Document Reading Libraries Demo
Alternative to textract for reading PDF, DOC, DOCX files

This demonstrates what "Fix document reading libraries" task means.
Instead of using textract (which failed to install), we use specific libraries for each format.
"""

import os
from typing import Dict, List, Optional

# PDF Reading Libraries
try:
    import fitz  # PyMuPDF
    import pdfplumber
    PDF_AVAILABLE = True
except ImportError:
    PDF_AVAILABLE = False

# DOCX Reading Libraries  
try:
    from docx import Document  # python-docx
    import docx2txt
    DOCX_AVAILABLE = True
except ImportError:
    DOCX_AVAILABLE = False

class DocumentReader:
    """
    Universal document reader using multiple libraries
    This replaces textract functionality
    """
    
    def __init__(self):
        self.supported_formats = []
        if PDF_AVAILABLE:
            self.supported_formats.extend(['.pdf'])
        if DOCX_AVAILABLE:
            self.supported_formats.extend(['.docx', '.doc'])
    
    def read_document(self, file_path: str) -> Dict[str, any]:
        """
        Read document and extract text based on file extension
        """
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"File not found: {file_path}")
        
        file_ext = os.path.splitext(file_path)[1].lower()
        
        result = {
            'file_path': file_path,
            'file_type': file_ext,
            'text_content': '',
            'metadata': {},
            'extraction_method': ''
        }
        
        try:
            if file_ext == '.pdf':
                result.update(self._read_pdf(file_path))
            elif file_ext == '.docx':
                result.update(self._read_docx(file_path))
            elif file_ext == '.doc':
                result.update(self._read_doc(file_path))
            else:
                raise ValueError(f"Unsupported file format: {file_ext}")
                
        except Exception as e:
            result['error'] = str(e)
            result['text_content'] = ''
        
        return result
    
    def _read_pdf(self, file_path: str) -> Dict[str, any]:
        """Read PDF using multiple methods for better accuracy"""
        
        # Method 1: Try pdfplumber (better for tables and structured text)
        try:
            text_content = []
            metadata = {}
            
            with pdfplumber.open(file_path) as pdf:
                metadata['pages'] = len(pdf.pages)
                metadata['pdf_metadata'] = pdf.metadata
                
                for page_num, page in enumerate(pdf.pages):
                    page_text = page.extract_text()
                    if page_text:
                        text_content.append(f"=== PAGE {page_num + 1} ===\n{page_text}\n")
            
            return {
                'text_content': '\n'.join(text_content),
                'metadata': metadata,
                'extraction_method': 'pdfplumber'
            }
            
        except Exception as e1:
            # Method 2: Fallback to PyMuPDF
            try:
                doc = fitz.open(file_path)
                text_content = []
                metadata = {'pages': len(doc)}
                
                for page_num in range(len(doc)):
                    page = doc[page_num]
                    page_text = page.get_text()
                    if page_text:
                        text_content.append(f"=== PAGE {page_num + 1} ===\n{page_text}\n")
                
                doc.close()
                
                return {
                    'text_content': '\n'.join(text_content),
                    'metadata': metadata,
                    'extraction_method': 'PyMuPDF'
                }
                
            except Exception as e2:
                raise Exception(f"PDF reading failed with both methods: {str(e1)}, {str(e2)}")
    
    def _read_docx(self, file_path: str) -> Dict[str, any]:
        """Read DOCX using multiple methods"""
        
        # Method 1: Try python-docx (preserves formatting info)
        try:
            doc = Document(file_path)
            text_content = []
            metadata = {'paragraphs': 0, 'tables': 0}
            
            # Extract paragraphs
            for paragraph in doc.paragraphs:
                if paragraph.text.strip():
                    text_content.append(paragraph.text)
                    metadata['paragraphs'] += 1
            
            # Extract tables
            for table in doc.tables:
                metadata['tables'] += 1
                for row in table.rows:
                    row_text = []
                    for cell in row.cells:
                        if cell.text.strip():
                            row_text.append(cell.text)
                    if row_text:
                        text_content.append(' | '.join(row_text))
            
            return {
                'text_content': '\n'.join(text_content),
                'metadata': metadata,
                'extraction_method': 'python-docx'
            }
            
        except Exception as e1:
            # Method 2: Fallback to docx2txt (simple text extraction)
            try:
                text_content = docx2txt.process(file_path)
                
                return {
                    'text_content': text_content,
                    'metadata': {'extraction_method': 'simple'},
                    'extraction_method': 'docx2txt'
                }
                
            except Exception as e2:
                raise Exception(f"DOCX reading failed: {str(e1)}, {str(e2)}")
    
    def _read_doc(self, file_path: str) -> Dict[str, any]:
        """Read legacy DOC files (limited support)"""
        # For DOC files, we'd typically need antiword or LibreOffice
        # For now, return a placeholder
        return {
            'text_content': '',
            'metadata': {'note': 'DOC format requires additional system tools'},
            'extraction_method': 'not_implemented',
            'error': 'Legacy DOC format not fully supported. Convert to DOCX first.'
        }

# Demo usage
if __name__ == "__main__":
    reader = DocumentReader()
    print(f"Supported formats: {reader.supported_formats}")
    print(f"PDF support: {PDF_AVAILABLE}")
    print(f"DOCX support: {DOCX_AVAILABLE}")
    
    # This is what replaces textract functionality
    print("\nThis DocumentReader class replaces textract functionality")
    print("It uses multiple specialized libraries instead of one universal library")