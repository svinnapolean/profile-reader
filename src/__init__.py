"""
Profile Reader - Resume Information Extraction System

A comprehensive system for extracting structured information from resumes using
advanced NLP techniques, custom miniLM architecture, and unsupervised learning.

Author: Profile Reader Team
License: MIT
"""

__version__ = "1.0.0"
__author__ = "Profile Reader Team"
__email__ = "contact@profile-reader.com"

# Main components
from .data_preprocessing.document_processor import ResumeDocumentProcessor
from .langchain_components.extraction_chains import ResumeExtractionChains
from .model.mini_lm import ResumeMiniLM, get_model_config
from .model.unsupervised_trainer import UnsupervisedResumeTrainer

__all__ = [
    "ResumeDocumentProcessor",
    "ResumeExtractionChains", 
    "ResumeMiniLM",
    "get_model_config",
    "UnsupervisedResumeTrainer",
]