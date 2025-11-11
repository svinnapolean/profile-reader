"""
Configuration settings for the Resume Information Extraction System
"""

import os
from pathlib import Path
from typing import Dict, List, Any

# Project structure
PROJECT_ROOT = Path(__file__).parent.parent
DATA_DIR = PROJECT_ROOT / "data"
SRC_DIR = PROJECT_ROOT / "src"
MODELS_DIR = PROJECT_ROOT / "models"
CONFIG_DIR = PROJECT_ROOT / "config"

# Data paths
RAW_RESUMES_DIR = DATA_DIR / "raw_resumes"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
SAMPLES_DIR = DATA_DIR / "samples"

# Model configurations
EMBEDDING_MODELS = {
    'default': 'all-MiniLM-L6-v2',
    'large': 'all-mpnet-base-v2',
    'multilingual': 'paraphrase-multilingual-MiniLM-L12-v2'
}

LANGUAGE_MODELS = {
    'base': 'distilbert-base-uncased',
    'large': 'bert-base-uncased',
    'resume_specific': 'microsoft/DialoGPT-medium'  # Can be fine-tuned
}

# Document processing settings
DOCUMENT_PROCESSING = {
    'chunk_size': 1000,
    'chunk_overlap': 200,
    'max_file_size_mb': 50,
    'supported_formats': ['.pdf', '.docx', '.doc', '.txt'],
    'ocr_enabled': True,
    'extract_tables': True,
    'preserve_formatting': True
}

# Resume section patterns for extraction
RESUME_SECTIONS = {
    'personal_info': {
        'patterns': ['contact', 'personal', 'information', 'details'],
        'fields': ['name', 'email', 'phone', 'address', 'linkedin', 'github', 'portfolio']
    },
    'summary': {
        'patterns': ['summary', 'objective', 'profile', 'about', 'overview'],
        'fields': ['career_objective', 'professional_summary']
    },
    'experience': {
        'patterns': ['experience', 'work', 'employment', 'career', 'professional', 'history'],
        'fields': ['job_title', 'company', 'location', 'dates', 'responsibilities', 'achievements']
    },
    'education': {
        'patterns': ['education', 'academic', 'degree', 'university', 'college', 'school'],
        'fields': ['degree', 'institution', 'graduation_date', 'gpa', 'relevant_courses']
    },
    'skills': {
        'patterns': ['skills', 'technical', 'programming', 'technologies', 'tools', 'competencies'],
        'fields': ['programming_languages', 'frameworks', 'tools', 'soft_skills', 'certifications']
    },
    'projects': {
        'patterns': ['projects', 'portfolio', 'work samples', 'personal projects'],
        'fields': ['project_name', 'description', 'technologies', 'role', 'outcomes', 'links']
    },
    'certifications': {
        'patterns': ['certifications', 'certificates', 'licenses', 'credentials'],
        'fields': ['certification_name', 'issuing_organization', 'date_obtained', 'expiry_date']
    }
}

# Technology extraction patterns
TECHNOLOGY_PATTERNS = {
    'programming_languages': [
        'python', 'java', 'javascript', 'typescript', 'c++', 'c#', 'go', 'rust',
        'php', 'ruby', 'swift', 'kotlin', 'scala', 'r', 'matlab', 'sql'
    ],
    'web_frameworks': [
        'react', 'angular', 'vue', 'django', 'flask', 'fastapi', 'express',
        'spring', 'asp.net', 'laravel', 'rails', 'nextjs', 'nuxt'
    ],
    'databases': [
        'mysql', 'postgresql', 'mongodb', 'redis', 'elasticsearch', 'sqlite',
        'oracle', 'sql server', 'cassandra', 'dynamodb', 'firebase'
    ],
    'cloud_platforms': [
        'aws', 'azure', 'gcp', 'google cloud', 'heroku', 'digitalocean',
        'kubernetes', 'docker', 'terraform', 'ansible'
    ],
    'ml_ai_tools': [
        'tensorflow', 'pytorch', 'scikit-learn', 'pandas', 'numpy',
        'jupyter', 'keras', 'opencv', 'nltk', 'spacy', 'transformers'
    ]
}

# Unsupervised learning configurations
UNSUPERVISED_CONFIG = {
    'clustering': {
        'algorithms': ['kmeans', 'dbscan', 'hierarchical', 'gaussian_mixture'],
        'default_clusters': 10,
        'min_cluster_size': 5,
        'eps': 0.5,
        'min_samples': 5
    },
    'dimensionality_reduction': {
        'methods': ['pca', 'umap', 'tsne'],
        'n_components': 2,
        'random_state': 42
    },
    'embeddings': {
        'sentence_transformer_model': 'all-MiniLM-L6-v2',
        'max_sequence_length': 512,
        'batch_size': 32
    }
}

# Model training configurations
TRAINING_CONFIG = {
    'model_architecture': {
        'base_model': 'distilbert-base-uncased',
        'num_labels': 50,  # Adjust based on entity types
        'hidden_size': 768,
        'num_attention_heads': 12,
        'num_hidden_layers': 6
    },
    'training_params': {
        'learning_rate': 2e-5,
        'batch_size': 16,
        'num_epochs': 10,
        'warmup_steps': 500,
        'weight_decay': 0.01,
        'gradient_accumulation_steps': 1
    },
    'evaluation': {
        'validation_split': 0.2,
        'test_split': 0.1,
        'metrics': ['precision', 'recall', 'f1', 'accuracy'],
        'early_stopping_patience': 3
    }
}

# API configuration
API_CONFIG = {
    'host': '0.0.0.0',
    'port': 8000,
    'workers': 4,
    'max_upload_size': 50 * 1024 * 1024,  # 50MB
    'allowed_extensions': ['.pdf', '.docx', '.doc', '.txt'],
    'rate_limiting': {
        'requests_per_minute': 60,
        'requests_per_hour': 1000
    }
}

# Vector store configuration
VECTOR_STORE_CONFIG = {
    'provider': 'chroma',  # 'chroma', 'faiss', 'pinecone'
    'collection_name': 'resume_embeddings',
    'persist_directory': str(DATA_DIR / 'vector_store'),
    'similarity_search': {
        'top_k': 10,
        'score_threshold': 0.7
    }
}

# Logging configuration
LOGGING_CONFIG = {
    'level': 'INFO',
    'format': '%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    'file_path': str(PROJECT_ROOT / 'logs' / 'application.log'),
    'max_file_size': 10 * 1024 * 1024,  # 10MB
    'backup_count': 5
}

# Environment-specific overrides
def get_config_for_environment(env: str = 'development') -> Dict[str, Any]:
    """Get configuration based on environment"""
    base_config = {
        'project_root': PROJECT_ROOT,
        'data_dir': DATA_DIR,
        'models_dir': MODELS_DIR,
        'embedding_models': EMBEDDING_MODELS,
        'document_processing': DOCUMENT_PROCESSING,
        'resume_sections': RESUME_SECTIONS,
        'technology_patterns': TECHNOLOGY_PATTERNS,
        'unsupervised_config': UNSUPERVISED_CONFIG,
        'training_config': TRAINING_CONFIG,
        'api_config': API_CONFIG,
        'vector_store_config': VECTOR_STORE_CONFIG,
        'logging_config': LOGGING_CONFIG
    }
    
    if env == 'development':
        # Development overrides
        base_config['api_config']['port'] = 8001
        base_config['logging_config']['level'] = 'DEBUG'
        base_config['training_config']['training_params']['num_epochs'] = 3
        
    elif env == 'production':
        # Production overrides
        base_config['api_config']['workers'] = 8
        base_config['logging_config']['level'] = 'WARNING'
        base_config['training_config']['training_params']['batch_size'] = 32
        
    elif env == 'testing':
        # Testing overrides
        base_config['api_config']['port'] = 8002
        base_config['training_config']['training_params']['num_epochs'] = 1
        base_config['vector_store_config']['persist_directory'] = str(DATA_DIR / 'test_vector_store')
    
    return base_config

# Create directories if they don't exist
def ensure_directories():
    """Ensure all required directories exist"""
    directories = [
        DATA_DIR, RAW_RESUMES_DIR, PROCESSED_DATA_DIR, SAMPLES_DIR,
        MODELS_DIR, PROJECT_ROOT / 'logs',
        Path(VECTOR_STORE_CONFIG['persist_directory'])
    ]
    
    for directory in directories:
        directory.mkdir(parents=True, exist_ok=True)
        
if __name__ == "__main__":
    ensure_directories()
    print("Configuration loaded successfully!")
    print(f"Project root: {PROJECT_ROOT}")
    print(f"Data directory: {DATA_DIR}")
    print(f"Models directory: {MODELS_DIR}")
    