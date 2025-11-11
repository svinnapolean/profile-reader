#!/usr/bin/env python3
"""
Setup script for Profile Reader - Resume Information Extraction System
"""

from setuptools import setup, find_packages
import os

# Read README for long description
def read_readme():
    with open("README.md", "r", encoding="utf-8") as fh:
        return fh.read()

# Read requirements
def read_requirements():
    with open("requirements.txt", "r", encoding="utf-8") as fh:
        return [line.strip() for line in fh if line.strip() and not line.startswith("#")]

setup(
    name="profile-reader",
    version="1.0.0",
    author="Vincent Susai",
    author_email="svinnapolean@yahoo.co.in",
    description="Advanced Resume Information Extraction System with Custom miniLM and Unsupervised Learning",
    long_description=read_readme(),
    long_description_content_type="text/markdown",
    url="https://github.com/svinnapolean/profile-reader",
    packages=find_packages(where="src"),
    package_dir={"": "src"},
    classifiers=[
        "Development Status :: 4 - Beta",
        "Intended Audience :: Developers",
        "Intended Audience :: Science/Research",
        "License :: OSI Approved :: MIT License",
        "Operating System :: OS Independent",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.8",
        "Programming Language :: Python :: 3.9",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
        "Topic :: Text Processing :: Linguistic",
    ],
    python_requires=">=3.8",
    install_requires=read_requirements(),
    extras_require={
        "dev": [
            "pytest>=6.0",
            "pytest-cov>=2.0",
            "black>=21.0",
            "isort>=5.0",
            "flake8>=3.8",
        ],
        "notebook": [
            "jupyter>=1.0",
            "ipython>=7.0",
            "matplotlib>=3.3",
            "seaborn>=0.11",
        ],
    },
    entry_points={
        "console_scripts": [
            "profile-reader=complete_pipeline:main",
        ],
    },
    include_package_data=True,
    package_data={
        "": ["*.md", "*.txt", "*.json"],
    },
    keywords=[
        "resume", "nlp", "information-extraction", "transformer", 
        "langchain", "unsupervised-learning", "clustering", 
        "document-processing", "ai", "machine-learning"
    ],
    project_urls={
        "Bug Reports": "https://github.com/svinnapolean/profile-reader/issues",
        "Source": "https://github.com/svinnapolean/profile-reader",
        "Documentation": "https://github.com/svinnapolean/profile-reader/blob/main/README.md",
    },
)