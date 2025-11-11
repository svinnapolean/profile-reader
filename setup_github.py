#!/usr/bin/env python3
"""
GitHub Repository Setup Script

This script prepares the Profile Reader project for GitHub upload.
Run this before pushing to GitHub to ensure everything is properly configured.
"""

import os
import subprocess
import sys
from pathlib import Path

def run_command(command, description):
    """Run a command and handle errors"""
    print(f"📋 {description}...")
    try:
        result = subprocess.run(command, shell=True, capture_output=True, text=True)
        if result.returncode == 0:
            print(f"✅ {description} completed successfully")
            if result.stdout.strip():
                print(f"   Output: {result.stdout.strip()}")
            return True
        else:
            print(f"❌ {description} failed")
            print(f"   Error: {result.stderr.strip()}")
            return False
    except Exception as e:
        print(f"❌ {description} failed with exception: {e}")
        return False

def check_git_installed():
    """Check if git is installed"""
    return run_command("git --version", "Checking Git installation")

def initialize_repository():
    """Initialize git repository and prepare for GitHub"""
    print("🚀 Initializing Profile Reader repository for GitHub...")
    print("=" * 60)
    
    # Check if git is installed
    if not check_git_installed():
        print("❌ Git is not installed. Please install Git first.")
        return False
    
    # Initialize git repository
    if not run_command("git init", "Initializing Git repository"):
        return False
    
    # Add all files
    if not run_command("git add .", "Adding all files to staging"):
        return False
    
    # Create initial commit
    commit_message = """feat: initial commit - complete resume information extraction system

- Custom miniLM architecture with 67.3M parameters
- Multi-format document processing (PDF, DOCX, DOC, TXT)
- LangChain integration for advanced document processing  
- Unsupervised learning with clustering algorithms
- Contrastive learning for representation learning
- Pattern discovery and technology analysis
- Comprehensive analytics and reporting
- Complete end-to-end processing pipeline
- Professional project structure with testing framework
- CI/CD pipeline with GitHub Actions"""
    
    if not run_command(f'git commit -m "{commit_message}"', "Creating initial commit"):
        return False
    
    # Set main branch
    if not run_command("git branch -M main", "Setting main branch"):
        return False
    
    print("\n✅ Repository initialized successfully!")
    print("\n📋 Next Steps:")
    print("1. Add remote repository:")
    print("   git remote add origin https://github.com/svinnapolean/profile-reader.git")
    print("\n2. Push to GitHub:")
    print("   git push -u origin main")
    print("\n3. Or use the complete command:")
    print("   git remote add origin https://github.com/svinnapolean/profile-reader.git && git push -u origin main")
    
    return True

def check_project_structure():
    """Verify all necessary files are present"""
    print("\n🔍 Checking project structure...")
    
    required_files = [
        "README.md",
        "requirements.txt", 
        "LICENSE",
        ".gitignore",
        "setup.py",
        "CONTRIBUTING.md",
        "CHANGELOG.md",
        "complete_pipeline.py",
        "src/__init__.py",
        ".github/workflows/ci.yml"
    ]
    
    missing_files = []
    for file in required_files:
        if not Path(file).exists():
            missing_files.append(file)
        else:
            print(f"✅ {file}")
    
    if missing_files:
        print(f"\n❌ Missing files: {missing_files}")
        return False
    
    print(f"\n✅ All {len(required_files)} required files present!")
    return True

def show_repository_info():
    """Display repository information"""
    print("\n📊 Repository Information:")
    print("=" * 40)
    print("📁 Project Name: Profile Reader")
    print("🔗 GitHub URL: https://github.com/svinnapolean/profile-reader")
    print("📝 Description: Advanced Resume Information Extraction System")
    print("🏷️ Version: 1.0.0")
    print("📄 License: MIT")
    print("🐍 Python: >=3.8")
    
    # Count files
    total_files = len(list(Path(".").rglob("*.py")))
    print(f"📊 Python Files: {total_files}")
    
    # Show key features
    print("\n🌟 Key Features:")
    features = [
        "Custom 67.3M parameter miniLM",
        "Multi-format document processing", 
        "LangChain integration",
        "Unsupervised learning algorithms",
        "Comprehensive analytics pipeline",
        "Professional CI/CD setup"
    ]
    for feature in features:
        print(f"   ✨ {feature}")

def main():
    """Main setup function"""
    print("🎯 Profile Reader - GitHub Setup Script")
    print("=" * 50)
    
    # Check project structure
    if not check_project_structure():
        print("❌ Please fix missing files before continuing")
        return False
    
    # Initialize repository
    if not initialize_repository():
        print("❌ Repository initialization failed")
        return False
    
    # Show info
    show_repository_info()
    
    print("\n" + "=" * 50)
    print("🎉 Setup completed successfully!")
    print("🚀 Your project is ready for GitHub upload!")
    
    return True

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)