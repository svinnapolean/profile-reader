# Contributing to Profile Reader

We welcome contributions to the Profile Reader project! This document provides guidelines for contributing to the project.

**Project Maintainer**: Vincent Susai ([svinnapolean@yahoo.co.in](mailto:svinnapolean@yahoo.co.in))  
**GitHub**: [https://github.com/svinnapolean](https://github.com/svinnapolean)  
**LinkedIn**: [https://linkedin.com/in/vincent-susai](https://linkedin.com/in/vincent-susai)

## Development Setup

1. **Clone the repository**
   ```bash
   git clone https://github.com/svinnapolean/profile-reader.git
   cd profile-reader
   ```

2. **Create virtual environment**
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```

3. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

4. **Run tests**
   ```bash
   pytest tests/
   ```

## Project Structure

```
profile-reader/
├── 📁 src/
│   ├── 📁 data_preprocessing/     # Document processing
│   ├── 📁 langchain_components/   # LangChain integration
│   ├── 📁 model/                  # Custom miniLM architecture
│   └── 📁 utils/                  # Utility functions
├── 📁 tests/                      # Test suite
├── 📁 notebooks/                  # Jupyter notebooks
├── 📁 data/                       # Data storage
├── 📁 config/                     # Configuration files
└── complete_pipeline.py           # Main pipeline script
```

## Code Standards

- **Python Style**: Follow PEP 8
- **Documentation**: Use Google-style docstrings
- **Type Hints**: Include type annotations
- **Testing**: Write tests for new features
- **Logging**: Use proper logging instead of print statements

## Submitting Changes

1. **Fork the repository**
2. **Create a feature branch**
   ```bash
   git checkout -b feature/your-feature-name
   ```
3. **Make your changes**
4. **Write/update tests**
5. **Run the test suite**
6. **Commit your changes**
   ```bash
   git commit -m "feat: add your feature description"
   ```
7. **Push to your fork**
8. **Create a Pull Request**

## Commit Message Format

Use conventional commits:
- `feat:` New feature
- `fix:` Bug fix
- `docs:` Documentation changes
- `test:` Adding tests
- `refactor:` Code refactoring

## Areas for Contribution

### High Priority
- [ ] FastAPI endpoint development
- [ ] Comprehensive testing suite
- [ ] Performance optimization
- [ ] Better error handling

### Medium Priority
- [ ] Additional document format support
- [ ] UI/Frontend development
- [ ] Docker containerization
- [ ] CI/CD pipeline setup

### Enhancement Ideas
- [ ] Resume quality scoring
- [ ] Job matching algorithms
- [ ] Multi-language support
- [ ] Advanced visualization

## Questions?

Feel free to open an issue for:
- Bug reports
- Feature requests
- Questions about the codebase
- Ideas for improvements

Thank you for contributing to Profile Reader!