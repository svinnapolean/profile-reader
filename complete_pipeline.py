#!/usr/bin/env python3
"""
Complete Resume Information Extraction Pipeline

Author: Vincent Susai
Email: svinnapolean@yahoo.co.in
GitHub: https://github.com/svinnapolean
LinkedIn: https://linkedin.com/in/vincent-susai

This script demonstrates the full workflow of the miniLM resume information extraction system:
1. Document Processing with LangChain
2. Information Extraction with Structured Output
3. Custom miniLM Feature Extraction
4. Unsupervised Learning (Clustering, Pattern Analysis)
5. Model Training with Contrastive Learning

Usage:
    python complete_pipeline.py [--data_dir] [--output_dir]
"""

import sys
import os
import argparse
import logging
from pathlib import Path
from typing import List, Dict, Any

# Add src to path for imports
sys.path.append(str(Path(__file__).parent.parent))

from src.data_preprocessing.document_processor import ResumeDocumentProcessor
from src.langchain_components.extraction_chains import ResumeExtractionChains  
from src.model.mini_lm import ResumeMiniLM, get_model_config
from src.model.unsupervised_trainer import UnsupervisedResumeTrainer

from transformers import BertTokenizer
import pandas as pd
import json
from datetime import datetime

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class CompletePipelineRunner:
    """
    Complete pipeline for resume information extraction and analysis
    """
    
    def __init__(
        self,
        data_dir: str = "./data/samples",
        output_dir: str = "./results",
        vector_store_path: str = "./data/vector_store"
    ):
        self.data_dir = Path(data_dir)
        self.output_dir = Path(output_dir)
        self.vector_store_path = vector_store_path
        
        # Create output directory
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        # Initialize components
        logger.info("Initializing pipeline components...")
        
        # Document processor
        self.document_processor = ResumeDocumentProcessor(
            vector_store_path=vector_store_path,
            embedding_model="all-MiniLM-L6-v2"
        )
        
        # Information extraction
        self.extractor = ResumeExtractionChains()
        
        # Model components
        self.config = get_model_config()
        self.tokenizer = BertTokenizer.from_pretrained('bert-base-uncased')
        self.model = ResumeMiniLM(self.config)
        
        # Unsupervised trainer
        self.trainer = UnsupervisedResumeTrainer(
            self.model, 
            self.tokenizer, 
            self.config,
            save_dir=str(self.output_dir / "models")
        )
        
        # Results storage
        self.results = {
            'processed_files': [],
            'extracted_info': [],
            'clustering_results': {},
            'pattern_analysis': {},
            'model_metrics': {}
        }
        
        logger.info("Pipeline initialized successfully!")

    def process_documents(self, file_extensions: List[str] = ['.pdf', '.docx', '.doc', '.txt']) -> List[Dict]:
        """
        Process all documents in the data directory
        
        Args:
            file_extensions: List of file extensions to process
            
        Returns:
            List of processing results
        """
        logger.info(f"Processing documents from {self.data_dir}")
        
        # Find all resume files
        resume_files = []
        for ext in file_extensions:
            resume_files.extend(self.data_dir.glob(f"**/*{ext}"))
        
        logger.info(f"Found {len(resume_files)} resume files")
        
        if not resume_files:
            logger.warning(f"No resume files found in {self.data_dir}")
            # Create sample data for demonstration
            return self._create_sample_data()
        
        # Process files
        processing_results = []
        for file_path in resume_files:
            try:
                result = self.document_processor.process_document(str(file_path))
                if result.success:
                    processing_results.append({
                        'filename': file_path.name,
                        'file_path': str(file_path),
                        'raw_text': result.raw_text,
                        'structured_content': result.structured_sections,  # Fixed: use structured_sections
                        'metadata': result.metadata
                    })
                    logger.info(f"Successfully processed: {file_path.name}")
                else:
                    logger.error(f"Failed to process {file_path.name}: {result.error}")
                    
            except Exception as e:
                logger.error(f"Error processing {file_path.name}: {e}")
        
        self.results['processed_files'] = processing_results
        logger.info(f"Document processing completed. {len(processing_results)} files processed successfully.")
        
        return processing_results

    def _create_sample_data(self) -> List[Dict]:
        """Create sample resume data for demonstration"""
        logger.info("Creating sample resume data for demonstration")
        
        sample_resumes = [
            {
                'filename': 'senior_python_developer.txt',
                'file_path': 'sample_data',
                'raw_text': """
                John Smith
                Senior Python Developer
                Email: john.smith@email.com
                Phone: (555) 123-4567
                
                EXPERIENCE:
                Senior Software Engineer | Tech Corp | 2019-2023
                - Led development of microservices architecture using Python, Django, and AWS
                - Implemented CI/CD pipelines with Docker and Kubernetes
                - Managed team of 5 developers and improved code quality by 40%
                
                Software Developer | StartupCo | 2017-2019  
                - Built scalable web applications using Python, Flask, and PostgreSQL
                - Developed RESTful APIs and integrated third-party services
                - Optimized database queries resulting in 50% performance improvement
                
                SKILLS:
                Programming: Python, JavaScript, SQL, Java
                Frameworks: Django, Flask, React, Node.js
                Tools: Docker, Kubernetes, AWS, Git, Jenkins
                """,
                'structured_content': {
                    'sections': {
                        'personal_info': 'John Smith, john.smith@email.com, (555) 123-4567',
                        'experience': 'Senior Software Engineer at Tech Corp, Software Developer at StartupCo',
                        'skills': 'Python, JavaScript, SQL, Django, Flask, Docker, Kubernetes, AWS'
                    }
                },
                'metadata': {'source': 'sample', 'type': 'senior_developer'}
            },
            {
                'filename': 'data_scientist_ml.txt',
                'file_path': 'sample_data',
                'raw_text': """
                Sarah Johnson
                Data Scientist & ML Engineer
                Email: sarah.j@email.com
                LinkedIn: linkedin.com/in/sarahjohnson
                
                EXPERIENCE:
                Senior Data Scientist | AI Innovations | 2020-2023
                - Developed machine learning models for predictive analytics using Python and TensorFlow
                - Built recommendation systems serving 1M+ users with 95% accuracy
                - Led cross-functional team for AI product development
                
                Data Analyst | DataCorp | 2018-2020
                - Performed statistical analysis and data visualization using R and Python
                - Created automated reporting dashboards with Tableau and PowerBI
                - Analyzed customer behavior patterns and increased retention by 25%
                
                SKILLS:
                Programming: Python, R, SQL, Scala
                ML/AI: TensorFlow, PyTorch, scikit-learn, Keras
                Tools: Jupyter, Git, AWS, Docker, Airflow
                """,
                'structured_content': {
                    'sections': {
                        'personal_info': 'Sarah Johnson, sarah.j@email.com, Data Scientist',
                        'experience': 'Senior Data Scientist at AI Innovations, Data Analyst at DataCorp',
                        'skills': 'Python, R, TensorFlow, PyTorch, Machine Learning, AWS'
                    }
                },
                'metadata': {'source': 'sample', 'type': 'data_scientist'}
            },
            {
                'filename': 'fullstack_javascript.txt', 
                'file_path': 'sample_data',
                'raw_text': """
                Mike Rodriguez
                Full Stack JavaScript Developer
                Email: mike.r@developer.com
                GitHub: github.com/mikecodes
                
                EXPERIENCE:
                Full Stack Developer | WebTech Solutions | 2019-2023
                - Built responsive web applications using React, Node.js, and MongoDB
                - Developed real-time chat applications with Socket.io and Express
                - Implemented authentication and authorization systems with JWT
                
                Frontend Developer | Creative Agency | 2017-2019
                - Created interactive user interfaces using React and Vue.js
                - Optimized web performance and achieved 90+ Lighthouse scores
                - Collaborated with designers using Figma and Adobe Creative Suite
                
                SKILLS:
                Frontend: JavaScript, React, Vue.js, HTML5, CSS3, TypeScript
                Backend: Node.js, Express, MongoDB, PostgreSQL
                Tools: Git, Webpack, npm, Docker, Heroku
                """,
                'structured_content': {
                    'sections': {
                        'personal_info': 'Mike Rodriguez, mike.r@developer.com, Full Stack Developer',
                        'experience': 'Full Stack Developer at WebTech Solutions, Frontend Developer at Creative Agency',
                        'skills': 'JavaScript, React, Node.js, MongoDB, Vue.js, TypeScript'
                    }
                },
                'metadata': {'source': 'sample', 'type': 'fullstack_developer'}
            },
            {
                'filename': 'devops_engineer.txt',
                'file_path': 'sample_data', 
                'raw_text': """
                Lisa Chen
                DevOps Engineer & Cloud Architect
                Email: lisa.chen@cloud.com
                Phone: (555) 987-6543
                
                EXPERIENCE:
                Senior DevOps Engineer | CloudFirst Inc | 2020-2023
                - Designed and maintained CI/CD pipelines using Jenkins, GitLab CI, and GitHub Actions
                - Managed AWS infrastructure with Terraform and CloudFormation
                - Implemented monitoring and alerting with Prometheus, Grafana, and ELK stack
                
                Cloud Engineer | TechScale | 2018-2020
                - Migrated on-premise applications to AWS cloud infrastructure
                - Automated deployment processes reducing deployment time by 70%
                - Managed Kubernetes clusters and containerized applications
                
                SKILLS:
                Cloud Platforms: AWS, Azure, Google Cloud Platform
                DevOps Tools: Docker, Kubernetes, Jenkins, Terraform, Ansible
                Monitoring: Prometheus, Grafana, ELK Stack, CloudWatch
                """,
                'structured_content': {
                    'sections': {
                        'personal_info': 'Lisa Chen, lisa.chen@cloud.com, DevOps Engineer',
                        'experience': 'Senior DevOps Engineer at CloudFirst Inc, Cloud Engineer at TechScale',
                        'skills': 'AWS, Kubernetes, Docker, Jenkins, Terraform, DevOps'
                    }
                },
                'metadata': {'source': 'sample', 'type': 'devops_engineer'}
            }
        ]
        
        self.results['processed_files'] = sample_resumes
        return sample_resumes

    def extract_structured_information(self, processing_results: List[Dict]) -> List[Dict]:
        """
        Extract structured information from processed resumes
        """
        logger.info("Extracting structured information from resumes")
        
        extracted_info = []
        
        for resume_data in processing_results:
            try:
                raw_text = resume_data['raw_text']
                filename = resume_data['filename']
                
                # Extract complete information
                structured_resume = self.extractor.extract_information(raw_text, "complete")
                
                extraction_result = {
                    'filename': filename,
                    'personal_info': {
                        'name': structured_resume.personal_info.name,
                        'email': structured_resume.personal_info.email,
                        'phone': structured_resume.personal_info.phone
                    },
                    'work_experience': [
                        {
                            'company': exp.company,
                            'position': exp.position, 
                            'start_date': exp.start_date,
                            'end_date': exp.end_date,
                            'responsibilities': exp.responsibilities
                        }
                        for exp in structured_resume.work_experience
                    ],
                    'skills': structured_resume.skills,
                    'technologies': list(structured_resume.skills.keys()) if structured_resume.skills else [],
                    'raw_text': raw_text[:500]  # First 500 chars for reference
                }
                
                extracted_info.append(extraction_result)
                logger.info(f"Extracted information from: {filename}")
                
            except Exception as e:
                logger.error(f"Error extracting information from {resume_data.get('filename', 'unknown')}: {e}")
        
        self.results['extracted_info'] = extracted_info
        logger.info(f"Information extraction completed for {len(extracted_info)} resumes")
        
        return extracted_info

    def run_unsupervised_learning(self, processing_results: List[Dict]) -> Dict:
        """
        Run unsupervised learning analysis on the processed resumes
        """
        logger.info("Running unsupervised learning analysis")
        
        # Extract raw texts for analysis
        resume_texts = [resume['raw_text'] for resume in processing_results]
        
        if len(resume_texts) < 2:
            logger.warning("Need at least 2 resumes for meaningful analysis")
            return {}
        
        # Extract features using the model
        logger.info("Extracting features from resumes")
        features = self.trainer.extract_features(resume_texts)
        
        # Train clustering algorithms
        logger.info("Training clustering algorithms")
        clustering_results = self.trainer.train_clustering_algorithms(features, resume_texts)
        
        # Train dimensionality reduction
        logger.info("Training dimensionality reduction")
        reduced_features = self.trainer.train_dimensionality_reduction(features)
        
        # Analyze patterns
        logger.info("Analyzing patterns")
        pattern_analysis = self.trainer.analyze_patterns(resume_texts, clustering_results, reduced_features)
        
        # Train contrastive learning (light training for demo)
        logger.info("Training contrastive learning")
        self.trainer.train_contrastive_learning(resume_texts, num_epochs=3)
        
        # Create visualizations
        logger.info("Creating visualizations")
        self.trainer.visualize_clusters(features, clustering_results, reduced_features)
        
        # Save model
        model_path = self.trainer.save_model()
        logger.info(f"Model saved to: {model_path}")
        
        # Store results
        self.results['clustering_results'] = clustering_results
        self.results['pattern_analysis'] = pattern_analysis
        self.results['model_metrics'] = {
            'num_parameters': sum(p.numel() for p in self.model.parameters()),
            'feature_shape': features.shape,
            'model_path': str(model_path)
        }
        
        return {
            'clustering_results': clustering_results,
            'pattern_analysis': pattern_analysis,
            'reduced_features': reduced_features
        }

    def generate_comprehensive_report(self) -> str:
        """
        Generate a comprehensive analysis report
        """
        logger.info("Generating comprehensive analysis report")
        
        # Calculate statistics
        num_resumes = len(self.results['processed_files'])
        num_extracted = len(self.results['extracted_info'])
        
        # Technology analysis
        all_technologies = set()
        for info in self.results['extracted_info']:
            all_technologies.update(info.get('technologies', []))
        
        # Experience analysis
        companies = []
        positions = []
        for info in self.results['extracted_info']:
            for exp in info.get('work_experience', []):
                if exp['company']:
                    companies.append(exp['company'])
                if exp['position']:
                    positions.append(exp['position'])
        
        # Generate report
        report = f"""
# Resume Information Extraction - Comprehensive Analysis Report

## Executive Summary
Generated on: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}

### Processing Overview
- **Total Resumes Processed**: {num_resumes}
- **Successfully Extracted**: {num_extracted} 
- **Success Rate**: {(num_extracted/num_resumes*100):.1f}% if {num_resumes} > 0 else 'N/A'

### Model Performance
- **Model Parameters**: {self.results['model_metrics'].get('num_parameters', 'N/A'):,}
- **Feature Dimensions**: {self.results['model_metrics'].get('feature_shape', 'N/A')}
- **Model Architecture**: Custom miniLM with unsupervised learning

## Technology Landscape Analysis

### Most Common Technologies
{self._format_technology_stats()}

### Industry Experience
- **Unique Companies**: {len(set(companies))}
- **Position Diversity**: {len(set(positions))}
- **Common Roles**: {', '.join(list(set(positions))[:5])}

## Clustering Analysis

### Resume Categories Discovered
{self._format_clustering_results()}

## Pattern Analysis

### Key Insights
{self._format_pattern_insights()}

## Recommendations

### For Recruiters
1. **Skill Matching**: Use technology frequency analysis for targeted searches
2. **Career Progression**: Analyze experience patterns for role transitions
3. **Market Trends**: Monitor emerging technologies in candidate profiles

### For Job Seekers  
1. **Skill Development**: Focus on high-demand technologies identified
2. **Profile Optimization**: Align experience descriptions with successful patterns
3. **Career Planning**: Study progression paths of similar professionals

### For Organizations
1. **Talent Pipeline**: Understand available skill combinations in market
2. **Compensation Benchmarking**: Correlate skills with experience levels
3. **Training Programs**: Address skill gaps identified in analysis

## Technical Implementation

### Pipeline Components
1. ✅ **Document Processing**: Multi-format support with LangChain
2. ✅ **Information Extraction**: Structured output with Pydantic models
3. ✅ **Custom Model**: {self.results['model_metrics'].get('num_parameters', 0):,} parameter miniLM
4. ✅ **Unsupervised Learning**: Clustering and pattern discovery
5. ✅ **Visualization**: Interactive analysis dashboards

### Model Capabilities
- **Entity Recognition**: Names, contacts, skills, experience
- **Section Classification**: Automatic resume structure detection
- **Similarity Analysis**: Resume matching and comparison
- **Pattern Discovery**: Unsupervised trend identification

## Next Steps

### Immediate Actions
1. Expand resume dataset for better pattern recognition
2. Fine-tune model on domain-specific data
3. Implement real-time processing API
4. Add advanced visualization components

### Future Enhancements
1. **NLP Improvements**: Named entity recognition fine-tuning
2. **Recommendation Engine**: Job-candidate matching system
3. **Trend Analysis**: Temporal skill evolution tracking
4. **Quality Assessment**: Resume quality scoring system

---

*Report generated by Resume Information Extraction System*
*Powered by custom miniLM, LangChain, and advanced unsupervised learning*
"""
        
        # Save report
        report_path = self.output_dir / 'comprehensive_analysis_report.md'
        with open(report_path, 'w', encoding='utf-8') as f:
            f.write(report)
        
        logger.info(f"Comprehensive report saved to: {report_path}")
        return report

    def _format_technology_stats(self) -> str:
        """Format technology statistics for the report"""
        tech_counts = {}
        for info in self.results['extracted_info']:
            for tech in info.get('technologies', []):
                tech_counts[tech] = tech_counts.get(tech, 0) + 1
        
        if not tech_counts:
            return "No technology data available"
        
        sorted_tech = sorted(tech_counts.items(), key=lambda x: x[1], reverse=True)
        lines = []
        for tech, count in sorted_tech[:10]:  # Top 10
            lines.append(f"- **{tech}**: {count} resumes ({count/len(self.results['extracted_info'])*100:.1f}%)")
        
        return '\n'.join(lines) if lines else "No technologies identified"

    def _format_clustering_results(self) -> str:
        """Format clustering results for the report"""
        clustering = self.results.get('clustering_results', {})
        if not clustering:
            return "No clustering analysis available"
        
        lines = []
        for algo, results in clustering.items():
            if 'error' not in results:
                n_clusters = results.get('n_clusters', 0)
                silhouette = results.get('silhouette_score', -1)
                lines.append(f"- **{algo.upper()}**: {n_clusters} categories (quality score: {silhouette:.3f})")
        
        return '\n'.join(lines) if lines else "No clustering results available"

    def _format_pattern_insights(self) -> str:
        """Format pattern analysis insights"""
        patterns = self.results.get('pattern_analysis', {})
        if not patterns:
            return "No pattern analysis available"
        
        lines = []
        
        # Technology patterns
        tech_patterns = patterns.get('technology_patterns', {})
        if tech_patterns:
            most_common = max(tech_patterns.items(), key=lambda x: x[1])
            lines.append(f"- **Dominant Technology**: {most_common[0]} (appears in {most_common[1]} resumes)")
        
        # Recommendations
        recommendations = patterns.get('recommendations', [])
        for rec in recommendations[:3]:  # Top 3 recommendations
            lines.append(f"- {rec}")
        
        # Similarity analysis
        similarity = patterns.get('similarity_analysis', {})
        if similarity:
            lines.append(f"- **Average Resume Similarity**: {similarity.get('mean_similarity', 0):.3f}")
        
        return '\n'.join(lines) if lines else "No pattern insights available"

    def save_results(self):
        """Save all results to JSON file"""
        results_path = self.output_dir / 'pipeline_results.json'
        
        # Prepare JSON-serializable results
        json_results = {
            'timestamp': datetime.now().isoformat(),
            'processing_summary': {
                'total_resumes': len(self.results['processed_files']),
                'extracted_resumes': len(self.results['extracted_info']),
                'success_rate': len(self.results['extracted_info']) / max(len(self.results['processed_files']), 1)
            },
            'extracted_information': self.results['extracted_info'],
            'model_metrics': self.results['model_metrics'],
            'pattern_analysis': self.results.get('pattern_analysis', {}),
            'clustering_summary': {
                algo: {
                    'n_clusters': results.get('n_clusters', 0),
                    'silhouette_score': results.get('silhouette_score', -1)
                }
                for algo, results in self.results.get('clustering_results', {}).items()
                if 'error' not in results
            }
        }
        
        with open(results_path, 'w', encoding='utf-8') as f:
            json.dump(json_results, f, indent=2, ensure_ascii=False)
        
        logger.info(f"Results saved to: {results_path}")

    def run_complete_pipeline(self) -> Dict[str, Any]:
        """
        Run the complete pipeline from start to finish
        """
        logger.info("🚀 Starting Complete Resume Information Extraction Pipeline")
        logger.info("=" * 70)
        
        try:
            # Phase 1: Document Processing
            logger.info("📄 Phase 1: Document Processing")
            processing_results = self.process_documents()
            
            if not processing_results:
                logger.error("No documents processed. Pipeline cannot continue.")
                return {'error': 'No documents processed'}
            
            # Phase 2: Information Extraction  
            logger.info("🔍 Phase 2: Information Extraction")
            extracted_info = self.extract_structured_information(processing_results)
            
            # Phase 3: Unsupervised Learning
            logger.info("🧠 Phase 3: Unsupervised Learning Analysis")
            ml_results = self.run_unsupervised_learning(processing_results)
            
            # Phase 4: Generate Reports
            logger.info("📊 Phase 4: Report Generation")
            comprehensive_report = self.generate_comprehensive_report()
            
            # Phase 5: Save Results
            logger.info("💾 Phase 5: Saving Results")
            self.save_results()
            
            logger.info("✅ Pipeline completed successfully!")
            logger.info("=" * 70)
            
            return {
                'success': True,
                'processing_results': processing_results,
                'extracted_info': extracted_info,
                'ml_results': ml_results,
                'report': comprehensive_report,
                'output_dir': str(self.output_dir)
            }
            
        except Exception as e:
            logger.error(f"Pipeline failed with error: {e}")
            return {'error': str(e), 'success': False}


def main():
    """
    Main function to run the complete pipeline
    """
    parser = argparse.ArgumentParser(description='Resume Information Extraction Pipeline')
    parser.add_argument('--data_dir', default='./data/samples', help='Directory containing resume files')
    parser.add_argument('--output_dir', default='./results', help='Directory for output files')
    parser.add_argument('--vector_store', default='./data/vector_store', help='Vector store path')
    
    args = parser.parse_args()
    
    # Initialize and run pipeline
    pipeline = CompletePipelineRunner(
        data_dir=args.data_dir,
        output_dir=args.output_dir, 
        vector_store_path=args.vector_store
    )
    
    # Run complete pipeline
    results = pipeline.run_complete_pipeline()
    
    if results.get('success'):
        print("\n🎉 Pipeline completed successfully!")
        print(f"📁 Results saved to: {results.get('output_dir')}")
        print(f"📄 Processed {len(results.get('processing_results', []))} resumes")
        print(f"🔍 Extracted information from {len(results.get('extracted_info', []))} resumes")
        print("\n📋 Generated Reports:")
        print(f"   - Comprehensive Analysis Report")
        print(f"   - Clustering Visualization")
        print(f"   - Training Report")
        print(f"   - Results JSON")
    else:
        print(f"❌ Pipeline failed: {results.get('error')}")
    
    return results


if __name__ == "__main__":
    results = main()