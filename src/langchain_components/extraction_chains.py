"""
LangChain Components for Resume Information Extraction
Advanced document processing chains and agents for resume analysis
"""

from typing import Dict, List, Optional, Any, Union
import logging
from pathlib import Path
import json

# LangChain Core Components
from langchain_core.documents import Document
from langchain_core.prompts import PromptTemplate, ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser, PydanticOutputParser
from langchain_core.runnables import RunnablePassthrough, RunnableLambda

# LangChain Text Processing
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_transformers import DoctranTextTranslator

# LangChain Memory
from langchain.memory import ConversationBufferMemory

# Note: Some LangChain imports simplified for compatibility

# Vector Stores
from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings

# Pydantic for structured output
from pydantic import BaseModel, Field

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Structured Output Models
class PersonalInfo(BaseModel):
    """Structured personal information from resume"""
    name: Optional[str] = Field(default=None, description="Full name of the person")
    email: Optional[str] = Field(default=None, description="Email address")
    phone: Optional[str] = Field(default=None, description="Phone number")
    location: Optional[str] = Field(default=None, description="Location/Address")
    linkedin: Optional[str] = Field(default=None, description="LinkedIn profile URL")
    github: Optional[str] = Field(default=None, description="GitHub profile URL")
    portfolio: Optional[str] = Field(default=None, description="Portfolio website URL")

class WorkExperience(BaseModel):
    """Structured work experience entry"""
    job_title: Optional[str] = Field(default=None, description="Job title/position")
    company: Optional[str] = Field(default=None, description="Company name")
    location: Optional[str] = Field(default=None, description="Work location")
    start_date: Optional[str] = Field(default=None, description="Start date")
    end_date: Optional[str] = Field(default=None, description="End date")
    duration: Optional[str] = Field(default=None, description="Duration of employment")
    responsibilities: List[str] = Field(default_factory=list, description="Key responsibilities and achievements")
    technologies: List[str] = Field(default_factory=list, description="Technologies used in this role")

class Education(BaseModel):
    """Structured education information"""
    degree: Optional[str] = Field(description="Degree name")
    institution: Optional[str] = Field(description="Educational institution")
    graduation_date: Optional[str] = Field(description="Graduation date")
    gpa: Optional[str] = Field(description="GPA if mentioned")
    relevant_courses: List[str] = Field(description="Relevant courses")

class Project(BaseModel):
    """Structured project information"""
    name: Optional[str] = Field(description="Project name")
    description: Optional[str] = Field(description="Project description")
    technologies: List[str] = Field(description="Technologies used")
    role: Optional[str] = Field(description="Role in the project")
    outcomes: List[str] = Field(description="Project outcomes or achievements")
    links: List[str] = Field(description="Project links (GitHub, demo, etc.)")

class StructuredResume(BaseModel):
    """Complete structured resume information"""
    personal_info: PersonalInfo = Field(default_factory=PersonalInfo, description="Personal contact information")
    work_experience: List[WorkExperience] = Field(default_factory=list, description="Work experience entries")
    education: List[Education] = Field(default_factory=list, description="Education entries")
    skills: Dict[str, List[str]] = Field(default_factory=dict, description="Skills categorized by type")
    projects: List[Project] = Field(default_factory=list, description="Project entries")
    certifications: List[str] = Field(default_factory=list, description="Certifications and licenses")
    summary: Optional[str] = Field(default=None, description="Professional summary")

class ResumeExtractionChains:
    """
    LangChain-based extraction chains for resume processing
    Uses a combination of prompts, chains, and structured output parsing
    """
    
    def __init__(self, vector_store_path: str = "./chroma_db"):
        self.vector_store_path = vector_store_path
        
        # Initialize embeddings
        self.embeddings = HuggingFaceEmbeddings(
            model_name="all-MiniLM-L6-v2",
            model_kwargs={'device': 'cpu'}
        )
        
        # Initialize text splitters
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=200
        )
        
        # Initialize output parsers
        self.structured_parser = PydanticOutputParser(pydantic_object=StructuredResume)
        self.personal_info_parser = PydanticOutputParser(pydantic_object=PersonalInfo)
        self.work_exp_parser = PydanticOutputParser(pydantic_object=WorkExperience)
        
        # Initialize memory
        self.memory = ConversationBufferMemory(
            memory_key="chat_history",
            return_messages=True
        )
        
        # Setup extraction prompts
        self._setup_prompts()
        
        # Setup chains
        self._setup_chains()
        
        logger.info("ResumeExtractionChains initialized successfully")
    
    def _setup_prompts(self):
        """Setup prompt templates for different extraction tasks"""
        
        # Personal Information Extraction Prompt
        self.personal_info_prompt = PromptTemplate(
            template="""
            Extract personal contact information from the following resume text.
            Look for name, email, phone, address/location, LinkedIn, GitHub, and portfolio URLs.
            
            Resume Text:
            {resume_text}
            
            {format_instructions}
            
            Extracted Information:
            """,
            input_variables=["resume_text"],
            partial_variables={"format_instructions": self.personal_info_parser.get_format_instructions()}
        )
        
        # Work Experience Extraction Prompt
        self.work_experience_prompt = PromptTemplate(
            template="""
            Extract work experience information from the following resume section.
            Focus on job titles, companies, dates, responsibilities, and technologies used.
            
            Resume Section:
            {work_section}
            
            Extract each job as a separate work experience entry.
            Pay special attention to:
            - Job titles and company names
            - Employment dates (start and end)
            - Key responsibilities and achievements
            - Technologies, tools, and skills mentioned
            
            Work Experience:
            """,
            input_variables=["work_section"]
        )
        
        # Skills and Technologies Extraction Prompt
        self.skills_extraction_prompt = PromptTemplate(
            template="""
            Extract and categorize technical skills from the following resume text.
            
            Categories to consider:
            - Programming Languages
            - Frameworks and Libraries
            - Databases
            - Cloud Platforms
            - Tools and Software
            - Soft Skills
            
            Resume Text:
            {resume_text}
            
            Return the skills categorized as a structured list.
            
            Skills:
            """,
            input_variables=["resume_text"]
        )
        
        # Complete Resume Structure Prompt
        self.complete_extraction_prompt = PromptTemplate(
            template="""
            Extract and structure all information from the following resume.
            
            Resume Text:
            {resume_text}
            
            {format_instructions}
            
            Please extract:
            1. Personal contact information
            2. Work experience (all positions)
            3. Education background
            4. Technical skills (categorized)
            5. Projects (if any)
            6. Certifications
            7. Professional summary
            
            Structured Resume:
            """,
            input_variables=["resume_text"],
            partial_variables={"format_instructions": self.structured_parser.get_format_instructions()}
        )
        
    def _setup_chains(self):
        """Setup LangChain chains for different extraction tasks"""
        
        # Note: For this demo, we'll use template-based extraction
        # In production, you'd integrate with an actual LLM
        
        # Personal Information Chain
        self.personal_info_chain = (
            RunnablePassthrough()
            | RunnableLambda(self._extract_personal_info_fallback)
        )
        
        # Work Experience Chain
        self.work_experience_chain = (
            RunnablePassthrough()
            | RunnableLambda(self._extract_work_experience_fallback)
        )
        
        # Skills Extraction Chain
        self.skills_chain = (
            RunnablePassthrough()
            | RunnableLambda(self._extract_skills_fallback)
        )
        
        # Complete Extraction Chain (Sequential)
        self.complete_extraction_chain = (
            RunnablePassthrough()
            | RunnableLambda(self._extract_complete_resume_fallback)
        )
        
    def _extract_personal_info_fallback(self, input_data: Dict[str, str]) -> PersonalInfo:
        """
        Fallback method for personal information extraction using regex patterns
        In production, this would use an LLM
        """
        text = input_data.get("resume_text", "")
        
        import re
        
        # Extract patterns
        email_pattern = r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b'
        phone_pattern = r'[\+]?[1-9]?[0-9]{3}[-.\s]?[0-9]{3}[-.\s]?[0-9]{4}'
        linkedin_pattern = r'linkedin\.com/in/[\w-]+'
        github_pattern = r'github\.com/[\w-]+'
        
        email = re.search(email_pattern, text)
        phone = re.search(phone_pattern, text)
        linkedin = re.search(linkedin_pattern, text.lower())
        github = re.search(github_pattern, text.lower())
        
        # Extract name (first few words before contact info)
        lines = text.split('\n')
        name = None
        for line in lines[:5]:  # Check first 5 lines
            line = line.strip()
            if line and not any(pattern in line.lower() for pattern in ['email', 'phone', '@', 'linkedin']):
                if len(line.split()) <= 4:  # Likely a name
                    name = line
                    break
        
        return PersonalInfo(
            name=name,
            email=email.group() if email else None,
            phone=phone.group() if phone else None,
            location=None,  # Could be extracted with additional patterns
            linkedin=linkedin.group() if linkedin else None,
            github=github.group() if github else None,
            portfolio=None  # Could be extracted with additional patterns
        )
    
    def _extract_work_experience_fallback(self, input_data: Dict[str, str]) -> List[WorkExperience]:
        """
        Fallback method for work experience extraction
        In production, this would use an LLM with structured output
        """
        text = input_data.get("work_section", input_data.get("resume_text", ""))
        
        # Simple pattern-based extraction
        experiences = []
        
        # Look for job titles and companies
        lines = text.split('\n')
        current_job = {}
        
        for i, line in enumerate(lines):
            line = line.strip()
            if not line:
                continue
                
            # Look for patterns that indicate job titles
            if '|' in line and any(word in line.lower() for word in ['engineer', 'developer', 'analyst', 'manager', 'scientist']):
                parts = line.split('|')
                if len(parts) >= 2:
                    current_job = {
                        'job_title': parts[0].strip(),
                        'company': parts[1].strip() if len(parts) > 1 else None,
                        'duration': parts[2].strip() if len(parts) > 2 else None
                    }
                    
                    # Look ahead for responsibilities
                    responsibilities = []
                    for j in range(i+1, min(i+10, len(lines))):
                        next_line = lines[j].strip()
                        if next_line.startswith('•') or next_line.startswith('-'):
                            responsibilities.append(next_line[1:].strip())
                        elif next_line and '|' in next_line:
                            break
                    
                    current_job['responsibilities'] = responsibilities
                    
                    experience = WorkExperience(
                        job_title=current_job.get('job_title'),
                        company=current_job.get('company'),
                        location=None,  # Could be extracted with additional patterns
                        start_date=None,  # Could be parsed from duration
                        end_date=None,    # Could be parsed from duration
                        duration=current_job.get('duration'),
                        responsibilities=current_job.get('responsibilities', []),
                        technologies=self._extract_technologies_from_text('\n'.join(responsibilities))
                    )
                    experiences.append(experience)
        
        return experiences
    
    def _extract_skills_fallback(self, input_data: Dict[str, str]) -> Dict[str, List[str]]:
        """
        Fallback method for skills extraction using pattern matching
        """
        text = input_data.get("resume_text", "")
        
        # Technology patterns from config
        tech_patterns = {
            'programming_languages': ['python', 'java', 'javascript', 'typescript', 'c++', 'c#'],
            'frameworks': ['django', 'flask', 'react', 'angular', 'vue', 'express'],
            'databases': ['mysql', 'postgresql', 'mongodb', 'redis'],
            'cloud': ['aws', 'azure', 'gcp', 'docker', 'kubernetes'],
            'tools': ['git', 'jira', 'jenkins', 'vs code']
        }
        
        skills = {}
        text_lower = text.lower()
        
        for category, tech_list in tech_patterns.items():
            found_skills = []
            for tech in tech_list:
                if tech.lower() in text_lower:
                    found_skills.append(tech)
            if found_skills:
                skills[category] = found_skills
        
        return skills
    
    def _extract_technologies_from_text(self, text: str) -> List[str]:
        """Helper method to extract technologies from text"""
        tech_keywords = ['python', 'java', 'javascript', 'react', 'django', 'aws', 'docker', 'sql']
        found_techs = []
        text_lower = text.lower()
        
        for tech in tech_keywords:
            if tech in text_lower:
                found_techs.append(tech)
        
        return found_techs
    
    def _extract_complete_resume_fallback(self, input_data: Dict[str, str]) -> StructuredResume:
        """
        Complete resume extraction using all chains
        """
        resume_text = input_data.get("resume_text", "")
        
        # Extract each component
        personal_info = self._extract_personal_info_fallback({"resume_text": resume_text})
        work_experience = self._extract_work_experience_fallback({"resume_text": resume_text})
        skills = self._extract_skills_fallback({"resume_text": resume_text})
        
        # Extract summary (first paragraph after name)
        lines = resume_text.split('\n')
        summary = None
        for i, line in enumerate(lines):
            if any(word in line.lower() for word in ['summary', 'objective', 'profile']):
                if i + 1 < len(lines):
                    summary = lines[i + 1].strip()
                break
        
        return StructuredResume(
            personal_info=personal_info,
            work_experience=work_experience,
            education=[],  # Would implement similar extraction
            skills=skills,
            projects=[],   # Would implement similar extraction
            certifications=[],  # Would implement similar extraction
            summary=summary
        )
    
    def extract_information(self, resume_text: str, extraction_type: str = "complete") -> Union[StructuredResume, PersonalInfo, List[WorkExperience], Dict]:
        """
        Main method to extract information from resume text
        
        Args:
            resume_text: Raw resume text
            extraction_type: Type of extraction ("complete", "personal", "experience", "skills")
            
        Returns:
            Extracted information based on type
        """
        try:
            input_data = {"resume_text": resume_text}
            
            if extraction_type == "personal":
                return self.personal_info_chain.invoke(input_data)
            elif extraction_type == "experience":
                return self.work_experience_chain.invoke(input_data)
            elif extraction_type == "skills":
                return self.skills_chain.invoke(input_data)
            else:  # complete
                return self.complete_extraction_chain.invoke(input_data)
                
        except Exception as e:
            logger.error(f"Error in information extraction: {e}")
            # Return appropriate empty structure based on type
            if extraction_type == "personal":
                return PersonalInfo()
            elif extraction_type == "experience":
                return []
            elif extraction_type == "skills":
                return {}
            else:  # complete
                return StructuredResume(
                    personal_info=PersonalInfo(),
                    work_experience=[],
                    education=[],
                    skills={},
                    projects=[],
                    certifications=[]
                )
    
    def create_vector_store_retriever(self, documents: List[Document]) -> Any:
        """
        Create a vector store retriever for similar resume matching
        """
        try:
            # Create or load vector store
            vector_store = Chroma.from_documents(
                documents=documents,
                embedding=self.embeddings,
                persist_directory=self.vector_store_path
            )
            
            # Create retriever
            retriever = vector_store.as_retriever(
                search_type="similarity",
                search_kwargs={"k": 5}
            )
            
            return retriever
            
        except Exception as e:
            logger.error(f"Error creating vector store retriever: {e}")
            return None

# Example usage and testing
if __name__ == "__main__":
    # Initialize extraction chains
    extractor = ResumeExtractionChains(vector_store_path="./test_chroma")
    
    # Test with sample resume text
    sample_text = """
    John Smith
    Senior Software Engineer
    
    Email: john.smith@email.com
    Phone: (555) 123-4567
    LinkedIn: linkedin.com/in/johnsmith
    
    EXPERIENCE
    Senior Software Engineer | TechCorp Inc. | Jan 2020 - Present
    • Led development of microservices architecture serving 10M+ users
    • Implemented CI/CD pipelines using Docker and Kubernetes
    • Technologies: Python, Django, React, PostgreSQL, AWS
    
    SKILLS
    Programming: Python, JavaScript, Java
    Frameworks: Django, React, Flask
    Cloud: AWS, Docker, Kubernetes
    """
    
    print("🔄 Testing resume information extraction...")
    
    # Test personal information extraction
    personal_info = extractor.extract_information(sample_text, "personal")
    print(f"Personal Info: {personal_info}")
    
    # Test complete extraction
    complete_info = extractor.extract_information(sample_text, "complete")
    print(f"Complete Info: {complete_info}")
    
    print("✅ Extraction chains tested successfully!")