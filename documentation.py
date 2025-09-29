import os
import json
import numpy as np
from typing import List, Dict

import pdfplumber
from groq import Groq
from sentence_transformers import SentenceTransformer
import faiss

# Step 1: Function to extract full text from PDF
def extract_text_from_pdf(pdf_path: str) -> str:
    """
    Extracts full text from a PDF file.
    """
    with pdfplumber.open(pdf_path) as pdf:
        text = "\n".join(page.extract_text() or "" for page in pdf.pages)
    return text

# Step 2: Convert all PDFs in a directory to JSON files with full content
def convert_pdfs_to_json(pdf_dir: str, json_dir: str):
    """
    Converts all PDFs in pdf_dir to JSON files in json_dir, saving full text content.
    """
    os.makedirs(json_dir, exist_ok=True)
    for pdf_file in os.listdir(pdf_dir):
        if pdf_file.endswith('.pdf'):
            pdf_path = os.path.join(pdf_dir, pdf_file)
            text = extract_text_from_pdf(pdf_path)
            json_data = {
                "pdf_file": pdf_file,
                "content": text
            }
            json_path = os.path.join(json_dir, pdf_file.replace('.pdf', '.json'))
            with open(json_path, 'w') as f:
                json.dump(json_data, f, indent=4)
            print(f"Converted {pdf_file} to {json_path}")

# Step 3: Project Retriever using Hugging Face embeddings, FAISS, and Groq for RAG
class StudentProjectRetriever:
    def _init_(self, json_dir: str):
        # Configure Groq API with provided key
        # Option 1: Use environment variable (recommended for security)
        # self.client = Groq(api_key=os.getenv("GROQ_API_KEY"))
        # Option 2: Use provided key directly (less secure, for testing only)
        self.client = Groq(api_key="--")
        
        # Hugging Face embedding model
        self.embedder = SentenceTransformer('all-MiniLM-L6-v2')
        
        # Load contents and build FAISS index
        self.contents = []  # List of {"pdf_file": str, "content": str}
        self.embeddings = []
        self.index = None
        self._build_index(json_dir)
    
    def _build_index(self, json_dir: str):
        for json_file in os.listdir(json_dir):
            if json_file.endswith('.json'):
                json_path = os.path.join(json_dir, json_file)
                with open(json_path, 'r') as f:
                    data = json.load(f)
                self.contents.append({
                    "pdf_file": data['pdf_file'],
                    "content": data['content']
                })
                embedding = self.embedder.encode(data['content'])
                self.embeddings.append(embedding)
        
        if self.embeddings:
            self.embeddings = np.array(self.embeddings).astype('float32')
            dimension = self.embeddings.shape[1]
            self.index = faiss.IndexFlatL2(dimension)
            self.index.add(self.embeddings)
            print(f"Built FAISS index with {len(self.contents)} entries")
    
    def search(self, student_name: str, k: int = 3) -> str:
        """
        Search for relevant project documents by student name using embeddings.
        Retrieves top k documents, sends to Groq LLM for extraction and output generation.
        Returns the formatted output from Groq.
        """
        if self.index is None:
            return "No projects indexed."
        
        # Embed the query (student name)
        query_embedding = self.embedder.encode(student_name).astype('float32').reshape(1, -1)
        distances, indices = self.index.search(query_embedding, k)
        
        retrieved_contents = []
        for idx in indices[0]:
            if idx != -1:
                retrieved_contents.append(self.contents[idx]['content'])
        
        if not retrieved_contents:
            return "No projects found for this student."
        
        # Prepare document content with separator
        separator = "\n\n---\n\n"
        documents = separator.join(retrieved_contents)
        
        # Prompt for Groq to extract and summarize
        prompt = (
            f"You are given the following project documents that may contain information about the student '{student_name}'.\n"
            "From these documents, extract and summarize the project details relevant to this student:\n"
            "- Project Title (or topic)\n"
            "- Summary (brief description)\n"
            "- Tech Stacks (comma-separated list of technologies used)\n"
            "If the student is part of multiple projects, list them separately.\n"
            "If no relevant information is found, respond with 'No projects found for this student.'\n\n"
            f"Documents:\n{documents}\n\n"
            "Output in a clean, readable format."
        )
        
        try:
            response = self.client.chat.completions.create(
                model="llama-3.3-70b-versatile",  # Example Groq model
                messages=[{"role": "user", "content": prompt}],
                temperature=0.5
            )
            return response.choices[0].message.content.strip()
        except Exception as e:
            return f"Error generating output: {e}"

# Example usage
if _name_ == "_main_":
    pdf_dir = r"https://drive.google.com/drive/folders/1UAmIBqFAXTyks3TMnmXqDas48wma5vxU?usp=drive_link "  # Directory containing PDF files
    json_dir = r"C:\Users\ASUS\OneDrive\Desktop\DOC\json_output"  # Directory to store JSON files
    
    # Convert PDFs to JSON with full content
    convert_pdfs_to_json(pdf_dir, json_dir)
    
    # Initialize retriever (builds FAISS index)
    retriever = StudentProjectRetriever(json_dir)
    
    # Query example
    student_name = input("Enter student name: ")
    output = retriever.search(student_name)
    print(output)