import os
from langchain.document_loaders import PyPDFLoader, DirectoryLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.embeddings import HuggingFaceEmbeddings
from langchain.vectorstores import Chroma
from langchain.llms import HuggingFacePipeline
from langchain.chains import RetrievalQA
from langchain.schema import Document
from transformers import AutoTokenizer, pipeline
import torch
import pandas as pd

def load_and_process_pdfs(pdf_directory="./data/pdfs"):
    """Loads and splits PDFs into chunks."""
    print("Loading PDFs...")
    loader = DirectoryLoader(pdf_directory, glob="*.pdf", loader_cls=PyPDFLoader)
    
    try:
        documents = loader.load()
        if not documents:
            print("No documents found. Please add PDFs to the data/pdfs directory.")
            return None
    except Exception as e:
        print(f"Error loading documents: {e}")
        return None

    # Split documents into chunks
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=100
    )
    texts = text_splitter.split_documents(documents)
    print(f"Loaded and split {len(texts)} text chunks.")
    return texts

def load_and_process_diabetes_data(csv_path="./data/diabetes.csv"):
    """Loads the diabetes dataset and creates textual summaries for the vector database."""
    print("Loading and processing diabetes dataset...")
    
    try:
        # Load the dataset
        df = pd.read_csv(csv_path)
        
        # Create a list to hold our generated text documents
        data_docs = []
        
        # 1. Create a general dataset summary
        summary_text = f"""
        Diabetes Dataset Summary:
        - Total Patients: {len(df)}
        - Average Age: {df['Age'].mean():.1f} years
        - Diabetes Prevalence: {(df['Outcome'].sum() / len(df) * 100):.1f}% of patients
        - Average Glucose Level: {df['Glucose'].mean():.1f} mg/dL
        - Average BMI: {df['BMI'].mean():.1f}
        """
        data_docs.append(Document(page_content=summary_text, metadata={"source": "diabetes_dataset", "type": "summary"}))
        
        # 2. Create insights about correlations
        # Relationship between Glucose and Outcome
        if 'Glucose' in df.columns and 'Outcome' in df.columns:
            high_glucose_diabetes = df[(df['Glucose'] > 140) & (df['Outcome'] == 1)].shape[0]
            high_glucose_total = df[df['Glucose'] > 140].shape[0]
            if high_glucose_total > 0:
                insight_text = f"""
                Clinical Insight: Among patients with high glucose levels (>140 mg/dL), 
                {(high_glucose_diabetes / high_glucose_total * 100):.1f}% were diagnosed with diabetes.
                This suggests strong correlation between elevated glucose levels and diabetes diagnosis.
                """
                data_docs.append(Document(page_content=insight_text, metadata={"source": "diabetes_dataset", "type": "insight"}))
        
        # 3. Create patient profile examples
        if 'Outcome' in df.columns:
            diabetic_count = df[df['Outcome'] == 1].shape[0]
            if diabetic_count > 0:
                diabetic_profiles = df[df['Outcome'] == 1].sample(min(5, diabetic_count), random_state=42)
                for _, row in diabetic_profiles.iterrows():
                    profile_text = f"""
                    Patient Profile (Diabetic):
                    - Age: {row.get('Age', 'N/A')}
                    - Glucose: {row.get('Glucose', 'N/A')} mg/dL
                    - Blood Pressure: {row.get('BloodPressure', 'N/A')} mmHg
                    - BMI: {row.get('BMI', 'N/A')}
                    - Diabetes Pedigree Function: {row.get('DiabetesPedigreeFunction', 'N/A')}
                    This profile represents a typical patient diagnosed with diabetes.
                    """
                    data_docs.append(Document(page_content=profile_text, metadata={"source": "diabetes_dataset", "type": "patient_profile"}))
        
        # 4. Create statistical facts about key indicators
        numeric_columns = [col for col in df.columns if pd.api.types.is_numeric_dtype(df[col])]
        for col in numeric_columns:
            if col in df.columns and df[col].notna().sum() > 0:
                fact_text = f"""
                Statistical Fact for {col}:
                - Average: {df[col].mean():.1f}
                - Minimum: {df[col].min():.1f}
                - Maximum: {df[col].max():.1f}
                - Standard Deviation: {df[col].std():.1f}
                """
                data_docs.append(Document(page_content=fact_text, metadata={"source": "diabetes_dataset", "type": "statistic"}))
        
        print(f"Created {len(data_docs)} textual documents from diabetes dataset.")
        return data_docs
        
    except Exception as e:
        print(f"Error processing diabetes data: {e}")
        return []

def load_and_process_all_sources(pdf_directory="./data/pdfs", csv_path="./data/diabetes.csv"):
    """Loads and processes both PDFs and CSV data."""
    all_documents = []
    
    # Process PDFs
    pdf_documents = load_and_process_pdfs(pdf_directory)
    if pdf_documents:
        all_documents.extend(pdf_documents)
    
    # Process CSV data
    if os.path.exists(csv_path):
        data_documents = load_and_process_diabetes_data(csv_path)
        all_documents.extend(data_documents)
    else:
        print(f"CSV file not found at {csv_path}. Proceeding without dataset.")
    
    return all_documents

def setup_vector_store(texts, persist_directory="./chroma_db"):
    """Creates and persists the vector database."""
    # Use a lightweight embedding model
    embeddings = HuggingFaceEmbeddings(
        model_name="all-MiniLM-L6-v2"  # Fast and small
    )
    
    # Create and persist the vector store
    vector_store = Chroma.from_documents(
        documents=texts,
        embedding=embeddings,
        persist_directory=persist_directory
    )
    vector_store.persist()
    print("Vector store created and persisted.")
    return vector_store

def setup_qa_chain(vector_store):
    """Sets up the question-answering chain with a small LLM."""
    print("Setting up QA chain...")
    
    # Using a small model that can run on CPU
    model_id = "google/flan-t5-small"  # Very small, good for testing
    
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    
    # Use a pipeline for text generation
    pipe = pipeline(
        "text2text-generation",
        model=model_id,
        tokenizer=tokenizer,
        max_length=512,
        device_map="auto" if torch.cuda.is_available() else None,
        torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
    )
    
    llm = HuggingFacePipeline(pipeline=pipe)
    
    # Create retrieval-based QA chain - FIXED PROMPT HANDLING
    qa_chain = RetrievalQA.from_chain_type(
        llm=llm,
        chain_type="stuff",
        retriever=vector_store.as_retriever(search_kwargs={"k": 3}),
        return_source_documents=True,
        # Remove the chain_type_kwargs or use it correctly
    )
    
    print("QA chain is ready!")
    return qa_chain
def query_diabetes_data_directly(question, csv_path="./data/diabetes.csv"):
    """Directly query the diabetes dataset with precise calculations."""
    try:
        df = pd.read_csv(csv_path)
        question_lower = question.lower()
        
        # Total patients
        if "total patients" in question_lower:
            return f"There are {len(df)} total patients in the dataset."
        
        # Diabetic patients
        elif "diabetes" in question_lower or "positive" in question_lower:
            diabetic_count = df['Outcome'].sum()
            return f"There are {diabetic_count} patients diagnosed with diabetes."
        
        # Pregnant patients - FIXED LOGIC
        elif "pregnant" in question_lower and "Pregnancies" in df.columns:
            if "how many patients" in question_lower or "how many of the patients" in question_lower:
                pregnant_patients = df[df['Pregnancies'] > 0].shape[0]
                return f"There are {pregnant_patients} patients who have been pregnant."
            else:
                total_pregnancies = df['Pregnancies'].sum()
                return f"The total number of pregnancies among all patients is {total_pregnancies}."
        
        # Glucose questions
        elif "glucose" in question_lower:
            if "highest" in question_lower or "maximum" in question_lower:
                return f"The highest glucose level is {df['Glucose'].max()} mg/dL."
            elif "lowest" in question_lower or "minimum" in question_lower:
                return f"The lowest glucose level is {df['Glucose'].min()} mg/dL."
            elif "average" in question_lower or "mean" in question_lower:
                return f"The average glucose level is {df['Glucose'].mean():.1f} mg/dL."
        
        # BMI questions
        elif "bmi" in question_lower:
            if "highest" in question_lower:
                return f"The highest BMI is {df['BMI'].max():.1f}."
            elif "lowest" in question_lower:
                return f"The lowest BMI is {df['BMI'].min():.1f}."
            elif "average" in question_lower:
                return f"The average BMI is {df['BMI'].mean():.1f}."
        
        # Age questions
        elif "age" in question_lower:
            if "oldest" in question_lower or "maximum" in question_lower:
                return f"The oldest patient is {df['Age'].max()} years old."
            elif "youngest" in question_lower or "minimum" in question_lower:
                return f"The youngest patient is {df['Age'].min()} years old."
            elif "average" in question_lower:
                return f"The average age is {df['Age'].mean():.1f} years."
        
        return None  # Let RAG handle other questions
        
    except Exception as e:
        return f"Error querying data: {str(e)}"

def get_enhanced_answer(qa_chain, question, csv_path="./data/diabetes.csv"):
    """Enhanced answer function that handles data questions directly."""
    # First try direct data query
    direct_answer = query_diabetes_data_directly(question, csv_path)
    if direct_answer:
        return direct_answer, [Document(page_content="Direct data query", metadata={"source": "diabetes_dataset", "type": "data_query"})]
    
    # Fall back to RAG for other questions
    return get_answer(qa_chain, question)
