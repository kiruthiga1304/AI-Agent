import streamlit as st
import pandas as pd
from app.rag_pipeline import load_and_process_all_sources, setup_vector_store, setup_qa_chain, get_enhanced_answer
from app.analytics import load_diabetes_data, create_diabetes_dashboard, get_diabetes_insights
import os

# Page configuration
st.set_page_config(
    page_title="Healthcare RAG Assistant",
    page_icon="🏥",
    layout="wide"
)

# Initialize session state for chat history
if "messages" not in st.session_state:
    st.session_state.messages = []
if "rag_initialized" not in st.session_state:
    st.session_state.rag_initialized = False
if "qa_chain" not in st.session_state:
    st.session_state.qa_chain = None

# Initialize RAG system
def initialize_rag():
    pdf_path = "./data/pdfs"
    csv_path = "./data/diabetes.csv"
    
    # Check if both PDFs and CSV exist
    pdfs_exist = os.path.exists(pdf_path) and any(file.endswith('.pdf') for file in os.listdir(pdf_path))
    csv_exists = os.path.exists(csv_path)
    
    if not pdfs_exist and not csv_exists:
        st.warning("Please add PDF files to 'data/pdfs/' and diabetes.csv to 'data/' folder.")
        return
    elif not pdfs_exist:
        st.warning("Please add PDF files to 'data/pdfs/' folder.")
        return
    elif not csv_exists:
        st.warning("Please add diabetes.csv to 'data/' folder.")
        return
    
    with st.spinner("Loading and processing PDFs and data. This may take a minute..."):
        texts = load_and_process_all_sources()
        if texts:
            vector_store = setup_vector_store(texts)
            qa_chain = setup_qa_chain(vector_store)
            st.session_state.rag_initialized = True
            st.session_state.qa_chain = qa_chain
            st.success("RAG system initialized successfully!")
        else:
            st.error("Failed to process documents. Please check the files.")

# Sidebar navigation
st.sidebar.title("Navigation")
page = st.sidebar.radio("Go to", ["Chat Assistant", "Data Analytics"])

# Sidebar - RAG initialization button
st.sidebar.markdown("---")
if st.sidebar.button("Initialize RAG System", help="Process PDFs and data to prepare the chatbot"):
    initialize_rag()

# Sidebar - Information
st.sidebar.markdown("---")
st.sidebar.info("""
**How to use:**
1. Add PDFs to `data/pdfs/` folder
2. Add `diabetes.csv` to `data/` folder  
3. Click 'Initialize RAG System'
4. Ask questions about healthcare or patient data
""")

# Sidebar - Status
st.sidebar.markdown("---")
st.sidebar.subheader("System Status")
if st.session_state.rag_initialized:
    st.sidebar.success("✅ RAG System Initialized")
else:
    st.sidebar.warning("❌ RAG System Not Ready")

# Main content area
if page == "Chat Assistant":
    st.title("🏥 Healthcare RAG Assistant")
    
    if not st.session_state.rag_initialized:
        st.info("Please click 'Initialize RAG System' in the sidebar to start. Make sure you have PDFs in data/pdfs/ and diabetes.csv in data/ folder.")
    else:
        st.success("RAG system is ready! Ask questions about healthcare guidelines or patient data.")
    
    # Display chat messages
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
    
    # Chat input
    if prompt := st.chat_input("Ask a healthcare question..."):
        # Add user message to chat history
        st.session_state.messages.append({"role": "user", "content": prompt})
        
        # Display user message
        with st.chat_message("user"):
            st.markdown(prompt)
        
        # Get and display assistant response
        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                response, sources = get_enhanced_answer(st.session_state.qa_chain, prompt)
                st.markdown(response)
                
                # Show sources if available
                if sources:
                    with st.expander("View sources"):
                        for i, source in enumerate(sources):
                            st.write(f"**Source {i+1}:**")
                            source_type = source.metadata.get('type', 'document')
                            st.write(f"Type: {source_type}")
                            st.write(f"Document: {source.metadata.get('source', 'Unknown')}")
                            if 'page' in source.metadata:
                                st.write(f"Page: {source.metadata.get('page', 'N/A')}")
                            st.write(f"Content: {source.page_content[:200]}...")
                            st.markdown("---")
        
        # Add assistant response to chat history
        st.session_state.messages.append({"role": "assistant", "content": response})

else:  # Data Analytics page
    st.title("📊 Diabetes Data Analytics")
    
    try:
        # Load diabetes data
        diabetes_data = load_diabetes_data()
        
        # Show dataset info
        st.subheader("Dataset Overview")
        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("Total Patients", len(diabetes_data))
        with col2:
            diabetic_count = diabetes_data['Outcome'].sum()
            st.metric("Diabetic Patients", diabetic_count)
        with col3:
            diabetes_rate = (diabetic_count / len(diabetes_data)) * 100
            st.metric("Diabetes Prevalence", f"{diabetes_rate:.1f}%")
        
        # Show textual insights
        st.subheader("Key Insights")
        insights = get_diabetes_insights(diabetes_data)
        for insight in insights:
            st.info(insight)
        
        # Show raw data
        with st.expander("View Raw Diabetes Data"):
            st.dataframe(diabetes_data)
        
        # Show basic statistics
        st.subheader("Basic Statistics")
        numeric_cols = diabetes_data.select_dtypes(include=['number']).columns
        stats_df = diabetes_data[numeric_cols].describe().round(2)
        st.dataframe(stats_df)
        
        # Create and display charts
        st.subheader("Visualizations")
        diabetes_charts = create_diabetes_dashboard(diabetes_data)
        
        col1, col2 = st.columns(2)
        with col1:
            st.pyplot(diabetes_charts['outcome_dist'])
        with col2:
            st.pyplot(diabetes_charts['glucose_boxplot'])
            
    except Exception as e:
        st.error(f"Error loading diabetes data: {e}")
        st.info("Please make sure you have a 'diabetes.csv' file in the 'data/' folder with the correct format.")