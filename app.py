import streamlit as st
import PyPDF2
from io import BytesIO
import os
from dotenv import load_dotenv
from openai import OpenAI
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores.faiss import FAISS
from langchain.schema import Document
import tempfile

# Load environment variables
load_dotenv()

# Initialize local Ollama client (DeepSeek running locally)
client = OpenAI(
    base_url="http://localhost:11434/v1",  # Ollama's local endpoint
    api_key="ollama"  # Not needed for local, but required by OpenAI client
)

class PDFChatApp:
    def __init__(self):
        self.embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=200,
            length_function=len
        )
        
    def extract_text_from_pdf(self, pdf_file):
        """Extract text from uploaded PDF file"""
        try:
            pdf_reader = PyPDF2.PdfReader(BytesIO(pdf_file.read()))
            text = ""
            for page in pdf_reader.pages:
                text += page.extract_text() + "\n"
            return text
        except Exception as e:
            st.error(f"Error reading PDF: {str(e)}")
            return None
    
    def create_vector_store(self, text):
        """Create vector store from text"""
        try:
            # Split text into chunks
            chunks = self.text_splitter.split_text(text)
            
            # Create documents
            documents = [Document(page_content=chunk) for chunk in chunks]
            
            # Create vector store
            vector_store = FAISS.from_documents(documents, self.embeddings)
            return vector_store
        except Exception as e:
            st.error(f"Error creating vector store: {str(e)}")
            return None
    
    def get_relevant_context(self, vector_store, query, k=3):
        """Retrieve relevant context from vector store"""
        try:
            docs = vector_store.similarity_search(query, k=k)
            context = "\n\n".join([doc.page_content for doc in docs])
            return context
        except Exception as e:
            st.error(f"Error retrieving context: {str(e)}")
            return ""
    
    def chat_with_deepseek(self, query, context):
        """Chat with local DeepSeek using the provided context"""
        try:
            prompt = f"""You are a helpful AI assistant that answers questions based on the provided PDF content. 
            Use the following context from the PDF to answer the user's question. If the answer cannot be found in the context, 
            say so clearly.

            Context from PDF:
            {context}

            User Question: {query}

            Please provide a detailed and accurate answer based on the PDF content:"""

            response = client.chat.completions.create(
                model="deepseek-llm:7b",  # Local model name
                messages=[
                    {"role": "system", "content": "You are a helpful assistant that answers questions based on PDF content."},
                    {"role": "user", "content": prompt}
                ],
                temperature=0.3,
                max_tokens=1000
            )
            
            return response.choices[0].message.content
        except Exception as e:
            st.error(f"Error communicating with local DeepSeek: {str(e)}")
            return "Sorry, I encountered an error while processing your request. Make sure Ollama is running with the DeepSeek model."

def main():
    st.set_page_config(
        page_title="Chat with PDF - Local DeepSeek",
        page_icon="📄",
        layout="wide"
    )
    
    st.title("📄 Chat with PDF using Local DeepSeek")
    st.markdown("Upload a PDF file and ask questions about its content using locally running DeepSeek!")
    
    # Initialize the app
    if 'app' not in st.session_state:
        st.session_state.app = PDFChatApp()
    
    # Initialize chat history
    if 'chat_history' not in st.session_state:
        st.session_state.chat_history = []
    
    # Initialize vector store
    if 'vector_store' not in st.session_state:
        st.session_state.vector_store = None
    
    # Sidebar for PDF upload and model info
    with st.sidebar:
        st.header("📁 Upload PDF")
        uploaded_file = st.file_uploader(
            "Choose a PDF file",
            type="pdf",
            help="Upload a PDF file to start chatting with its content"
        )
        
        if uploaded_file is not None:
            with st.spinner("Processing PDF..."):
                # Extract text from PDF
                text = st.session_state.app.extract_text_from_pdf(uploaded_file)
                
                if text:
                    # Create vector store
                    st.session_state.vector_store = st.session_state.app.create_vector_store(text)
                    
                    if st.session_state.vector_store:
                        st.success("✅ PDF processed successfully!")
                        st.info(f"📊 Extracted {len(text)} characters from PDF")
                    else:
                        st.error("❌ Failed to process PDF")
        
        # Model information
        st.header("🤖 Model Information")
        st.info("""
        **Running Locally:**
        - Model: DeepSeek-LLM-7B
        - Hardware: RTX 3080 Ti
        - Privacy: 100% Local
        - No internet required
        """)
        
        # System status
        st.header("⚙️ System Status")
        try:
            # Test if Ollama is running
            test_response = client.chat.completions.create(
                model="deepseek-llm:7b",
                messages=[{"role": "user", "content": "Hello"}],
                max_tokens=10
            )
            st.success("🟢 DeepSeek Model: Online")
        except Exception as e:
            st.error("🔴 DeepSeek Model: Offline")
            st.error("Please make sure Ollama is running")
        
        if st.button("Clear Chat History"):
            st.session_state.chat_history = []
            st.rerun()
    
    # Main chat interface
    col1, col2 = st.columns([2, 1])
    
    with col1:
        st.header("💬 Chat Interface")
        
        # Display chat history
        for i, (question, answer) in enumerate(st.session_state.chat_history):
            with st.container():
                st.markdown(f"**🙋 You:** {question}")
                st.markdown(f"**🤖 DeepSeek:** {answer}")
                st.divider()
        
        # Chat input
        if st.session_state.vector_store is not None:
            user_question = st.text_input(
                "Ask a question about the PDF:",
                placeholder="What is this document about?",
                key="user_input"
            )
            
            col_send, col_clear = st.columns([1, 4])
            with col_send:
                send_button = st.button("Send", type="primary")
            
            if send_button and user_question:
                with st.spinner("Thinking..."):
                    # Get relevant context
                    context = st.session_state.app.get_relevant_context(
                        st.session_state.vector_store, 
                        user_question
                    )
                    
                    # Get response from local DeepSeek
                    response = st.session_state.app.chat_with_deepseek(
                        user_question, 
                        context
                    )
                    
                    # Add to chat history
                    st.session_state.chat_history.append((user_question, response))
                    
                    # Rerun to update the display
                    st.rerun()
        else:
            st.info("👆 Please upload a PDF file in the sidebar to start chatting!")
    
    with col2:
        st.header("📋 Instructions")
        st.markdown("""
        **How to use:**
        1. Upload a PDF file using the sidebar
        2. Wait for the processing to complete
        3. Ask questions about the PDF content
        4. Get AI-powered answers from local DeepSeek
        
        **Features:**
        - 🔍 Semantic search through PDF content
        - 🤖 Powered by local DeepSeek-LLM-7B
        - 💾 Chat history preservation
        - 📊 Efficient text chunking and embedding
        - 🔒 100% Private - everything runs locally
        
        **Tips:**
        - Ask specific questions for better results
        - Try different phrasings if needed
        - Clear chat history to start fresh
        - Model runs entirely on your hardware
        """)
        
        # Performance info
        st.header("⚡ Performance")
        if st.session_state.vector_store is not None:
            st.success("✅ PDF Ready for Questions!")
            st.info("Model loaded on RTX 3080 Ti for fast responses")
        else:
            st.warning("⚠️ No PDF uploaded yet")
        
        # Hardware utilization (optional)
        st.header("🖥️ Hardware")
        st.info("""
        **Your System:**
        - CPU: AMD Ryzen 9 6900HX
        - GPU: RTX 3080 Ti (16GB)
        - RAM: 14GB
        - Model Size: 4GB VRAM
        """)

if __name__ == "__main__":
    main()
