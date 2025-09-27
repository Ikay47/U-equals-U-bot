import streamlit as st
import os
from dotenv import load_dotenv
import json
from src.pdf_processor import extract_text_from_pdf, chunk_text
from src.embeddings import EmbeddingManager
from src.retrieval import RAGRetriever
from src.llm_handler import LLMHandler

# Load environment variables
load_dotenv()

# Page config
st.set_page_config(
    page_title="U equals U - Healthcare Decision Support",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# Enhanced Professional Medical CSS
st.markdown("""
<style>
    /* Import Google Fonts */
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&family=Playfair+Display:wght@400;600;700&display=swap');

    /* Enhanced Medical Color Palette */
    :root {
        --primary-blue: #1565C0;
        --secondary-blue: #42A5F5;
        --accent-green: #00BCD4;
        --success-green: #4CAF50;
        --warning-orange: #FF9800;
        --error-red: #F44336;
        --light-blue: #E3F2FD;
        --mint-fresh: #E8F5E8;
        --pure-white: #FFFFFF;
        --text-dark: #1A1A1A;
        --text-medium: #424242;
        --text-light: #757575;
        --border-light: #E0E0E0;
        --shadow-light: rgba(0, 0, 0, 0.08);
        --shadow-medium: rgba(0, 0, 0, 0.12);
        --gradient-primary: linear-gradient(135deg, #1565C0 0%, #00BCD4 100%);
        --gradient-secondary: linear-gradient(135deg, #42A5F5 0%, #4CAF50 100%);
    }

    /* Global Styles */
    .stApp {
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
        background: linear-gradient(135deg, var(--light-blue) 0%, var(--mint-fresh) 50%, #F8FFFE 100%);
        color: var(--text-dark);
    }

    /* Hide Streamlit Elements */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    header {visibility: hidden;}
    .stDeployButton {display: none;}

    /* Enhanced Header */
    .premium-header {
        background: var(--gradient-primary);
        color: var(--pure-white);
        padding: 3rem 2rem;
        border-radius: 24px;
        margin-bottom: 3rem;
        text-align: center;
        box-shadow: 0 12px 40px rgba(21, 101, 192, 0.2);
        position: relative;
        overflow: hidden;
    }

    .premium-header::before {
        content: '';
        position: absolute;
        top: 0;
        left: 0;
        right: 0;
        bottom: 0;
        background: url("data:image/svg+xml,%3Csvg width='60' height='60' viewBox='0 0 60 60' xmlns='http://www.w3.org/2000/svg'%3E%3Cg fill='none' fill-rule='evenodd'%3E%3Cg fill='%23ffffff' fill-opacity='0.03'%3E%3Ccircle cx='30' cy='30' r='4'/%3E%3Ccircle cx='10' cy='10' r='2'/%3E%3Ccircle cx='50' cy='10' r='2'/%3E%3Ccircle cx='10' cy='50' r='2'/%3E%3Ccircle cx='50' cy='50' r='2'/%3E%3C/g%3E%3C/g%3E%3C/svg%3E");
        animation: subtle-float 25s ease-in-out infinite;
    }

    @keyframes subtle-float {
        0%, 100% { transform: translateY(0px) rotate(0deg); }
        25% { transform: translateY(-10px) rotate(1deg); }
        50% { transform: translateY(-5px) rotate(-1deg); }
        75% { transform: translateY(-15px) rotate(0.5deg); }
    }

    .premium-header h1 {
        font-family: 'Playfair Display', serif;
        font-size: 3.2rem;
        font-weight: 700;
        margin-bottom: 0.8rem;
        position: relative;
        z-index: 2;
        text-shadow: 0 2px 4px rgba(0,0,0,0.1);
    }

    .premium-header .tagline {
        font-size: 1.3rem;
        font-weight: 500;
        opacity: 0.95;
        margin-bottom: 0.5rem;
        position: relative;
        z-index: 2;
    }

    .premium-header .subtitle {
        font-size: 1rem;
        opacity: 0.85;
        font-weight: 400;
        position: relative;
        z-index: 2;
    }

    /* Enhanced Welcome Section */
    .welcome-hero {
        background: var(--pure-white);
        border-radius: 20px;
        padding: 4rem 3rem;
        margin-bottom: 3rem;
        box-shadow: 0 8px 32px var(--shadow-light);
        border: 1px solid var(--border-light);
        position: relative;
    }

    .hero-icon-container {
        width: 100px;
        height: 100px;
        background: var(--gradient-primary);
        border-radius: 24px;
        display: flex;
        align-items: center;
        justify-content: center;
        margin: 0 auto 2rem auto;
        box-shadow: 0 8px 24px rgba(21, 101, 192, 0.3);
        font-size: 3rem;
        transition: transform 0.3s ease;
    }

    .hero-icon-container:hover {
        transform: scale(1.05);
    }

    .hero-title {
        font-family: 'Playfair Display', serif;
        font-size: 3rem;
        font-weight: 700;
        color: var(--primary-blue);
        text-align: center;
        margin-bottom: 1rem;
        line-height: 1.2;
    }

    .hero-description {
        font-size: 1.25rem;
        color: var(--text-medium);
        text-align: center;
        line-height: 1.6;
        max-width: 600px;
        margin: 0 auto;
        text-align: center !important;
    }

    /* Enhanced Feature Cards */
    .features-showcase {
        display: grid;
        grid-template-columns: repeat(auto-fit, minmax(320px, 1fr));
        gap: 2rem;
        margin: 3rem 0;
    }

    .feature-premium {
        background: var(--pure-white);
        padding: 2.5rem 2rem;
        border-radius: 16px;
        text-align: center;
        box-shadow: 0 8px 32px var(--shadow-light);
        border: 1px solid var(--border-light);
        transition: all 0.3s ease;
        position: relative;
        overflow: hidden;
    }

    .feature-premium::before {
        content: '';
        position: absolute;
        top: 0;
        left: 0;
        right: 0;
        height: 4px;
        background: var(--gradient-primary);
    }

    .feature-premium:nth-child(2)::before {
        background: var(--gradient-secondary);
    }

    .feature-premium:nth-child(3)::before {
        background: linear-gradient(135deg, #FF6B35 0%, #F7931E 100%);
    }

    .feature-premium:hover {
        transform: translateY(-8px);
        box-shadow: 0 16px 48px var(--shadow-medium);
    }

    .feature-icon-premium {
        font-size: 3.5rem;
        margin-bottom: 1.5rem;
        height: 80px;
        display: flex;
        align-items: center;
        justify-content: center;
    }

    .feature-premium h3 {
        color: var(--text-dark);
        font-size: 1.4rem;
        font-weight: 600;
        margin-bottom: 1rem;
        font-family: 'Inter', sans-serif;
    }

    .feature-premium p {
        color: var(--text-medium);
        font-size: 1rem;
        line-height: 1.6;
        font-weight: 400;
    }

    /* Enhanced Chat Interface */
    .chat-premium {
        background: var(--pure-white);
        border-radius: 20px;
        box-shadow: 0 8px 32px var(--shadow-light);
        border: 1px solid var(--border-light);
        overflow: hidden;
        margin-bottom: 3rem;
    }

    .chat-header-premium {
        background: var(--gradient-primary);
        color: var(--pure-white);
        padding: 1.5rem 2rem;
        font-weight: 600;
        font-size: 1.1rem;
        display: flex;
        align-items: center;
        gap: 0.5rem;
    }

    /* Enhanced Sample Questions */
    .questions-premium {
        background: var(--pure-white);
        border-radius: 20px;
        padding: 2.5rem;
        margin: 3rem 0;
        box-shadow: 0 8px 32px var(--shadow-light);
        border: 1px solid var(--border-light);
        position: relative;
    }

    .questions-premium::before {
        content: '';
        position: absolute;
        top: 0;
        left: 0;
        right: 0;
        height: 4px;
        background: linear-gradient(90deg, var(--accent-green) 0%, var(--success-green) 100%);
        border-radius: 20px 20px 0 0;
    }

    .questions-header {
        color: var(--text-dark);
        font-size: 1.5rem;
        font-weight: 600;
        text-align: center;
        margin-bottom: 2rem;
        display: flex;
        align-items: center;
        justify-content: center;
        gap: 0.5rem;
    }

    .question-card-premium {
        background: linear-gradient(135deg, var(--light-blue) 0%, var(--mint-fresh) 100%);
        padding: 1.25rem 1.5rem;
        border-radius: 12px;
        margin-bottom: 1rem;
        border: 1px solid var(--border-light);
        transition: all 0.2s ease;
        cursor: default;
    }

    .question-card-premium:hover {
        transform: translateY(-2px);
        box-shadow: 0 4px 16px var(--shadow-light);
    }

    .question-text {
        color: var(--text-dark);
        font-size: 1rem;
        font-weight: 500;
        line-height: 1.4;
    }

    /* Enhanced Chat Messages */
    .stChatMessage {
        background: var(--pure-white) !important;
        border-radius: 16px !important;
        margin-bottom: 1.5rem !important;
        box-shadow: 0 4px 16px var(--shadow-light) !important;
        border: 1px solid var(--border-light) !important;
        padding: 1rem !important;
    }

    .stChatMessage[data-testid="user-message"] {
        background: var(--gradient-primary) !important;
        color: var(--pure-white) !important;
    }

    .stChatMessage[data-testid="assistant-message"] {
        background: var(--pure-white) !important;
        color: var(--text-dark) !important;
    }

    .stChatMessage .stMarkdown {
        color: var(--text-dark) !important;
        font-size: 1rem !important;
        line-height: 1.6 !important;
    }

    .stChatMessage[data-testid="user-message"] .stMarkdown {
        color: var(--pure-white) !important;
    }

    /* Enhanced Chat Input */
    .stChatInputContainer {
        background: var(--pure-white) !important;
        border-radius: 30px !important;
        border: 2px solid var(--border-light) !important;
        box-shadow: 0 4px 20px var(--shadow-light) !important;
        transition: all 0.2s ease !important;
    }

    .stChatInputContainer:focus-within {
        border-color: var(--primary-blue) !important;
        box-shadow: 0 4px 24px rgba(21, 101, 192, 0.2) !important;
    }

    .stChatInputContainer input {
        border: none !important;
        font-size: 1.1rem !important;
        color: var(--text-dark) !important;
        background: transparent !important;
        padding: 1rem 1.5rem !important;
        font-weight: 400 !important;
    }

    .stChatInputContainer input::placeholder {
        color: var(--text-light) !important;
        font-style: italic !important;
    }

    .stChatInputContainer button {
        background: var(--gradient-primary) !important;
        border: none !important;
        border-radius: 24px !important;
        color: var(--pure-white) !important;
        padding: 0.75rem 1.5rem !important;
        font-weight: 500 !important;
        transition: all 0.2s ease !important;
    }

    .stChatInputContainer button:hover {
        transform: scale(1.05) !important;
        box-shadow: 0 4px 12px rgba(21, 101, 192, 0.3) !important;
    }

    /* Enhanced Sidebar */
    .css-1d391kg {
        background: var(--pure-white) !important;
        border-right: 1px solid var(--border-light) !important;
    }

    .sidebar-premium {
        background: linear-gradient(135deg, var(--light-blue) 0%, var(--mint-fresh) 100%);
        padding: 1.5rem;
        border-radius: 16px;
        margin-bottom: 1.5rem;
        border: 1px solid var(--border-light);
    }

    /* Enhanced Author Section */
    .author-premium {
        background: var(--gradient-primary);
        color: var(--pure-white);
        padding: 2rem;
        border-radius: 20px;
        text-align: center;
        margin-top: 2rem;
        box-shadow: 0 8px 24px rgba(21, 101, 192, 0.2);
    }

    .author-premium h4 {
        font-size: 1rem;
        margin-bottom: 0.5rem;
        font-weight: 500;
        opacity: 0.9;
    }

    .author-premium h3 {
        font-family: 'Playfair Display', serif;
        font-size: 1.4rem;
        font-weight: 600;
        margin-bottom: 0.5rem;
    }

    .author-premium p {
        margin: 0.25rem 0;
        opacity: 0.9;
        font-weight: 400;
    }

    .author-premium a {
        color: var(--light-blue);
        text-decoration: none;
        font-weight: 500;
        transition: all 0.2s ease;
    }

    .author-premium a:hover {
        color: var(--pure-white);
        text-decoration: underline;
    }

    /* Enhanced Status Indicators */
    .status-premium-success {
        background: linear-gradient(135deg, var(--success-green) 0%, #66BB6A 100%);
        color: var(--pure-white);
        padding: 1rem;
        border-radius: 12px;
        font-weight: 500;
        text-align: center;
        box-shadow: 0 4px 12px rgba(76, 175, 80, 0.3);
    }

    .status-premium-warning {
        background: linear-gradient(135deg, var(--warning-orange) 0%, #FFB74D 100%);
        color: var(--pure-white);
        padding: 1rem;
        border-radius: 12px;
        font-weight: 500;
        text-align: center;
        box-shadow: 0 4px 12px rgba(255, 152, 0, 0.3);
    }

    /* Enhanced Expanders */
    .streamlit-expanderHeader {
        background: var(--light-blue) !important;
        border: 1px solid var(--border-light) !important;
        border-radius: 12px !important;
        color: var(--text-dark) !important;
        font-weight: 500 !important;
        padding: 1rem !important;
    }

    .streamlit-expanderContent {
        background: var(--pure-white) !important;
        color: var(--text-dark) !important;
        padding: 1rem !important;
        border: 1px solid var(--border-light) !important;
        border-top: none !important;
        border-radius: 0 0 12px 12px !important;
    }

    /* Enhanced Buttons */
    .stButton > button {
        background: linear-gradient(135deg, var(--light-blue) 0%, var(--mint-fresh) 100%) !important;
        border: 1px solid var(--border-light) !important;
        color: var(--text-dark) !important;
        border-radius: 12px !important;
        padding: 0.75rem 1.25rem !important;
        font-weight: 500 !important;
        transition: all 0.2s ease !important;
        width: 100% !important;
        font-size: 0.95rem !important;
    }

    .stButton > button:hover {
        background: var(--gradient-primary) !important;
        color: var(--pure-white) !important;
        transform: translateY(-2px) !important;
        box-shadow: 0 6px 20px rgba(21, 101, 192, 0.3) !important;
    }

    /* Enhanced Metrics */
    .metric-premium {
        background: var(--pure-white);
        padding: 1.5rem;
        border-radius: 12px;
        text-align: center;
        box-shadow: 0 4px 16px var(--shadow-light);
        border-top: 3px solid var(--success-green);
        border: 1px solid var(--border-light);
    }

    /* Enhanced Loading */
    .stSpinner {
        color: var(--primary-blue) !important;
    }

    /* Instruction Text */
    .instruction-premium {
        text-align: center;
        margin-top: 2rem;
        padding: 1.5rem;
        background: linear-gradient(135deg, var(--light-blue) 0%, var(--mint-fresh) 100%);
        border-radius: 16px;
        border: 1px solid var(--border-light);
    }

    .instruction-text {
        color: var(--text-medium);
        font-size: 1.1rem;
        font-style: italic;
        font-weight: 400;
    }

    /* Responsive Design */
    @media (max-width: 768px) {
        .premium-header h1 {
            font-size: 2.5rem;
        }

        .hero-title {
            font-size: 2.2rem;
        }

        .features-showcase {
            grid-template-columns: 1fr;
            gap: 1.5rem;
        }

        .welcome-hero {
            padding: 2.5rem 2rem;
        }

        .questions-premium {
            padding: 2rem 1.5rem;
        }
    }

    /* Enhanced Action Buttons */
    .action-buttons-container {
        position: fixed;
        top: 20px;
        right: 20px;
        z-index: 1000;
        display: flex;
        gap: 10px;
    }

    .action-btn {
        background: var(--gradient-primary) !important;
        color: var(--pure-white) !important;
        border: none !important;
        border-radius: 25px !important;
        padding: 10px 20px !important;
        font-weight: 600 !important;
        font-size: 0.9rem !important;
        box-shadow: 0 4px 15px rgba(21, 101, 192, 0.3) !important;
        transition: all 0.2s ease !important;
        cursor: pointer !important;
        display: flex !important;
        align-items: center !important;
        gap: 8px !important;
    }

    .action-btn:hover {
        transform: translateY(-2px) !important;
        box-shadow: 0 6px 20px rgba(21, 101, 192, 0.4) !important;
        background: var(--gradient-secondary) !important;
    }

    .action-btn-secondary {
        background: linear-gradient(135deg, var(--text-medium) 0%, var(--text-dark) 100%) !important;
    }

    .action-btn-secondary:hover {
        background: linear-gradient(135deg, var(--text-dark) 0%, var(--primary-blue) 100%) !important;
    }
</style>
""", unsafe_allow_html=True)

# Initialize session state
if 'messages' not in st.session_state:
    st.session_state.messages = []
if 'system_ready' not in st.session_state:
    st.session_state.system_ready = False
if 'system_initialized' not in st.session_state:
    st.session_state.system_initialized = False


@st.cache_resource
def initialize_system():
    """Initialize the RAG system"""
    try:
        embedding_manager = EmbeddingManager()
        retriever = RAGRetriever(embedding_manager)
        llm_handler = LLMHandler()
        return embedding_manager, retriever, llm_handler, True
    except Exception as e:
        st.error(f"Error initializing system: {e}")
        return None, None, None, False


def auto_process_pdf():
    """Auto-process PDF if it exists and hasn't been processed"""
    pdf_path = "data/National Guidelines For HIV Prevention Treatment and Care-2024.pdf"
    processed_chunks_path = "data/processed_chunks.json"

    if os.path.exists(pdf_path) and not os.path.exists(processed_chunks_path):
        st.info("📄 Found PDF file. Processing guidelines...")

        try:
            with st.spinner("Processing PDF... This may take a few minutes."):
                progress_bar = st.progress(0)
                status_text = st.empty()

                status_text.text("Step 1/4: Extracting text from PDF...")
                progress_bar.progress(20)
                chunks = extract_text_from_pdf(pdf_path)

                status_text.text("Step 2/4: Creating text chunks...")
                progress_bar.progress(40)
                final_chunks = chunk_text(chunks)

                status_text.text("Step 3/4: Saving processed data...")
                progress_bar.progress(60)
                os.makedirs("data", exist_ok=True)
                with open(processed_chunks_path, "w", encoding='utf-8') as f:
                    json.dump(final_chunks, f, indent=2)

                status_text.text("Step 4/4: Creating vector embeddings...")
                progress_bar.progress(80)
                embedding_manager = EmbeddingManager()
                result = embedding_manager.add_documents(final_chunks)
                progress_bar.progress(100)

                progress_bar.empty()
                status_text.empty()

                st.success(f"✅ Successfully processed PDF: {result}")
                st.session_state.system_ready = True

                col1, col2, col3 = st.columns(3)
                with col1:
                    st.metric("Total Pages", len(chunks))
                with col2:
                    st.metric("Text Chunks", len(final_chunks))
                with col3:
                    st.metric("Status", "✅ Ready")

                st.balloons()

        except Exception as e:
            st.error(f"❌ Error processing PDF: {str(e)}")
            return False

    elif os.path.exists(processed_chunks_path):
        st.session_state.system_ready = True
        return True
    elif not os.path.exists(pdf_path):
        return False

    return True


def display_system_status():
    """Display system status in collapsible sidebar"""
    with st.expander("📊 System Status", expanded=False):
        pdf_exists = os.path.exists("data/National Guidelines For HIV Prevention Treatment and Care-2024.pdf")
        chunks_exist = os.path.exists("data/processed_chunks.json")
        vectorstore_exists = os.path.exists("vectorstore")

        if pdf_exists:
            st.markdown("✅ **PDF File:** Found")
        else:
            st.markdown("❌ **PDF File:** Missing")

        if chunks_exist:
            st.markdown("✅ **Processed Data:** Ready")
        else:
            st.markdown("❌ **Processed Data:** Missing")

        if vectorstore_exists:
            st.markdown("✅ **Vector Database:** Ready")
        else:
            st.markdown("❌ **Vector Database:** Missing")

        if all([pdf_exists, chunks_exist, vectorstore_exists]):
            st.markdown('<div class="status-premium-success">🎉 System Ready!</div>', unsafe_allow_html=True)
            st.session_state.system_ready = True
        else:
            st.markdown('<div class="status-premium-warning">⚠️ Setup Required</div>', unsafe_allow_html=True)
            st.session_state.system_ready = False

        if chunks_exist:
            try:
                with open("data/processed_chunks.json", "r", encoding='utf-8') as f:
                    chunks_data = json.load(f)
                st.metric("Total Chunks", len(chunks_data))
            except:
                pass


def display_setup_instructions():
    """Display setup instructions in collapsible section"""
    with st.expander("📋 Setup Instructions", expanded=False):
        st.markdown("""
        ### Getting Started:

        1. **PDF File**: Place your HIV guidelines PDF in the `data/` folder with the exact name:
           `National Guidelines For HIV Prevention Treatment and Care-2024.pdf`

        2. **API Key**: Add your OpenAI API key to the `.env` file:
           ```
           OPENAI_API_KEY=your_api_key_here
           ```

        3. **Dependencies**: Make sure all required packages are installed:
           ```bash
           pip install streamlit openai chromadb sentence-transformers pdfplumber python-dotenv
           ```
        """)

        if not os.getenv('OPENAI_API_KEY'):
            st.warning("⚠️ OpenAI API key not found in .env file")
        else:
            st.success("✅ OpenAI API key configured")


def display_sample_questions():
    """Display sample questions as examples"""
    if len(st.session_state.messages) == 0:
        st.markdown("""
        <div class="questions-premium">
            <div class="questions-header">
                💡 Example Questions You Can Ask
            </div>
        </div>
        """, unsafe_allow_html=True)

        sample_questions = [
            "What are the first-line ART regimens for adults?",
            "What are the CD4 criteria for starting HIV treatment?",
            "How should viral load monitoring be conducted?",
            "What are the prevention methods for HIV transmission?",
            "What are the side effects of common HIV medications?",
            "What is the window period for HIV testing?"
        ]

        col1, col2 = st.columns(2)

        with col1:
            for i in [0, 2, 4]:
                if i < len(sample_questions):
                    st.markdown(f"""
                    <div class="question-card-premium">
                        <div class="question-text">❓ {sample_questions[i]}</div>
                    </div>
                    """, unsafe_allow_html=True)

        with col2:
            for i in [1, 3, 5]:
                if i < len(sample_questions):
                    st.markdown(f"""
                    <div class="question-card-premium">
                        <div class="question-text">❓ {sample_questions[i]}</div>
                    </div>
                    """, unsafe_allow_html=True)

        st.markdown("""
        <div class="instruction-premium">
            <div class="instruction-text">
                Type your question in the chat box below to get started! 👇
            </div>
        </div>
        """, unsafe_allow_html=True)


def display_welcome_screen():
    """Display enhanced welcome screen"""
    if len(st.session_state.messages) == 0:
        st.markdown("""
        
        """, unsafe_allow_html=True)

        st.markdown('<div class="features-showcase">', unsafe_allow_html=True)

        col1, col2, col3 = st.columns(3)

        with col1:
            st.markdown("""
            <div class="feature-premium">
                <div class="feature-icon-premium">🛡️</div>
                <h3>Evidence-Based</h3>
                <p>Built on current national healthcare guidelines and peer-reviewed clinical evidence</p>
            </div>
            """, unsafe_allow_html=True)

        with col2:
            st.markdown("""
            <div class="feature-premium">
                <div class="feature-icon-premium">📚</div>
                <h3>Referenced Sources</h3>
                <p>Every response includes clear references to specific guidelines and recommendations</p>
            </div>
            """, unsafe_allow_html=True)

        with col3:
            st.markdown("""
            <div class="feature-premium">
                <div class="feature-icon-premium">👨‍⚕️</div>
                <h3>Healthcare Focused</h3>
                <p>Specifically designed for healthcare professionals and informed patients</p>
            </div>
            """, unsafe_allow_html=True)

        st.markdown('</div>', unsafe_allow_html=True)


def display_author_info():
    """Display enhanced author information"""
    st.markdown("""
    <div class="author-premium">
        <h4>👨‍⚕️ Developed by</h4>
        <h3>Ikenna Theodore Ugwu</h3>
        <p>Healthcare Data Scientist</p>
        <p>MBBS, MPH</p>
        <p><a href="https://www.linkedin.com/in/ikenna-ugwu-716b9b18b/" target="_blank">
            LinkedIn Profile →
        </a></p>
    </div>
    """, unsafe_allow_html=True)


def display_action_buttons():
    """Display prominent action buttons for clear chat and refresh"""
    # Create a container at the top of the page for action buttons
    col1, col2, col3 = st.columns([3, 1, 1])

    with col2:
        if st.button("🗑️ Clear Chat", key="main_clear", use_container_width=True, type="primary"):
            st.session_state.messages = []
            st.rerun()

    with col3:
        if st.button("🔄 Refresh", key="main_refresh", use_container_width=True, type="secondary"):
            st.rerun()


def display_chat_controls():
    """Display chat control buttons when chat is active"""
    if len(st.session_state.messages) > 0:
        st.markdown("<br>", unsafe_allow_html=True)

        # Create a centered container for chat controls
        col1, col2, col3, col4, col5 = st.columns([2, 1, 1, 1, 2])

        with col2:
            if st.button("🗑️ Clear Chat", key="chat_clear", use_container_width=True, help="Clear all messages"):
                st.session_state.messages = []
                st.rerun()

        with col3:
            if st.button("🔄 Refresh", key="chat_refresh", use_container_width=True, help="Refresh the page"):
                st.rerun()

        with col4:
            if st.button("📊 Stats", key="chat_stats", use_container_width=True, help="Show chat statistics"):
                with st.expander("📊 Chat Statistics", expanded=True):
                    user_messages = len([msg for msg in st.session_state.messages if msg["role"] == "user"])
                    assistant_messages = len([msg for msg in st.session_state.messages if msg["role"] == "assistant"])

                    col_a, col_b = st.columns(2)
                    with col_a:
                        st.metric("Your Questions", user_messages)
                    with col_b:
                        st.metric("AI Responses", assistant_messages)
    """Display enhanced author information"""
    st.markdown("""
    <div class="author-premium">
        <h4>👨‍⚕️ Developed by</h4>
        <h3>Ikenna Theodore Ugwu</h3>
        <p>Healthcare Data Scientist</p>
        <p>MBBS, MPH</p>
        <p><a href="https://www.linkedin.com/in/ikenna-ugwu-716b9b18b/" target="_blank">
            LinkedIn Profile →
        </a></p>
    </div>
    """, unsafe_allow_html=True)


def main_chat():
    """Enhanced main chat interface"""
    # Display action buttons at the top
    display_action_buttons()

    st.markdown("""
    <div class="premium-header">
        <h1>🩺 U equals U</h1>
        <div class="tagline">Healthcare Decision Support</div>
        <div class="subtitle">AI-powered assistant based on National Guidelines For HIV Prevention Treatment and Care-2024</div>
    </div>
    """, unsafe_allow_html=True)

    # Initialize system
    embedding_manager, retriever, llm_handler, success = initialize_system()

    if not success:
        st.error("❌ System initialization failed. Please check your setup and API keys.")
        return

    # Show welcome screen only if no messages exist
    if len(st.session_state.messages) == 0:
        display_welcome_screen()
    else:
        # Chat interface header when messages exist
        st.markdown("""
        <div class="chat-premium">
            <div class="chat-header-premium">💬 Chat with the Guidelines Assistant</div>
        </div>
        """, unsafe_allow_html=True)

        # Display chat controls when chat is active
        display_chat_controls()

    # Display chat messages
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            if message["role"] == "assistant" and "sources" in message:
                with st.expander("📚 View Sources", expanded=False):
                    for i, source in enumerate(message["sources"], 1):
                        st.markdown(f"**Source {i}:** {source}")

    # Enhanced chat input
    if prompt := st.chat_input(
            "Ask about HIV/AIDS guidelines... (e.g., 'What are the first-line treatments for HIV?')"):
        # Add user message
        st.session_state.messages.append({"role": "user", "content": prompt})

        # Display user message immediately
        with st.chat_message("user"):
            st.markdown(prompt)

        # Generate response
        with st.chat_message("assistant"):
            with st.spinner("🔍 Searching through guidelines..."):
                try:
                    # Generate response with full conversation history
                    conversation_history = ""
                    if len(st.session_state.messages) > 0:
                        # Include recent conversation for context
                        recent_messages = st.session_state.messages[-6:]  # Last 6 messages
                        conversation_history = "\n\nRECENT CONVERSATION HISTORY:\n"
                        for msg in recent_messages:
                            role = "User" if msg["role"] == "user" else "Assistant"
                            conversation_history += f"{role}: {msg['content']}\n\n"

                    # Retrieve context
                    context_data = retriever.retrieve_context(prompt, conversation_history)

                    if not context_data["context"]:
                        response_text = "I apologize, but I couldn't find relevant information in the HIV guidelines for your question. Please try rephrasing your question or ask about HIV prevention, treatment, or care topics covered in the guidelines."
                        sources = []
                    else:
                        # Generate response
                        response_data = llm_handler.generate_response(
                            prompt,
                            context_data["context"],
                            context_data["sources"],
                            conversation_history
                        )

                        if response_data["success"]:
                            response_text = response_data["response"]
                            sources = response_data["sources"]
                        else:
                            response_text = "I'm sorry, I encountered an error while generating a response. Please try again."
                            sources = []

                    # Display response
                    st.markdown(response_text)

                    # Show sources if available
                    if sources:
                        with st.expander("📚 View Sources", expanded=False):
                            for i, source in enumerate(sources, 1):
                                st.markdown(f"**Source {i}:** {source}")

                    # Add to session state
                    st.session_state.messages.append({
                        "role": "assistant",
                        "content": response_text,
                        "sources": sources
                    })

                except Exception as e:
                    error_msg = f"I apologize, but I encountered an error: {str(e)}. Please try again."
                    st.error(error_msg)
                    st.session_state.messages.append({
                        "role": "assistant",
                        "content": error_msg,
                        "sources": []
                    })


def main():
    """Enhanced main application function"""
    # Enhanced Sidebar
    with st.sidebar:
        st.markdown('<div class="sidebar-premium">', unsafe_allow_html=True)

        # Author info at top
        display_author_info()

        st.markdown("---")

        # Collapsible system status
        display_system_status()

        # Collapsible setup instructions
        display_setup_instructions()

        st.markdown("---")

        # Enhanced control buttons
        st.markdown("### 🔧 Controls")

        col1, col2 = st.columns(2)

        with col1:
            if st.button("🔄 Refresh", use_container_width=True):
                st.rerun()

        with col2:
            if st.button("🗑️ Clear Chat", use_container_width=True):
                st.session_state.messages = []
                st.rerun()

        if st.button("🔄 Reset System", use_container_width=True):
            # Clear processed data
            if os.path.exists("data/processed_chunks.json"):
                os.remove("data/processed_chunks.json")
            if os.path.exists("vectorstore"):
                import shutil
                shutil.rmtree("vectorstore")

            st.session_state.system_ready = False
            st.session_state.messages = []
            st.cache_resource.clear()
            st.success("System reset successfully!")
            st.rerun()

        st.markdown('</div>', unsafe_allow_html=True)

    # Main content
    if st.session_state.system_ready:
        main_chat()

        # Show sample questions only when no messages exist
        if len(st.session_state.messages) == 0:
            display_sample_questions()
    else:
        # Enhanced system setup phase
        st.markdown("""
        <div class="premium-header">
            <h1>🩺 U equals U</h1>
            <div class="tagline">Healthcare Decision Support</div>
            <div class="subtitle">Setting up your AI assistant...</div>
        </div>
        """, unsafe_allow_html=True)

        # Try to auto-process PDF
        setup_success = auto_process_pdf()

        if not setup_success:
            # Show enhanced welcome screen and sample questions
            display_welcome_screen()
            display_sample_questions()
        else:
            st.success("🎉 Setup complete! The page will refresh automatically.")
            st.rerun()


if __name__ == "__main__":
    # Create necessary directories
    os.makedirs("data", exist_ok=True)
    os.makedirs("vectorstore", exist_ok=True)

    # Run the main application
    main()