import streamlit as st
from summarizer import extract_text, generate_summary, load_summarizer_model

# Page Configuration
st.set_page_config(
    page_title="AI Text & Document Summarizer", page_icon="📝", layout="centered"
)

st.title("📝 AI Text & Document Summarizer")
st.write(
    "Upload a document (`.pdf`, `.docx`, `.txt`) or paste your text below to"
    " generate an AI summary!"
)


# Load model & tokenizer safely (cached so it only loads once)
@st.cache_resource
def get_model():
    return load_summarizer_model()


with st.spinner(
    "Loading AI Model... (This takes a few seconds on first launch)"
):
    model_tuple = get_model()

# Sidebar for customization options
st.sidebar.header("⚙️ Settings")
max_len = st.sidebar.slider(
    "Maximum Summary Length",
    min_value=50,
    max_value=300,
    value=150,
    step=10,
)
min_len = st.sidebar.slider(
    "Minimum Summary Length", min_value=20, max_value=100, value=40, step=5
)

# Input Tabs
tab1, tab2 = st.tabs(["📄 Paste Text", "📁 Upload File"])
input_text = ""

with tab1:
    user_text = st.text_area(
        "Enter your text here:", height=200, placeholder="Type or paste text..."
    )
    if user_text:
        input_text = user_text

with tab2:
    uploaded_file = st.file_uploader(
        "Upload a document", type=["txt", "pdf", "docx"]
    )
    if uploaded_file is not None:
        try:
            input_text = extract_text(uploaded_file)
            st.success(f"Successfully loaded file: **{uploaded_file.name}**")
            with st.expander("View extracted text preview"):
                st.write(
                    input_text[:1000] + "..."
                    if len(input_text) > 1000
                    else input_text
                )
        except Exception as e:
            st.error(f"Error reading file: {e}")

# Action Button
if st.button("✨ Generate Summary", type="primary"):
    word_count = len(input_text.strip().split())

    if not input_text.strip():
        st.warning("Please provide some text or upload a valid file first!")
    elif word_count < 15:
        st.warning(
            "⚠️ Text is too short to summarize! Please paste a full paragraph"
            " or upload a document."
        )
    elif min_len >= max_len:
        st.error(
            "Minimum summary length must be strictly smaller than Maximum"
            " length."
        )
    else:
        with st.spinner("Generating summary..."):
            summary = generate_summary(
                model_tuple,
                input_text,
                max_length=max_len,
                min_length=min_len,
            )

        st.subheader("📌 Summary Output")
        st.success(summary)