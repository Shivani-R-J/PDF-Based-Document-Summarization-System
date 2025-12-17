import streamlit as st
from PyPDF2 import PdfReader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores.faiss import FAISS
from transformers import pipeline, AutoTokenizer

# Streamlit UI
st.header("📄PDF Summarizer")

with st.sidebar:
    st.title("📚 Upload Your Document")
    file = st.file_uploader("Upload a PDF file", type="pdf")

# Process the uploaded file
if file is not None:
    pdf_reader = PdfReader(file)
    text = ""
    for page in pdf_reader.pages:
        content = page.extract_text()
        if content:
            text += content

    # Split text into chunks
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=150,
        length_function=len
    )
    chunks = text_splitter.split_text(text)

    # Embed and index with FAISS
    embed_model = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    vector_store = FAISS.from_texts(chunks, embed_model)

    # Input from user
    user_question = st.text_input("Ask something or type 'summarize' to get a summary")

    if user_question:
        matched_docs = vector_store.similarity_search(user_question)
        matched_text = " ".join([doc.page_content for doc in matched_docs])

        # Load summarizer and tokenizer only once
        summarizer = pipeline("summarization", model="facebook/bart-large-cnn")
        tokenizer = AutoTokenizer.from_pretrained("facebook/bart-large-cnn")

        if "summarize" in user_question.lower():
            # Tokenize and truncate if needed
            inputs = tokenizer(matched_text, return_tensors="pt", truncation=True, max_length=1024)
            truncated_text = tokenizer.decode(inputs["input_ids"][0], skip_special_tokens=True)

            # Generate summary
            summary = summarizer(truncated_text, max_length=130, min_length=30, do_sample=False)

            st.subheader("📌 Summary")
            st.write(summary[0]['summary_text'])

        else:
            # Just show matched content
            st.subheader("🧠")
            st.write(matched_text[:1000] + "...")  # Trim to keep readable

