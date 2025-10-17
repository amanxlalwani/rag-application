import streamlit as st
import pdfplumber
import tempfile
import os
import wave
from vosk import Model, KaldiRecognizer
from chromadb import Client
from chromadb.config import Settings
from moviepy.editor import VideoFileClip
from transformers import AutoTokenizer, AutoModel, AutoModelForQuestionAnswering, pipeline
import torch
import torch.nn.functional as F
from numpy import dot, linalg as LA
import requests
from dotenv import load_dotenv
import os

# configuration
load_dotenv()
VOSK_MODEL_PATH = r"C:\Users\amanl\Downloads\vosk-model-small-en-us-0.15\vosk-model-small-en-us-0.15"
HF_SUMMARY_MODEL = "sshleifer/distilbart-cnn-12-6"
HF_SUMMARY_API = f"https://api-inference.huggingface.co/models/{HF_SUMMARY_MODEL}"

HF_API_TOKEN = os.getenv("HF_API_TOKEN")
if not HF_API_TOKEN:
    raise ValueError("❌ Missing Hugging Face API token in .env file")

HF_HEADERS = {"Authorization": f"Bearer {HF_API_TOKEN}"}



chroma_client = Client(Settings(persist_directory="./chroma_db"))

RELEVANCE_THRESHOLD = 0.01 
CHUNK_SIZE = 800            


for key in ["chat_history", "document_ready", "collection", "text_data", "summary", "current_question"]:
    if key not in st.session_state:
        st.session_state[key] = [] if key=="chat_history" else False if key=="document_ready" else "" if key in ["text_data", "summary", "current_question"] else None


@st.cache_resource(show_spinner=False)
def load_embedding_model():
    tokenizer = AutoTokenizer.from_pretrained('sentence-transformers/all-MiniLM-L6-v2')
    model = AutoModel.from_pretrained('sentence-transformers/all-MiniLM-L6-v2')
    return tokenizer, model

tokenizer, model = load_embedding_model()

def mean_pooling(model_output, attention_mask):
    token_embeddings = model_output[0]
    input_mask_expanded = attention_mask.unsqueeze(-1).expand(token_embeddings.size()).float()
    return torch.sum(token_embeddings * input_mask_expanded, 1) / torch.clamp(input_mask_expanded.sum(1), min=1e-9)

def embed_text_offline(text):
    encoded_input = tokenizer([text], padding=True, truncation=True, return_tensors='pt')
    with torch.no_grad():
        model_output = model(**encoded_input)
    sentence_embeddings = mean_pooling(model_output, encoded_input['attention_mask'])
    sentence_embeddings = F.normalize(sentence_embeddings, p=2, dim=1)
    return sentence_embeddings[0].numpy()

# extraction functions
def extract_text_from_pdf(file_path):
    text = ""
    with pdfplumber.open(file_path) as pdf:
        for page in pdf.pages:
            text += page.extract_text() or ""
    return text.strip()

def extract_text_from_txt(file_path):
    with open(file_path, "r", encoding="utf-8") as f:
        return f.read()

def transcribe_audio_vosk(file_path):
    wf = wave.open(file_path, "rb")
    model_vosk = Model(VOSK_MODEL_PATH)
    rec = KaldiRecognizer(model_vosk, wf.getframerate())
    text = ""
    while True:
        data = wf.readframes(4000)
        if len(data) == 0:
            break
        if rec.AcceptWaveform(data):
            text += rec.Result() + " "
    text += rec.FinalResult()
    return text

def extract_audio_from_video(video_path):
    clip = VideoFileClip(video_path)
    audio_path = tempfile.NamedTemporaryFile(suffix=".wav", delete=False).name
    clip.audio.write_audiofile(audio_path, logger=None)
    return audio_path

def chunk_text(text, max_chars=CHUNK_SIZE):
    return [text[i:i+max_chars] for i in range(0, len(text), max_chars)]

def cosine_similarity(a, b):
    return dot(a, b) / (LA.norm(a) * LA.norm(b))

def create_vector_store(chunks):
    embeddings = [embed_text_offline(c) for c in chunks]
    collections = chroma_client.list_collections() or []
    if any(c.name == "summarizer" for c in collections):
        chroma_client.delete_collection("summarizer")
    collection = chroma_client.create_collection("summarizer")
    collection.add(
        embeddings=embeddings,
        documents=chunks,
        ids=[str(i) for i in range(len(chunks))]
    )
    return collection

def retrieve_relevant_chunks(collection, query_emb, top_k=3):
    data = collection.get(include=["embeddings", "documents"])
    docs = data["documents"]
    embs = data["embeddings"]

    if embs is None or len(embs) == 0:
        return []

    sims = [cosine_similarity(query_emb, emb) for emb in embs]
    top_indices = sorted(range(len(sims)), key=lambda i: sims[i], reverse=True)[:top_k]
    return [docs[i] for i in top_indices], max(sims) if sims else 0.0

# summarization
def query_hf_summary(text, max_chunk_chars=CHUNK_SIZE):
    chunks = [text[i:i+max_chunk_chars] for i in range(0, len(text), max_chunk_chars)]
    summaries = []
    for chunk in chunks:
        try:
            response = requests.post(HF_SUMMARY_API, headers=HF_HEADERS, json={"inputs": chunk}, timeout=60)
            result = response.json()
            if isinstance(result, list) and "summary_text" in result[0]:
                summaries.append(result[0]["summary_text"])
            elif "error" in result:
                summaries.append(f"[Chunk Error: {result['error']}]")
            else:
                summaries.append(f"[Chunk could not process]")
        except Exception as e:
            summaries.append(f"[Chunk Exception: {str(e)}]")
    return " ".join(summaries)


@st.cache_resource(show_spinner=False)
def load_qa_pipeline():
    qa_model_name = "deepset/roberta-base-squad2"
    qa_tokenizer = AutoTokenizer.from_pretrained(qa_model_name)
    qa_model = AutoModelForQuestionAnswering.from_pretrained(qa_model_name)
    qa_pipe = pipeline("question-answering", model=qa_model, tokenizer=qa_tokenizer, device=-1)
    return qa_pipe

qa_pipeline = load_qa_pipeline()

def query_hf_qa(context, question):
    if not context.strip():
        return "❌ Irrelevant question / Not related to uploaded document."
    try:
        result = qa_pipeline(question=question, context=context)
        return result.get('answer', '❌ Could not find a relevant answer.')
    except Exception as e:
        return f"❌ Error: {str(e)}"


# chat using llm based on the context

def chat_with_document(query, collection, top_k=3, min_relevance=0.35):
    """
    Retrieve relevant chunks using embeddings.
    If max similarity < threshold → directly return irrelevant.
    Otherwise, send context + query to LLM for a precise answer.
    """
    query_emb = embed_text_offline(query)
    retrieved, max_score = retrieve_relevant_chunks(collection, query_emb, top_k=top_k)

    # strict relevance filter
    if not retrieved or max_score < min_relevance:
        return "❌ Irrelevant question / Not related to uploaded document."

    context = "\n\n".join(retrieved)

    
    prompt = f"""
You are a question answering assistant.
Use ONLY the context below to answer precisely.
If the question is unrelated or cannot be answered, respond:
❌ Irrelevant question / Not related to uploaded document.

Context:
{context}

Question: {query}
"""

    answer = query_hf_qa(context=context, question=query)

  
    if not answer or len(answer.strip()) < 2:
        return "❌ Irrelevant question / Not related to uploaded document."

    return answer.strip()



# ui
st.set_page_config(page_title="RAG Summarizer + QA", page_icon="🧠", layout="wide")
st.title("🧠 RAG Summarizer + QA Bot")
st.write("Upload a `.txt`, `.pdf`, `.mp3`, or `.mp4` file. Summarize the document and ask questions about it.")

uploaded_file = st.file_uploader("📂 Choose a file", type=["txt", "pdf", "mp3", "mp4"])

if uploaded_file:
    with tempfile.NamedTemporaryFile(delete=False, suffix=uploaded_file.name) as tmp_file:
        tmp_file.write(uploaded_file.getbuffer())
        file_path = tmp_file.name

    file_ext = os.path.splitext(file_path)[1].lower()
    st.info(f"Processing `{uploaded_file.name}` ...")

    if file_ext == ".pdf":
        st.session_state.text_data = extract_text_from_pdf(file_path)
    elif file_ext == ".txt":
        st.session_state.text_data = extract_text_from_txt(file_path)
    elif file_ext == ".mp3":
        st.session_state.text_data = transcribe_audio_vosk(file_path)
    elif file_ext == ".mp4":
        audio_path = extract_audio_from_video(file_path)
        st.session_state.text_data = transcribe_audio_vosk(audio_path)
        os.remove(audio_path)
    else:
        st.error("Unsupported file type!")
        st.stop()

    if not st.session_state.text_data.strip():
        st.warning("No text content found.")
        st.stop()

    st.subheader("📄 Text Preview (first 500 chars)")
    st.text_area("Preview", st.session_state.text_data[:500] + "...", height=200)

    if st.button("📝 Summarize & Prepare QA"):
        with st.spinner("Generating summary and preparing QA..."):
            chunks = chunk_text(st.session_state.text_data)
            st.session_state.collection = create_vector_store(chunks)
            st.session_state.summary = query_hf_summary(st.session_state.text_data)
            st.session_state.document_ready = True
            st.success("Document ready! You can now ask questions.")

if st.session_state.summary:
    st.subheader("📝 Summary")
    st.write(st.session_state.summary)

if st.session_state.document_ready:
    st.subheader("💬 Ask Questions")
    st.session_state.current_question = st.text_input(
        "Your question:", st.session_state.current_question, key="chat_input"
    )

    if st.button("Send"):
        question = st.session_state.current_question.strip()
        if question:
            answer = chat_with_document(question, st.session_state.collection)
            st.session_state.chat_history.append({"user": question, "bot": answer})
            st.session_state.current_question = ""

    for chat in st.session_state.chat_history:
        st.markdown(f"**You:** {chat['user']}")
        st.markdown(f"**Bot:** {chat['bot']}")
