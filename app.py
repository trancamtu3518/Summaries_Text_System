import streamlit as st
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
import torch
import requests
from bs4 import BeautifulSoup
import PyPDF2
from io import BytesIO

# ================= CONFIG =================
st.set_page_config(page_title="Smart Summarizer", layout="wide")

# ================= MODEL =================
@st.cache_resource
def load_model():
    model_name = "facebook/bart-large-cnn"
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSeq2SeqLM.from_pretrained(model_name)
    return model, tokenizer

# 👉 LOAD 1 LẦN DUY NHẤT
model, tokenizer = load_model()

# ================= EXTRACT =================
def extract_text_from_url(url):
    try:
        if url.endswith(".pdf"):
            response = requests.get(url)
            file = BytesIO(response.content)
            return extract_text_from_pdf(file)

        headers = {"User-Agent": "Mozilla/5.0"}
        res = requests.get(url, headers=headers, timeout=10)
        res.raise_for_status()

        soup = BeautifulSoup(res.content, "html.parser")

        for tag in soup(["script", "style", "nav", "footer", "header", "aside"]):
            tag.decompose()

        paragraphs = soup.find_all("p")
        text = " ".join(p.get_text() for p in paragraphs)
        text = " ".join(text.split())

        return text[:5000]

    except Exception as e:
        return f"❌ URL error: {e}"


def extract_text_from_pdf(file):
    try:
        reader = PyPDF2.PdfReader(file)
        text = ""
        for page in reader.pages:
            t = page.extract_text()
            if t:
                text += t

        return text[:5000]

    except Exception as e:
        return f"❌ PDF error: {e}"


def extract_text_from_txt(file):
    try:
        return file.read().decode("utf-8")[:5000]
    except Exception as e:
        return f"❌ TXT error: {e}"

# ================= SUMMARIZE =================
def summarize(text, model, tokenizer, ratio, beams):
    inputs = tokenizer(
        text,
        return_tensors="pt",
        truncation=True,
        max_length=1024
    )

    input_length = inputs["input_ids"].shape[1]

    max_len = int(input_length * ratio / 100)
    min_len = int(max_len * 0.5)

    max_len = max(max_len, 30)
    min_len = max(min_len, 10)

    with torch.no_grad():
        ids = model.generate(
            inputs["input_ids"],
            num_beams=beams,
            max_length=max_len,
            min_length=min_len,
            early_stopping=True
        )

    return tokenizer.decode(ids[0], skip_special_tokens=True)

# ================= EVALUATION =================
def count_sentences(text):
    return text.count('.') + text.count('!') + text.count('?')

def avg_sentence_length(text):
    sentences = max(count_sentences(text), 1)
    words = len(text.split())
    return words / sentences

# ================= UI =================
st.title("🧠 Smart Summarizer")
st.markdown("👉 URL / PDF / Text → Auto Summarize")

# Sidebar
with st.sidebar:
    st.header("⚙️ Settings")
    summary_ratio = st.slider("Tỷ lệ tóm tắt (%)", 5, 50, 20)
    beams = st.slider("Beams", 1, 8, 4)

# Tabs
tab1, tab2, tab3 = st.tabs(["📝 Text", "🔗 URL", "📄 File"])

# -------- TEXT --------
with tab1:
    text_input = st.text_area("Enter text", height=200)

# -------- URL --------
with tab2:
    url = st.text_input("Enter URL")

    if st.button("Tải URL"):
        if url:
            with st.spinner("Đang tải..."):
                text = extract_text_from_url(url)

            if text.startswith("❌"):
                st.error(text)
            else:
                st.session_state.data = text
                st.success("✅ Đã tải xong")
        else:
            st.warning("Nhập URL")

# -------- FILE --------
with tab3:
    file = st.file_uploader("Upload PDF/TXT", type=["pdf", "txt"])

    if file:
        with st.spinner("Đang đọc file..."):
            if file.name.endswith(".pdf"):
                text = extract_text_from_pdf(file)
            else:
                text = extract_text_from_txt(file)

        if text.startswith("❌"):
            st.error(text)
        else:
            st.session_state.data = text
            st.success("✅ File đã sẵn sàng")

# -------- PRIORITY --------
text_to_summarize = ""

if "data" in st.session_state:
    text_to_summarize = st.session_state.data
elif text_input.strip():
    text_to_summarize = text_input.strip()

# -------- SUMMARIZE --------
if st.button("🚀 Summarize"):
    if not text_to_summarize:
        st.error("❌ Không có dữ liệu")
    else:
        with st.spinner("Summarizing..."):
            summary = summarize(
                text_to_summarize,
                model,
                tokenizer,
                summary_ratio,
                beams
            )

        st.success("✅ Done")

        col1, col2 = st.columns(2)

        with col1:
            st.subheader("Original")
            st.text_area("", text_to_summarize, height=250)

        with col2:
            st.subheader("Summary")
            st.text_area("", summary, height=250)

        # ===== METRICS =====
        compression = len(summary) / len(text_to_summarize)

        orig_sent = count_sentences(text_to_summarize)
        sum_sent = count_sentences(summary)

        sentence_ratio = sum_sent / orig_sent if orig_sent > 0 else 0
        avg_len = avg_sentence_length(summary)

        st.markdown("### 📊 Evaluation")
        st.write(f"- Compression Ratio: {compression:.2%}")
        st.write(f"- Sentence Reduction: {sentence_ratio:.2%}")
        st.write(f"- Avg Sentence Length: {avg_len:.2f} words")

# Footer
st.markdown("---")
st.caption("Streamlit + Transformers")