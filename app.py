import os
import pickle
import pandas as pd
import streamlit as st
from sentence_transformers import SentenceTransformer

st.set_page_config(page_title="Digital Skills Gap Mapper", page_icon="📊", layout="wide")
st.title("Digital Skills Gap Mapper")
st.caption("Pemetaan topik kebutuhan lowongan teknologi dan materi kursus online.")

BASE = os.path.dirname(__file__)
ART = os.path.join(BASE, "models")

@st.cache_resource
def load_assets():
    with open(os.path.join(ART, "job_topic_model.pkl"), "rb") as f:
        job_model = pickle.load(f)
    with open(os.path.join(ART, "course_topic_model.pkl"), "rb") as f:
        course_model = pickle.load(f)
    embedder = SentenceTransformer("paraphrase-multilingual-MiniLM-L12-v2")
    embedder.max_seq_length = 256
    return job_model, course_model, embedder

@st.cache_data
def load_tables():
    gap = pd.read_csv(os.path.join(BASE, "digital_skills_gap_report.csv"))
    jobs = pd.read_csv(os.path.join(BASE, "job_topics.csv"))
    courses = pd.read_csv(os.path.join(BASE, "course_topics.csv"))
    return gap, jobs, courses

try:
    job_model, course_model, embedder = load_assets()
    gap, job_table, course_table = load_tables()
except Exception as e:
    st.error("Artefak model/tabel belum lengkap. Jalankan seluruh notebook dan unggah folder deployment ke GitHub.")
    st.exception(e)
    st.stop()

tab1, tab2, tab3 = st.tabs(["Ringkasan gap", "Eksplorasi topik", "Uji teks"])

with tab1:
    st.subheader("Topik lowongan dengan kemiripan kursus terendah")
    st.write("Nilai cosine lebih rendah berarti centroid topik kursus terdekat kurang mirip dengan centroid topik lowongan. Ini indikator eksploratif, bukan bukti bahwa suatu keterampilan sama sekali tidak diajarkan.")
    st.dataframe(gap.sort_values("cosine_terdekat").head(10), use_container_width=True)
    st.subheader("Topik dengan cakupan kemiripan tertinggi")
    st.dataframe(gap.sort_values("cosine_terdekat", ascending=False).head(10), use_container_width=True)

with tab2:
    kind = st.radio("Korpus", ["Lowongan", "Kursus"], horizontal=True)
    table = job_table if kind == "Lowongan" else course_table
    st.dataframe(table, use_container_width=True)
    st.caption("Label topik merupakan hasil clustering BERTopic; interpretasikan kata kunci bersama contoh dokumen.")

with tab3:
    text_input = st.text_area("Masukkan teks lowongan atau materi kursus", height=180,
                              placeholder="Contoh: Mengolah data menggunakan Python, SQL, dashboard, dan machine learning...")
    if st.button("Analisis teks", type="primary", disabled=not text_input.strip()):
        cleaned = " ".join(text_input.split())
        vec = embedder.encode([cleaned], convert_to_numpy=True, normalize_embeddings=True)
        predicted, _ = job_model.transform([cleaned], embeddings=vec)
        topic_id = int(predicted[0])
        if topic_id == -1:
            st.warning("Teks terdeteksi sebagai outlier atau tidak cukup dekat dengan topik yang terbentuk.")
        else:
            words = job_model.get_topic(topic_id) or []
            st.metric("Topik lowongan terprediksi", f"Topic {topic_id}")
            st.write("Kata kunci:", ", ".join(word for word, _ in words[:10]))
            matched = gap[gap["topik_lowongan"].astype(str).str.startswith(f"T{topic_id}:")]
            if not matched.empty:
                st.write("Pemetaan gap untuk topik ini:")
                st.dataframe(matched, use_container_width=True)
            else:
                st.info("Topik tidak ditemukan pada tabel gap yang diekspor.")
