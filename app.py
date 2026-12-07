from pathlib import Path
import pickle
import pandas as pd
import streamlit as st

# ------------------------------------------------------------
# Digital Skills Gap Mapper
# Aplikasi hanya membaca artefak hasil pengolahan dari notebook.
# Training BERTopic dan pembuatan embedding korpus tidak dilakukan di sini.
# ------------------------------------------------------------

st.set_page_config(
    page_title="Digital Skills Gap Mapper",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "models"

st.title("Digital Skills Gap Mapper")
st.caption(
    "Pemetaan kesenjangan antara keterampilan yang dibutuhkan lowongan kerja "
    "teknologi dan keterampilan yang tercakup dalam deskripsi kursus online."
)


def find_file(filename: str) -> Path:
    """Cari artefak di folder aplikasi dan dukung nama model dari notebook lama."""
    names = [filename]
    # Notebook versi awal menyimpan model lowongan dengan nama bertopic_model.pkl.
    if filename == "job_topic_model.pkl":
        names.append("bertopic_model.pkl")

    candidates = []
    for name in names:
        candidates.extend([
            BASE_DIR / name,
            MODEL_DIR / name,
            BASE_DIR / "deployment" / name,
            BASE_DIR / "deployment" / "models" / name,
        ])

    for path in candidates:
        if path.is_file():
            return path
    searched = "\n".join(str(p) for p in candidates)
    raise FileNotFoundError(
        f"File {filename} tidak ditemukan. Nama alternatif yang didukung: {', '.join(names)}. "
        f"Lokasi yang diperiksa:\n{searched}"
    )


@st.cache_data(show_spinner=False)
def load_csv(filename: str) -> pd.DataFrame:
    return pd.read_csv(find_file(filename))


@st.cache_resource(show_spinner="Memuat model BERTopic...")
def load_job_model():
    model_path = find_file("job_topic_model.pkl")
    with model_path.open("rb") as f:
        return pickle.load(f)


@st.cache_resource(show_spinner="Memuat model BERTopic kursus...")
def load_course_model():
    model_path = find_file("course_topic_model.pkl")
    with model_path.open("rb") as f:
        return pickle.load(f)


# Muat tabel terlebih dahulu. Model hanya dimuat saat fitur prediksi diperlukan.
try:
    gap_df = load_csv("digital_skills_gap_report.csv")
    job_topics = load_csv("job_topics.csv")
    course_topics = load_csv("course_topics.csv")
except Exception as exc:
    st.error("Artefak hasil pengolahan belum ditemukan atau tidak dapat dibaca.")
    st.code(str(exc))
    st.info(
        "Pastikan file CSV berada satu folder dengan app.py. "
        "Letakkan job_topic_model.pkl dan course_topic_model.pkl di folder models/."
    )
    st.stop()

# Sidebar
st.sidebar.header("Navigasi")
page = st.sidebar.radio(
    "Pilih halaman",
    ["Ringkasan", "Eksplorasi topik", "Analisis teks"],
)

# Ringkasan
if page == "Ringkasan":
    st.subheader("Ringkasan hasil pemetaan")
    c1, c2, c3 = st.columns(3)
    c1.metric("Topik lowongan", f"{len(job_topics):,}")
    c2.metric("Topik kursus", f"{len(course_topics):,}")
    c3.metric("Baris laporan gap", f"{len(gap_df):,}")

    st.markdown("#### Topik lowongan dengan kemiripan kursus terendah")
    st.write(
        "Nilai cosine yang lebih rendah menunjukkan bahwa topik lowongan "
        "memiliki kemiripan lebih rendah terhadap topik kursus terdekat. "
        "Indikator ini bersifat eksploratif, bukan bukti bahwa keterampilan "
        "tersebut sama sekali tidak diajarkan."
    )
    if "cosine_terdekat" in gap_df.columns:
        lowest = gap_df.sort_values("cosine_terdekat", ascending=True).head(10)
        st.dataframe(lowest, use_container_width=True, hide_index=True)
    else:
        st.warning("Kolom 'cosine_terdekat' tidak ditemukan pada laporan gap.")

    st.markdown("#### Topik dengan kemiripan kursus tertinggi")
    if "cosine_terdekat" in gap_df.columns:
        highest = gap_df.sort_values("cosine_terdekat", ascending=False).head(10)
        st.dataframe(highest, use_container_width=True, hide_index=True)

    with st.expander("Lihat seluruh laporan kesenjangan"):
        st.dataframe(gap_df, use_container_width=True, hide_index=True)

# Eksplorasi topik
elif page == "Eksplorasi topik":
    st.subheader("Eksplorasi topik BERTopic")
    corpus = st.radio("Pilih korpus", ["Lowongan kerja", "Kursus online"], horizontal=True)
    selected = job_topics if corpus == "Lowongan kerja" else course_topics

    search = st.text_input("Cari kata kunci pada tabel topik", placeholder="Contoh: python, data, cloud")
    if search.strip():
        mask = selected.astype(str).apply(
            lambda col: col.str.contains(search.strip(), case=False, na=False)
        ).any(axis=1)
        selected = selected.loc[mask]

    st.caption(f"Menampilkan {len(selected):,} baris")
    st.dataframe(selected, use_container_width=True, hide_index=True)

    csv_bytes = selected.to_csv(index=False).encode("utf-8-sig")
    st.download_button(
        "Unduh tabel topik (CSV)",
        data=csv_bytes,
        file_name="hasil_eksplorasi_topik.csv",
        mime="text/csv",
    )

# Analisis teks
else:
    st.subheader("Analisis teks baru")
    st.write(
        "Masukkan deskripsi lowongan atau materi kursus. Model akan mencari "
        "topik lowongan yang paling relevan berdasarkan model BERTopic yang telah dilatih."
    )
    input_text = st.text_area(
        "Teks yang ingin dianalisis",
        height=180,
        placeholder="Contoh: Mengolah data menggunakan Python dan SQL, membuat dashboard, serta melakukan analisis data...",
    )
    analyze = st.button("Analisis teks", type="primary", disabled=not input_text.strip())

    if analyze:
        try:
            from sentence_transformers import SentenceTransformer

            # Model embedding dimuat hanya ketika pengguna benar-benar meminta prediksi.
            @st.cache_resource(show_spinner="Memuat model embedding...")
            def load_embedder():
                model = SentenceTransformer("paraphrase-multilingual-MiniLM-L12-v2")
                model.max_seq_length = 256
                return model

            job_model = load_job_model()
            embedder = load_embedder()

            with st.spinner("Menganalisis teks..."):
                cleaned_text = " ".join(input_text.split())
                vectors = embedder.encode(
                    [cleaned_text],
                    convert_to_numpy=True,
                    normalize_embeddings=True,
                    show_progress_bar=False,
                )
                predicted_topics, probabilities = job_model.transform(
                    [cleaned_text], embeddings=vectors
                )

            topic_id = int(predicted_topics[0])
            if topic_id == -1:
                st.warning(
                    "Teks dikategorikan sebagai outlier. Teks belum cukup dekat "
                    "dengan topik lowongan yang terbentuk."
                )
            else:
                st.success(f"Topik lowongan yang paling relevan: Topic {topic_id}")
                topic_words = job_model.get_topic(topic_id) or []
                if topic_words:
                    st.write("**Kata kunci topik:**", ", ".join(word for word, _ in topic_words[:10]))

                # Cocokkan ID topik secara fleksibel dengan label tabel hasil.
                topic_col = next(
                    (c for c in gap_df.columns if c.lower() in {"topik_lowongan", "topic", "topic_id"}),
                    None,
                )
                if topic_col:
                    matched = gap_df[
                        gap_df[topic_col].astype(str).str.contains(rf"\b{topic_id}\b", regex=True, na=False)
                    ]
                    if not matched.empty:
                        st.markdown("**Informasi kesenjangan terkait:**")
                        st.dataframe(matched, use_container_width=True, hide_index=True)
                    else:
                        st.info("Topik terprediksi tidak ditemukan pada laporan gap.")
                else:
                    st.caption("Kolom identitas topik tidak dikenali pada laporan gap.")

                if probabilities is not None:
                    try:
                        score = float(probabilities[0]) if getattr(probabilities, "ndim", 1) == 1 else float(max(probabilities[0]))
                        st.caption(f"Skor probabilitas/keanggotaan yang dikembalikan model: {score:.4f}")
                    except Exception:
                        pass
        except Exception as exc:
            st.error("Analisis teks gagal dijalankan.")
            st.exception(exc)

st.divider()
st.caption("Digital Skills Gap Mapper | Hasil pemodelan bersifat eksploratif dan perlu ditafsirkan bersama konteks dokumen.")
