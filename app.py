import sys
import numpy as np
import sklearn
import bertopic

print("Python:", sys.version)
print("NumPy:", np.__version__)
print("Scikit-learn:", sklearn.__version__)
print("BERTopic:", bertopic.__version__)
import os
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

from huggingface_hub import hf_hub_download
from sentence_transformers import SentenceTransformer


# =========================================================
# KONFIGURASI APLIKASI
# =========================================================

st.set_page_config(
    page_title="Digital Skills Gap Mapper",
    page_icon="📊",
    layout="wide"
)

HF_REPO_ID = "fifah15/digital-skills-gap-model"
HF_MODEL_FILE = "job_topic_model.pkl"

EMBEDDING_MODEL_NAME = (
    "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
)

BASE_DIR = Path(__file__).resolve().parent


# =========================================================
# FUNGSI PENCARIAN FILE CSV
# =========================================================

def find_csv(filename):
    possible_paths = [
        BASE_DIR / filename,
        BASE_DIR / "data" / filename,
        BASE_DIR / "processed" / filename,
        BASE_DIR / "deployment" / filename,
    ]

    for path in possible_paths:
        if path.exists():
            return path

    return None


@st.cache_data
def load_csv(filename):
    path = find_csv(filename)

    if path is None:
        return pd.DataFrame()

    try:
        return pd.read_csv(path)
    except Exception as e:
        st.warning(f"Gagal membaca {filename}: {e}")
        return pd.DataFrame()


# =========================================================
# MEMUAT DATA
# =========================================================

gap_df = load_csv("digital_skills_gap_report.csv")
job_topics_df = load_csv("job_topics.csv")
course_topics_df = load_csv("course_topics.csv")


# =========================================================
# MEMUAT MODEL DARI HUGGING FACE
# =========================================================

@st.cache_resource
def load_job_model():
    model_path = hf_hub_download(
        repo_id=HF_REPO_ID,
        filename=HF_MODEL_FILE,
        repo_type="model"
    )

    with open(model_path, "rb") as file:
        model = pickle.load(file)

    return model


@st.cache_resource
def load_embedding_model():
    return SentenceTransformer(EMBEDDING_MODEL_NAME)


# =========================================================
# FUNGSI BANTU
# =========================================================

def find_column(dataframe, candidates):
    if dataframe.empty:
        return None

    column_map = {
        str(col).strip().lower(): col
        for col in dataframe.columns
    }

    for candidate in candidates:
        if candidate.lower() in column_map:
            return column_map[candidate.lower()]

    return None


def get_topic_name(model, topic_id):
    try:
        words = model.get_topic(int(topic_id))

        if words:
            return ", ".join(word for word, score in words[:10])

    except Exception:
        pass

    return "Nama topik tidak tersedia"


def find_gap_information(topic_id):
    if gap_df.empty:
        return None

    topic_col = find_column(
        gap_df,
        ["topik_lowongan", "Topic", "topic", "topic_id"]
    )

    if topic_col is None:
        return None

    values = gap_df[topic_col].astype(str)

    # Format label pada laporan: T{id}: nama topik
    matched = values.str.startswith(f"T{topic_id}:")

    # Alternatif jika laporan menggunakan ID numerik
    if not matched.any():
        matched = values == str(topic_id)

    if matched.any():
        return gap_df.loc[matched].iloc[0]

    return None


def display_gap_information(topic_id):
    result = find_gap_information(topic_id)

    if result is None:
        st.info(
            "Informasi kesenjangan untuk topik ini "
            "belum ditemukan dalam laporan."
        )
        return

    st.markdown("#### Informasi kesenjangan keterampilan")

    for column in gap_df.columns:
        value = result[column]

        if pd.notna(value):
            st.write(f"**{column.replace('_', ' ').title()}:** {value}")


# =========================================================
# HEADER
# =========================================================

st.title("Digital Skills Gap Mapper")

st.write(
    "Aplikasi untuk memetakan kesenjangan keterampilan digital "
    "antara kebutuhan lowongan kerja teknologi dan materi kursus online."
)

st.divider()


# =========================================================
# NAVIGASI
# =========================================================

tab1, tab2, tab3, tab4 = st.tabs([
    "Ringkasan",
    "Eksplorasi Topik",
    "Analisis Teks",
    "Data Lowongan"
])


# =========================================================
# TAB 1: RINGKASAN
# =========================================================

with tab1:

    st.subheader("Ringkasan Hasil Pemetaan")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric(
            "Jumlah Topik Lowongan",
            len(job_topics_df)
        )

    with col2:
        st.metric(
            "Jumlah Topik Kursus",
            len(course_topics_df)
        )

    with col3:
        st.metric(
            "Data Kesenjangan",
            len(gap_df)
        )

    st.divider()

    st.subheader("Laporan Digital Skills Gap")

    if not gap_df.empty:
        st.dataframe(
            gap_df,
            use_container_width=True,
            hide_index=True
        )
    else:
        st.warning(
            "File digital_skills_gap_report.csv belum ditemukan."
        )

    st.divider()

    st.subheader("Informasi Dataset")

    st.write(
        "Dataset penelitian terdiri dari data lowongan pekerjaan "
        "teknologi dan deskripsi kursus online."
    )

    st.write(
        "- Data lowongan kerja: 15.247 data."
    )
    st.write(
        "- Data kursus online: 3.892 data."
    )


# =========================================================
# TAB 2: EKSPLORASI TOPIK
# =========================================================

with tab2:

    st.subheader("Eksplorasi Topik")

    st.write(
        "Bagian ini menampilkan hasil pemodelan topik "
        "pada data lowongan kerja dan kursus online."
    )

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("#### Topik Lowongan Kerja")

        if not job_topics_df.empty:
            st.dataframe(
                job_topics_df,
                use_container_width=True,
                hide_index=True
            )
        else:
            st.warning("Data topik lowongan tidak ditemukan.")

    with col2:
        st.markdown("#### Topik Kursus Online")

        if not course_topics_df.empty:
            st.dataframe(
                course_topics_df,
                use_container_width=True,
                hide_index=True
            )
        else:
            st.warning("Data topik kursus tidak ditemukan.")


# =========================================================
# TAB 3: ANALISIS TEKS BARU
# =========================================================

with tab3:

    st.subheader("Analisis Teks Lowongan Kerja")

    st.write(
        "Masukkan deskripsi pekerjaan untuk mengetahui "
        "topik keterampilan digital yang paling relevan."
    )

    job_text = st.text_area(
        "Masukkan deskripsi lowongan kerja:",
        height=200,
        placeholder=(
            "Contoh: We are looking for a Data Analyst "
            "with skills in Python, SQL, data visualization, "
            "and statistical analysis..."
        )
    )

    if st.button(
        "Analisis Lowongan",
        type="primary",
        use_container_width=True
    ):

        if not job_text.strip():
            st.warning("Masukkan deskripsi lowongan terlebih dahulu.")

        elif len(job_text.strip()) < 20:
            st.warning(
                "Deskripsi terlalu pendek. Masukkan teks "
                "yang lebih lengkap agar analisis lebih bermakna."
            )

        else:
            try:
                with st.spinner(
                    "Memuat model dan menganalisis teks..."
                ):

                    model = load_job_model()
                    embedding_model = load_embedding_model()

                    embeddings = embedding_model.encode(
                        [job_text],
                        show_progress_bar=False
                    )

                    topics, probabilities = model.transform(
                        [job_text],
                        embeddings=embeddings
                    )

                    topic_id = int(topics[0])

                st.success("Analisis berhasil dilakukan!")

                if topic_id == -1:
                    st.warning(
                        "Teks tidak masuk ke dalam topik tertentu "
                        "berdasarkan model BERTopic."
                    )

                else:
                    st.markdown("### Hasil Analisis")

                    st.metric(
                        "Topik yang Teridentifikasi",
                        f"Topik {topic_id}"
                    )

                    topic_words = model.get_topic(topic_id)

                    st.markdown("#### Kata Kunci Topik")

                    if topic_words:
                        keywords_df = pd.DataFrame(
                            topic_words[:10],
                            columns=["Kata Kunci", "Bobot"]
                        )

                        st.dataframe(
                            keywords_df,
                            use_container_width=True,
                            hide_index=True
                        )

                    st.markdown("#### Interpretasi Topik")

                    st.write(get_topic_name(model, topic_id))

                    display_gap_information(topic_id)

                    st.caption(
                        "Hasil merupakan prediksi topik berdasarkan "
                        "model BERTopic yang telah dilatih."
                    )

            except Exception as e:
                st.error("Analisis teks gagal dijalankan.")
                st.exception(e)


# =========================================================
# TAB 4: DATA LOWONGAN
# =========================================================

with tab4:

    st.subheader("Data Lowongan Kerja")

    st.write(
        "Bagian ini menampilkan data lowongan kerja "
        "yang tersedia dalam file job_topics.csv."
    )

    if not job_topics_df.empty:

        title_col = find_column(
            job_topics_df,
            [
                "title",
                "job_title",
                "position",
                "job_position",
                "judul",
                "nama_pekerjaan",
                "role"
            ]
        )

        text_col = find_column(
            job_topics_df,
            [
                "document",
                "text",
                "description",
                "job_description",
                "deskripsi",
                "content",
                "clean_text"
            ]
        )

        topic_col = find_column(
            job_topics_df,
            [
                "Topic",
                "topic",
                "topic_id",
                "topik"
            ]
        )

        if title_col or text_col:

            search = st.text_input(
                "Cari posisi atau deskripsi pekerjaan:",
                placeholder="Contoh: Data Analyst, Python, SQL"
            )

            filtered_df = job_topics_df.copy()

            if search.strip():
                searchable_cols = [
                    col for col in [title_col, text_col]
                    if col is not None
                ]

                mask = pd.Series(
                    False,
                    index=filtered_df.index
                )

                for col in searchable_cols:
                    mask |= (
                        filtered_df[col]
                        .fillna("")
                        .astype(str)
                        .str.contains(
                            search,
                            case=False,
                            regex=False
                        )
                    )

                filtered_df = filtered_df[mask]

            st.write(
                f"Jumlah data yang ditemukan: {len(filtered_df)}"
            )

            st.dataframe(
                filtered_df,
                use_container_width=True,
                hide_index=True
            )

        else:
            st.info(
                "File job_topics.csv saat ini belum memiliki "
                "kolom judul atau deskripsi lowongan. "
                "File yang tersedia tampaknya berisi ringkasan topik, "
                "bukan daftar lowongan individual."
            )

            st.write("Kolom yang tersedia:")
            st.write(list(job_topics_df.columns))

    else:
        st.warning(
            "File job_topics.csv belum ditemukan."
        )


# =========================================================
# FOOTER
# =========================================================

st.divider()

st.caption(
    "Digital Skills Gap Mapper | "
    "Topic Modeling menggunakan BERTopic"
)
