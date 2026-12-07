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

HF_JOB_DATA_FILE = "job_listings_with_topics.csv"

EMBEDDING_MODEL_NAME = (
    "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
)

BASE_DIR = Path(__file__).resolve().parent


# =========================================================
# FUNGSI PENCARIAN FILE CSV LOKAL
# =========================================================

def find_csv(filename):

    possible_paths = [
        BASE_DIR / filename,
        BASE_DIR / "data" / filename,
        BASE_DIR / "processed" / filename,
        BASE_DIR / "deployment" / filename,
    ]

    for path in possible_paths:

        if path.is_file():
            return path

    try:

        for path in BASE_DIR.rglob(filename):

            if path.is_file():
                return path

    except Exception:
        pass

    return None


@st.cache_data
def load_csv(filename):

    path = find_csv(filename)

    if path is None:
        return pd.DataFrame()

    try:

        return pd.read_csv(path)

    except Exception as e:

        st.warning(
            f"Gagal membaca {filename}: {e}"
        )

        return pd.DataFrame()


# =========================================================
# MEMUAT DATA LOWONGAN DARI HUGGING FACE
# =========================================================

@st.cache_data
def load_job_listings():

    try:

        file_path = hf_hub_download(
            repo_id=HF_REPO_ID,
            filename=HF_JOB_DATA_FILE,
            repo_type="model"
        )

        return pd.read_csv(file_path)

    except Exception as e:

        st.error(
            f"Gagal memuat data lowongan dari Hugging Face: {e}"
        )

        return pd.DataFrame()


# =========================================================
# MEMUAT DATA
# =========================================================

gap_df = load_csv("digital_skills_gap_report.csv")

job_topics_df = load_csv("job_topics.csv")

course_topics_df = load_csv("course_topics.csv")

# Data lowongan individual dari Hugging Face
job_listings_df = load_job_listings()


# =========================================================
# MEMUAT MODEL BERTopic DARI HUGGING FACE
# =========================================================

@st.cache_resource
def load_job_model():

    if sys.version_info >= (3, 14):

        raise RuntimeError(
            "Model pickle belum dapat dimuat dengan aman pada "
            "Python 3.14 karena kompatibilitas objek internal Numba. "
            "Gunakan Python 3.13 dengan versi library yang sesuai."
        )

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

    return SentenceTransformer(
        EMBEDDING_MODEL_NAME
    )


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

            return ", ".join(
                word for word, score in words[:10]
            )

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

    matched = values.str.startswith(
        f"T{topic_id}:"
    )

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

    st.markdown(
        "#### Informasi Kesenjangan Keterampilan"
    )

    for column in gap_df.columns:

        value = result[column]

        if pd.notna(value):

            st.write(
                f"**{column.replace('_', ' ').title()}:** {value}"
            )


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

    st.subheader(
        "Ringkasan Hasil Pemetaan"
    )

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

    st.subheader(
        "Laporan Digital Skills Gap"
    )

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

    st.subheader(
        "Informasi Dataset"
    )

    st.write(
        "Dataset penelitian terdiri dari data lowongan pekerjaan "
        "teknologi dan deskripsi kursus online."
    )

    st.write("- Data lowongan kerja: 15.247 data.")
    st.write("- Data kursus online: 3.892 data.")


# =========================================================
# TAB 2: EKSPLORASI TOPIK
# =========================================================

with tab2:

    st.subheader(
        "Eksplorasi Topik"
    )

    st.write(
        "Bagian ini menampilkan hasil pemodelan topik "
        "pada data lowongan kerja dan kursus online."
    )

    col1, col2 = st.columns(2)

    with col1:

        st.markdown(
            "#### Topik Lowongan Kerja"
        )

        if not job_topics_df.empty:

            st.dataframe(
                job_topics_df,
                use_container_width=True,
                hide_index=True
            )

        else:

            st.warning(
                "Data topik lowongan tidak ditemukan."
            )

    with col2:

        st.markdown(
            "#### Topik Kursus Online"
        )

        if not course_topics_df.empty:

            st.dataframe(
                course_topics_df,
                use_container_width=True,
                hide_index=True
            )

        else:

            st.warning(
                "Data topik kursus tidak ditemukan."
            )


# =========================================================
# TAB 3: ANALISIS TEKS BARU
# =========================================================

with tab3:

    st.subheader(
        "Analisis Teks Lowongan Kerja"
    )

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

            st.warning(
                "Masukkan deskripsi lowongan terlebih dahulu."
            )

        elif len(job_text.strip()) < 20:

            st.warning(
                "Deskripsi terlalu pendek. Masukkan teks "
                "yang lebih lengkap agar analisis lebih bermakna."
            )

        elif sys.version_info >= (3, 14):

            st.error(
                "Fitur prediksi belum dapat dijalankan pada Python 3.14. "
                "Gunakan Python 3.13 agar kompatibel dengan model."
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

                st.success(
                    "Analisis berhasil dilakukan!"
                )

                if topic_id == -1:

                    st.warning(
                        "Teks tidak masuk ke dalam topik tertentu "
                        "berdasarkan model BERTopic."
                    )

                else:

                    st.markdown(
                        "### Hasil Analisis"
                    )

                    st.metric(
                        "Topik yang Teridentifikasi",
                        f"Topik {topic_id}"
                    )

                    topic_words = model.get_topic(
                        topic_id
                    )

                    st.markdown(
                        "#### Kata Kunci Topik"
                    )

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

                    st.markdown(
                        "#### Interpretasi Topik"
                    )

                    st.write(
                        get_topic_name(model, topic_id)
                    )

                    display_gap_information(
                        topic_id
                    )

                    st.caption(
                        "Hasil merupakan prediksi topik berdasarkan "
                        "model BERTopic yang telah dilatih."
                    )

            except Exception as e:

                st.error(
                    "Analisis teks gagal dijalankan."
                )

                st.exception(e)


# =========================================================
# TAB 4: DATA LOWONGAN KERJA
# =========================================================

with tab4:

    st.subheader(
        "Data Lowongan Kerja"
    )

    st.write(
        "Bagian ini menampilkan data lowongan kerja individual "
        "beserta hasil pengelompokan topik menggunakan BERTopic."
    )

    if not job_listings_df.empty:

        df_jobs = job_listings_df.copy()

        # -------------------------------------------------
        # IDENTIFIKASI KOLOM
        # -------------------------------------------------

        title_col = find_column(
            df_jobs,
            ["role_title", "title", "job_title", "position"]
        )

        description_col = find_column(
            df_jobs,
            ["description", "job_description", "text"]
        )

        topic_col = find_column(
            df_jobs,
            ["bertopic_topic", "topic", "topic_id"]
        )

        probability_col = find_column(
            df_jobs,
            ["bertopic_probability", "probability"]
        )

        sector_col = find_column(
            df_jobs,
            ["sector", "industry"]
        )

        location_col = find_column(
            df_jobs,
            ["location", "city"]
        )

        company_col = find_column(
            df_jobs,
            ["company_size"]
        )

        salary_min_col = find_column(
            df_jobs,
            ["salary_min_idr_month"]
        )

        salary_max_col = find_column(
            df_jobs,
            ["salary_max_idr_month"]
        )

        # -------------------------------------------------
        # RINGKASAN DATA
        # -------------------------------------------------

        if topic_col:

            numeric_topics = pd.to_numeric(
                df_jobs[topic_col],
                errors="coerce"
            )

            total_topics = numeric_topics[
                numeric_topics != -1
            ].nunique()

            total_outliers = (
                numeric_topics == -1
            ).sum()

        else:

            total_topics = 0
            total_outliers = 0

        col1, col2, col3 = st.columns(3)

        with col1:

            st.metric(
                "Total Lowongan",
                f"{len(df_jobs):,}".replace(",", ".")
            )

        with col2:

            st.metric(
                "Jumlah Topik",
                total_topics
            )

        with col3:

            st.metric(
                "Data Outlier",
                int(total_outliers)
            )

        st.divider()

        # -------------------------------------------------
        # PENCARIAN LOWONGAN
        # -------------------------------------------------

        st.markdown(
            "### Pencarian dan Filter Lowongan"
        )

        keyword = st.text_input(
            "Cari lowongan pekerjaan:",
            placeholder="Contoh: Data Analyst, Python, SQL..."
        )

        filtered_df = df_jobs.copy()

        if keyword.strip():

            searchable_columns = [
                col for col in [
                    title_col,
                    description_col,
                    sector_col,
                    location_col
                ]
                if col is not None
            ]

            search_mask = pd.Series(
                False,
                index=filtered_df.index
            )

            for col in searchable_columns:

                search_mask |= (
                    filtered_df[col]
                    .fillna("")
                    .astype(str)
                    .str.contains(
                        keyword,
                        case=False,
                        regex=False
                    )
                )

            filtered_df = filtered_df[
                search_mask
            ]

        # -------------------------------------------------
        # FILTER TOPIK DAN SEKTOR
        # -------------------------------------------------

        col1, col2 = st.columns(2)

        if topic_col:

            with col1:

                available_topics = sorted(
                    pd.to_numeric(
                        df_jobs[topic_col],
                        errors="coerce"
                    )
                    .dropna()
                    .unique()
                    .astype(int)
                    .tolist()
                )

                selected_topic = st.selectbox(
                    "Filter berdasarkan topik:",
                    ["Semua Topik"] + available_topics
                )

                if selected_topic != "Semua Topik":

                    filtered_df = filtered_df[
                        pd.to_numeric(
                            filtered_df[topic_col],
                            errors="coerce"
                        ) == selected_topic
                    ]

        if sector_col:

            with col2:

                available_sectors = sorted(
                    filtered_df[sector_col]
                    .dropna()
                    .astype(str)
                    .unique()
                    .tolist()
                )

                selected_sector = st.selectbox(
                    "Filter berdasarkan sektor:",
                    ["Semua Sektor"] + available_sectors
                )

                if selected_sector != "Semua Sektor":

                    filtered_df = filtered_df[
                        filtered_df[sector_col].astype(str)
                        == selected_sector
                    ]

        # -------------------------------------------------
        # FILTER LOKASI
        # -------------------------------------------------

        if location_col:

            available_locations = sorted(
                filtered_df[location_col]
                .dropna()
                .astype(str)
                .unique()
                .tolist()
            )

            selected_location = st.selectbox(
                "Filter berdasarkan lokasi:",
                ["Semua Lokasi"] + available_locations
            )

            if selected_location != "Semua Lokasi":

                filtered_df = filtered_df[
                    filtered_df[location_col].astype(str)
                    == selected_location
                ]

        st.divider()

        # -------------------------------------------------
        # TABEL LOWONGAN
        # -------------------------------------------------

        st.markdown(
            "### Daftar Lowongan Kerja"
        )

        st.write(
            f"Menampilkan **{len(filtered_df):,}** "
            f"dari **{len(df_jobs):,}** lowongan."
            .replace(",", ".")
        )

        display_columns = [
            col for col in [
                "posting_id",
                "role_title",
                "sector",
                "location",
                "company_size",
                "bertopic_topic",
                "bertopic_probability"
            ]
            if col in filtered_df.columns
        ]

        if not display_columns:

            display_columns = filtered_df.columns.tolist()

        if not filtered_df.empty:

            st.dataframe(
                filtered_df[display_columns],
                use_container_width=True,
                hide_index=True
            )

        else:

            st.warning(
                "Tidak ditemukan lowongan yang sesuai "
                "dengan pencarian atau filter."
            )

        # -------------------------------------------------
        # DETAIL LOWONGAN
        # -------------------------------------------------

        st.divider()

        st.markdown(
            "### Detail Lowongan Kerja"
        )

        if not filtered_df.empty and title_col:

            detail_df = filtered_df.reset_index(
                drop=True
            )

            selected_index = st.selectbox(
                "Pilih lowongan untuk melihat detail:",
                options=range(len(detail_df)),
                format_func=lambda i: str(
                    detail_df.loc[i, title_col]
                )
            )

            selected_job = detail_df.loc[
                selected_index
            ]

            st.markdown(
                f"#### {selected_job[title_col]}"
            )

            info_col1, info_col2 = st.columns(2)

            with info_col1:

                if sector_col:
                    st.write(
                        f"**Sektor:** {selected_job[sector_col]}"
                    )

                if location_col:
                    st.write(
                        f"**Lokasi:** {selected_job[location_col]}"
                    )

                if company_col:
                    st.write(
                        f"**Ukuran Perusahaan:** "
                        f"{selected_job[company_col]}"
                    )

            with info_col2:

                if topic_col:

                    st.write(
                        f"**Topik BERTopic:** "
                        f"{selected_job[topic_col]}"
                    )

                    topic_id = int(
                        selected_job[topic_col]
                    )

                    if topic_id == -1:

                        st.info(
                            "Lowongan ini termasuk kelompok outlier."
                        )

                    elif not job_topics_df.empty:

                        summary_topic_col = find_column(
                            job_topics_df,
                            ["topic"]
                        )

                        summary_label_col = find_column(
                            job_topics_df,
                            ["label_acuan_dominan"]
                        )

                        if summary_topic_col and summary_label_col:

                            summary = job_topics_df[
                                pd.to_numeric(
                                    job_topics_df[summary_topic_col],
                                    errors="coerce"
                                ) == topic_id
                            ]

                            if not summary.empty:

                                st.write(
                                    "**Kategori Topik:** "
                                    + str(
                                        summary.iloc[0][summary_label_col]
                                    )
                                )

                if probability_col:

                    st.write(
                        f"**Probabilitas Topik:** "
                        f"{selected_job[probability_col]}"
                    )

            # Informasi gaji
            st.markdown(
                "**Informasi Gaji**"
            )

            salary_min = (
                selected_job[salary_min_col]
                if salary_min_col else None
            )

            salary_max = (
                selected_job[salary_max_col]
                if salary_max_col else None
            )

            if salary_min is not None and pd.notna(salary_min):

                st.write(
                    f"Gaji minimum: Rp {float(salary_min):,.0f}"
                )

            if salary_max is not None and pd.notna(salary_max):

                st.write(
                    f"Gaji maksimum: Rp {float(salary_max):,.0f}"
                )

            # Deskripsi pekerjaan
            st.markdown(
                "**Deskripsi Pekerjaan**"
            )

            if description_col:

                st.write(
                    selected_job[description_col]
                )

            else:

                st.info(
                    "Deskripsi pekerjaan tidak tersedia."
                )

            # Informasi teknis
            if "technical_term_count" in detail_df.columns:

                st.write(
                    "**Jumlah Istilah Teknis:** "
                    f"{selected_job['technical_term_count']}"
                )

            if "technical_density_pct" in detail_df.columns:

                st.write(
                    "**Kepadatan Istilah Teknis:** "
                    f"{selected_job['technical_density_pct']}"
                )

            if "quality_score_1_to_10" in detail_df.columns:

                st.write(
                    "**Skor Kualitas Data:** "
                    f"{selected_job['quality_score_1_to_10']}"
                )

        elif filtered_df.empty:

            st.info(
                "Detail lowongan akan ditampilkan setelah "
                "pencarian atau filter menghasilkan data."
            )

        else:

            st.warning(
                "Kolom judul pekerjaan tidak ditemukan."
            )

        # -------------------------------------------------
        # DOWNLOAD DATA
        # -------------------------------------------------

        st.divider()

        st.markdown(
            "### Unduh Data Lowongan"
        )

        csv_data = filtered_df.to_csv(
            index=False
        ).encode("utf-8")

        st.download_button(
            label="Download Data Lowongan (CSV)",
            data=csv_data,
            file_name="data_lowongan_kerja.csv",
            mime="text/csv",
            use_container_width=True
        )

    else:

        st.warning(
            "File job_listings_with_topics.csv gagal ditemukan "
            "atau gagal dimuat dari Hugging Face."
        )

        st.info(
            "Pastikan file tersedia di repository "
            "fifah15/digital-skills-gap-model."
        )


# =========================================================
# FOOTER
# =========================================================

st.divider()

st.caption(
    "Digital Skills Gap Mapper | "
    "Topic Modeling menggunakan BERTopic"
)
