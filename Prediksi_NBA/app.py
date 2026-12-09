import streamlit as st
import joblib
import pandas as pd
import json
import os
from datetime import datetime

# ==========================================
# 1. KONFIGURASI APLIKASI
# ==========================================

st.set_page_config(
    page_title="NBA Game Predictor",
    page_icon="🏀",
    layout="wide"
)

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

HISTORY_FILE = BASE_DIR / "riwayat_prediksi_nba.json"
MODEL_FILE = BASE_DIR / "model_prediksi_nba.pkl"

# ==========================================
# 2. FUNGSI MODEL DAN RIWAYAT
# ==========================================

@st.cache_resource
def load_model():
    return joblib.load(MODEL_FILE)


def baca_riwayat():
    """Membaca riwayat dari file JSON."""
    if not os.path.exists(HISTORY_FILE):
        return []

    try:
        with open(HISTORY_FILE, "r", encoding="utf-8") as file:
            data = json.load(file)
        return data if isinstance(data, list) else []
    except (json.JSONDecodeError, OSError):
        return []


def simpan_riwayat(data):
    """Menyimpan seluruh riwayat ke file JSON."""
    with open(HISTORY_FILE, "w", encoding="utf-8") as file:
        json.dump(data, file, ensure_ascii=False, indent=4)


# ==========================================
# 3. MEMUAT MODEL
# ==========================================

try:
    model = load_model()
except Exception as e:
    st.error(f"Gagal memuat model: {e}")
    st.info(
        f"Pastikan file {MODEL_FILE} berada dalam folder yang sama "
        "dengan app.py."
    )
    st.stop()


# ==========================================
# 4. CUSTOM CSS
# ==========================================

st.markdown("""
<style>
    .stApp {
        background: linear-gradient(135deg, #101827, #17243a);
        color: white;
    }

    .block-container {
        max-width: 1150px;
        padding: 3rem 2rem;
    }

    h1, h2, h3 {
        color: white !important;
        font-weight: 800 !important;
    }

    p, label {
        color: #e1e7f0 !important;
    }

    div[data-testid="stMetric"] {
        background: #202f46;
        border: 1px solid #35465f;
        padding: 22px;
        border-radius: 14px;
    }

    div[data-testid="stMetricLabel"] {
        color: #d5deeb !important;
    }

    div[data-testid="stMetricValue"] {
        color: #ff9f43 !important;
    }

    .stButton > button {
        background: #ff8c24;
        color: white;
        border: none;
        border-radius: 10px;
        font-weight: bold;
        padding: 12px 24px;
        width: 100%;
    }

    .stButton > button:hover {
        background: #e87512;
        color: white;
        border: none;
    }

    div[data-testid="stNumberInput"] input {
        background-color: #263449;
        color: white;
    }

    .result-box {
        background: #202f46;
        border: 1px solid #ff9f43;
        border-radius: 14px;
        padding: 25px;
        text-align: center;
        margin-top: 20px;
    }

    hr {
        border-color: #35465f;
    }
</style>
""", unsafe_allow_html=True)


# ==========================================
# 5. NAVIGASI
# ==========================================

st.sidebar.title("🏀 NBA Predictor")
halaman = st.sidebar.radio(
    "Menu",
    ["Prediksi Pertandingan", "Riwayat Prediksi"]
)


# ==========================================
# 6. HALAMAN RIWAYAT PREDIKSI
# ==========================================

if halaman == "Riwayat Prediksi":

    st.title("📋 Riwayat Prediksi")
    st.write("Daftar hasil prediksi pertandingan yang pernah dilakukan.")

    riwayat = baca_riwayat()

    if not riwayat:
        st.info("Belum ada riwayat prediksi. Silakan lakukan prediksi terlebih dahulu.")
    else:
        df_riwayat = pd.DataFrame(riwayat)

        kolom_tampil = [
            "Tanggal",
            "Hasil Prediksi",
            "Peluang Menang (%)",
            "Peluang Kalah (%)",
            "FG Kandang (%)",
            "FT Kandang (%)",
            "3PT Kandang (%)",
            "Assist Kandang",
            "Rebound Kandang",
            "FG Tamu (%)",
            "FT Tamu (%)",
            "3PT Tamu (%)",
            "Assist Tamu",
            "Rebound Tamu"
        ]

        # Menampilkan hanya kolom yang tersedia.
        kolom_tersedia = [kolom for kolom in kolom_tampil if kolom in df_riwayat.columns]

        st.metric("Total Prediksi", len(riwayat))
        st.dataframe(
            df_riwayat[kolom_tersedia],
            use_container_width=True,
            hide_index=True
        )

        # ----------------------------------
        # GRAFIK RINGKASAN RIWAYAT
        # ----------------------------------

        st.divider()
        st.subheader("📊 Statistik Riwayat Prediksi")

        col_chart1, col_chart2 = st.columns(2)

        with col_chart1:
            st.markdown("#### Jumlah Hasil Prediksi")
            jumlah_hasil = (
                df_riwayat["Hasil Prediksi"]
                .value_counts()
                .reindex(["Menang", "Kalah"], fill_value=0)
            )
            st.bar_chart(jumlah_hasil)

        with col_chart2:
            st.markdown("#### Rata-rata Probabilitas")
            kolom_prob = [
                kolom for kolom in
                ["Peluang Menang (%)", "Peluang Kalah (%)"]
                if kolom in df_riwayat.columns
            ]

            if kolom_prob:
                rata_prob = (
                    df_riwayat[kolom_prob]
                    .mean()
                    .rename("Rata-rata")
                )
                st.bar_chart(rata_prob)

        # ----------------------------------
        # DETAIL SETIAP PERTANDINGAN
        # ----------------------------------

        st.divider()
        st.subheader("🔎 Detail Pertandingan")

        pilihan_detail = st.selectbox(
            "Pilih riwayat yang ingin dilihat:",
            options=list(range(len(riwayat))),
            format_func=lambda i: (
                f"Prediksi #{i + 1} — "
                f"{riwayat[i].get('Tanggal', 'Tanpa tanggal')} — "
                f"{riwayat[i].get('Hasil Prediksi', 'Tidak diketahui')}"
            ),
            key="pilihan_detail_riwayat"
        )

        detail = riwayat[pilihan_detail]

        kolom_detail1, kolom_detail2 = st.columns(2)

        with kolom_detail1:
            st.markdown("**🏠 Statistik Tim Kandang**")
            st.write(f"Field Goal: {detail.get('FG Kandang (%)', '-') }%")
            st.write(f"Free Throw: {detail.get('FT Kandang (%)', '-') }%")
            st.write(f"3 Point: {detail.get('3PT Kandang (%)', '-') }%")
            st.write(f"Assist: {detail.get('Assist Kandang', '-')}")
            st.write(f"Rebound: {detail.get('Rebound Kandang', '-')}")

        with kolom_detail2:
            st.markdown("**✈️ Statistik Tim Tamu**")
            st.write(f"Field Goal: {detail.get('FG Tamu (%)', '-') }%")
            st.write(f"Free Throw: {detail.get('FT Tamu (%)', '-') }%")
            st.write(f"3 Point: {detail.get('3PT Tamu (%)', '-') }%")
            st.write(f"Assist: {detail.get('Assist Tamu', '-')}")
            st.write(f"Rebound: {detail.get('Rebound Tamu', '-')}")

        st.markdown("**Hasil dan Probabilitas**")
        hasil_detail1, hasil_detail2, hasil_detail3 = st.columns(3)
        hasil_detail1.metric("Hasil Prediksi", detail.get("Hasil Prediksi", "-"))
        hasil_detail2.metric(
            "Peluang Menang",
            f"{detail.get('Peluang Menang (%)', 0):.2f}%"
        )
        hasil_detail3.metric(
            "Peluang Kalah",
            f"{detail.get('Peluang Kalah (%)', 0):.2f}%"
        )

        st.download_button(
            label="⬇️ Unduh Riwayat (CSV)",
            data=df_riwayat.to_csv(index=False).encode("utf-8"),
            file_name="riwayat_prediksi_nba.csv",
            mime="text/csv"
        )

        st.divider()
        st.subheader("Hapus Riwayat")

        konfirmasi_hapus = st.checkbox(
            "Saya yakin ingin menghapus seluruh riwayat prediksi."
        )

        if st.button(
            "🗑️ Hapus Semua Riwayat",
            disabled=not konfirmasi_hapus
        ):
            simpan_riwayat([])
            st.success("Seluruh riwayat prediksi berhasil dihapus.")
            st.rerun()


# ==========================================
# 7. HALAMAN PREDIKSI
# ==========================================

else:

    st.markdown("""
    # 🏀 NBA GAME PREDICTOR

    ### Machine Learning — Random Forest

    Prediksi peluang kemenangan tim kandang berdasarkan
    statistik performa pertandingan NBA.
    """)

    st.divider()
    st.success("Model Random Forest berhasil dimuat!")

    st.header("📊 Masukkan Statistik Pertandingan")

    col_home, col_away = st.columns(2)

    # --------------------------------------
    # TIM KANDANG
    # --------------------------------------

    with col_home:
        st.markdown("### 🏠 Tim Kandang")

        fg_home = st.number_input(
            "Field Goal (%)",
            min_value=0,
            max_value=100,
            value=45,
            step=1
        )

        ft_home = st.number_input(
            "Free Throw (%)",
            min_value=0,
            max_value=100,
            value=75,
            step=1
        )

        fg3_home = st.number_input(
            "3 Point (%)",
            min_value=0,
            max_value=100,
            value=35,
            step=1
        )

        ast_home = st.number_input(
            "Assist",
            min_value=0,
            max_value=100,
            value=25,
            step=1
        )

        reb_home = st.number_input(
            "Rebound",
            min_value=0,
            max_value=100,
            value=45,
            step=1
        )

    # --------------------------------------
    # TIM TAMU
    # --------------------------------------

    with col_away:
        st.markdown("### ✈️ Tim Tamu")

        fg_away = st.number_input(
            "Field Goal (%) Tamu",
            min_value=0,
            max_value=100,
            value=43,
            step=1
        )

        ft_away = st.number_input(
            "Free Throw (%) Tamu",
            min_value=0,
            max_value=100,
            value=72,
            step=1
        )

        fg3_away = st.number_input(
            "3 Point (%) Tamu",
            min_value=0,
            max_value=100,
            value=34,
            step=1
        )

        ast_away = st.number_input(
            "Assist Tamu",
            min_value=0,
            max_value=100,
            value=23,
            step=1
        )

        reb_away = st.number_input(
            "Rebound Tamu",
            min_value=0,
            max_value=100,
            value=42,
            step=1
        )

    st.divider()

    # --------------------------------------
    # PROSES PREDIKSI
    # --------------------------------------

    if st.button("🏀 PREDIKSI HASIL PERTANDINGAN"):

        # Input persentase berbentuk bilangan bulat dikonversi
        # ke desimal karena model dilatih menggunakan skala 0 sampai 1.
        data_baru = pd.DataFrame([[
            fg_home / 100,
            ft_home / 100,
            fg3_home / 100,
            ast_home,
            reb_home,
            fg_away / 100,
            ft_away / 100,
            fg3_away / 100,
            ast_away,
            reb_away
        ]], columns=[
            "FG_PCT_home",
            "FT_PCT_home",
            "FG3_PCT_home",
            "AST_home",
            "REB_home",
            "FG_PCT_away",
            "FT_PCT_away",
            "FG3_PCT_away",
            "AST_away",
            "REB_away"
        ])

        try:
            hasil = model.predict(data_baru)[0]

            if not hasattr(model, "predict_proba"):
                st.error("Model tidak mendukung perhitungan probabilitas.")
                st.stop()

            probabilitas = model.predict_proba(data_baru)[0]
            kelas_model = list(model.classes_)

            if 0 not in kelas_model or 1 not in kelas_model:
                st.error(
                    "Model harus memiliki kelas 0 (kalah) dan "
                    "1 (menang). Periksa label pada proses training."
                )
                st.stop()

            peluang_kalah = float(
                probabilitas[kelas_model.index(0)] * 100
            )
            peluang_menang = float(
                probabilitas[kelas_model.index(1)] * 100
            )

            hasil_teks = "Menang" if hasil == 1 else "Kalah"

            # Simpan riwayat secara otomatis setiap prediksi berhasil.
            riwayat = baca_riwayat()

            catatan_baru = {
                "Tanggal": datetime.now().strftime("%d-%m-%Y %H:%M:%S"),
                "Hasil Prediksi": hasil_teks,
                "Peluang Menang (%)": round(peluang_menang, 2),
                "Peluang Kalah (%)": round(peluang_kalah, 2),
                "FG Kandang (%)": int(fg_home),
                "FT Kandang (%)": int(ft_home),
                "3PT Kandang (%)": int(fg3_home),
                "Assist Kandang": int(ast_home),
                "Rebound Kandang": int(reb_home),
                "FG Tamu (%)": int(fg_away),
                "FT Tamu (%)": int(ft_away),
                "3PT Tamu (%)": int(fg3_away),
                "Assist Tamu": int(ast_away),
                "Rebound Tamu": int(reb_away)
            }

            riwayat.append(catatan_baru)
            simpan_riwayat(riwayat)

            # ----------------------------------
            # TAMPILKAN HASIL
            # ----------------------------------

            st.divider()
            st.header("🏆 Hasil Prediksi")

            if hasil == 1:
                st.markdown("""
                <div class="result-box">
                    <h2>🏆 TIM KANDANG DIPREDIKSI MENANG!</h2>
                    <p>Model memprediksi tim kandang memiliki peluang menang.</p>
                </div>
                """, unsafe_allow_html=True)
            else:
                st.markdown("""
                <div class="result-box">
                    <h2>🏀 TIM KANDANG DIPREDIKSI KALAH!</h2>
                    <p>Model memprediksi tim kandang tidak memenangkan pertandingan.</p>
                </div>
                """, unsafe_allow_html=True)

            st.markdown("### 📈 Probabilitas Prediksi")

            col1, col2 = st.columns(2)

            with col1:
                st.metric("Peluang Menang", f"{peluang_menang:.2f}%")
                st.progress(min(max(peluang_menang / 100, 0.0), 1.0))

            with col2:
                st.metric("Peluang Kalah", f"{peluang_kalah:.2f}%")
                st.progress(min(max(peluang_kalah / 100, 0.0), 1.0))

            with st.expander("Lihat Statistik yang Dimasukkan"):
                st.dataframe(
                    pd.DataFrame({
                        "Statistik": [
                            "Field Goal",
                            "Free Throw",
                            "3 Point",
                            "Assist",
                            "Rebound"
                        ],
                        "Tim Kandang": [
                            f"{fg_home}%",
                            f"{ft_home}%",
                            f"{fg3_home}%",
                            ast_home,
                            reb_home
                        ],
                        "Tim Tamu": [
                            f"{fg_away}%",
                            f"{ft_away}%",
                            f"{fg3_away}%",
                            ast_away,
                            reb_away
                        ]
                    }),
                    use_container_width=True,
                    hide_index=True
                )

            st.success("Riwayat prediksi berhasil disimpan!")

            st.info(
                "Hasil ini merupakan prediksi berdasarkan pola data yang "
                "dipelajari oleh model Random Forest, bukan jaminan hasil "
                "pertandingan sebenarnya."
            )

        except Exception as e:
            st.error(f"Terjadi kesalahan saat prediksi: {e}")


# ==========================================
# 8. FOOTER
# ==========================================

st.divider()

st.markdown("""
<div style="text-align:center; color:#aab6c8;">
    <p><b>NBA GAME PREDICTOR</b></p>
    <p>Machine Learning Project — Random Forest</p>
</div>
""", unsafe_allow_html=True)
