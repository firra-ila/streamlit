"""
app.py — Antarmuka Streamlit
Rekomendasi Destinasi Wisata Indonesia pada Kasus Cold Start Pengguna Baru
Kelompok 2 · Data Science DS2

Menjalankan secara lokal:   streamlit run app.py
"""
import os
import glob
import json
import secrets
from datetime import datetime

import numpy as np
import pandas as pd
import pydeck as pdk
import streamlit as st

from recommender import (
    TIER_LABELS, TourismDatabase, TourismRecommender, build_tfidf,
    compare_models_wilcoxon, format_rupiah, generate_synthetic_personas,
    load_and_clean_dataset, load_indobert_embeddings, run_persona_evaluation,
)

APP_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(APP_DIR, "data")
DB_PATH = os.path.join(DATA_DIR, "wisata_rekomendasi.db")
CLEAN_CSV = os.path.join(DATA_DIR, "destinasi_bersih.csv")
RAW_CSV = os.path.join(DATA_DIR, "wisata_indonesia_final_Running.csv")
INDOBERT_NPY = os.path.join(DATA_DIR, "indobert_embeddings.npy")
IMAGE_DIR = DATA_DIR  # path_gambar dicari relatif terhadap folder ini, mis. data/gambar_wisata/...

SEMUA_KOTA = "Semua Kota/Kabupaten"
STEP_LABELS = ["Beranda", "1. Minat", "2. Anggaran & Wilayah", "3. Kartu Destinasi", "Hasil Top-N", "Detail"]
RESP_LABELS = {"suka": "👍 Suka", "netral": "😐 Netral", "tidak": "👎 Lewati"}
MODEL_LABELS = {"tfidf": "TF-IDF (baseline)", "indobert": "IndoBERT"}

st.set_page_config(page_title="Rekomendasi Wisata Indonesia", page_icon="🗺️", layout="centered")

st.markdown(
    """
    <style>
    .pill {display:inline-block;padding:4px 12px;border-radius:16px;font-size:12px;font-weight:600;margin:0 6px 6px 0;}
    .pill-now {background:#1a73e8;color:#fff;}
    .pill-done {background:#e8f0fe;color:#1a73e8;}
    .pill-next {background:#f1f3f4;color:#5f6368;}
    .meta {font-size:13px;color:#5f6368;margin:0 0 6px 0;}
    .match {background:#e8f0fe;color:#1a73e8;font-weight:700;padding:4px 12px;border-radius:16px;font-size:14px;white-space:nowrap;}
    [data-testid='stMetricValue'] {font-size:1.35rem;}
    .reason {font-size:13px;background:#f8f9fa;padding:6px 10px;border-radius:6px;margin-top:6px;color:#3c4043;}
    </style>
    """,
    unsafe_allow_html=True,
)


# =============================================================================
# SUMBER DAYA BERSAMA (dimuat sekali per server)
# =============================================================================
@st.cache_resource(show_spinner="Memuat dataset dan model…")
def load_resources():
    if os.path.exists(CLEAN_CSV):
        df = pd.read_csv(CLEAN_CSV, keep_default_na=False)
        for col in ["latitude", "longitude"]:
            df[col] = pd.to_numeric(df[col], errors="coerce")
        for col in ["id_destinasi", "harga_tiket_wisata", "estimasi_penginapan", "estimasi_transport", "tier_harga"]:
            df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0).astype(int)
        sumber = "destinasi_bersih.csv"
    else:
        df, _ = load_and_clean_dataset(RAW_CSV)
        sumber = "wisata_indonesia_final_Running.csv (dibersihkan saat start)"

    embeddings = {"tfidf": build_tfidf(df["teks_semantik"])}
    X_bert, status_bert = load_indobert_embeddings(INDOBERT_NPY, len(df))
    if X_bert is not None:
        embeddings["indobert"] = X_bert

    recommender = TourismRecommender(df, embeddings)
    default_model = "indobert" if "indobert" in embeddings else "tfidf"
    db = TourismDatabase(DB_PATH)
    db.populate_master_data(recommender.df, default_model=default_model)
    personas = generate_synthetic_personas(recommender.df, n_personas=30, seed=42)
    return {
        "df": recommender.df, "recommender": recommender, "db": db, "embeddings": embeddings,
        "personas": personas, "sumber": sumber, "status_bert": status_bert, "default_model": default_model,
    }


@st.cache_resource
def shared_config():
    """Konfigurasi aktif yang berlaku untuk semua pengguna (padanan APP_CONFIG di notebook)."""
    res = load_resources()
    cfg = {"model_type": res["default_model"], "strategy": "diverse", "k": 5, "top_n": 5,
           "max_per_category": 3, "weights": (0.5, 0.2, 0.1, 0.2)}
    saved = res["db"].get_active_config()
    if saved and saved["model_type"] in res["embeddings"]:
        cfg.update(saved)
    return cfg


RES = load_resources()
DF = RES["df"]
RECOMMENDER = RES["recommender"]
DB = RES["db"]
CFG = shared_config()


def find_image(path_gambar):
    """Mencari gambar destinasi (path_gambar di dataset berupa folder tanpa ekstensi)."""
    if not path_gambar:
        return None
    base = os.path.join(IMAGE_DIR, path_gambar)
    if os.path.isdir(base):
        files = sorted(glob.glob(os.path.join(base, "*.jp*g")) + glob.glob(os.path.join(base, "*.png")))
        return files[0] if files else None
    for ext in (".jpg", ".jpeg", ".png"):
        if os.path.exists(base + ext):
            return base + ext
    return None


# =============================================================================
# STATE PENGGUNA (per sesi browser)
# =============================================================================
def init_state():
    defaults = {
        "step": 0, "session_id": None, "explicit_cats": [], "budget_tier": 1,
        "provinsi": "Bali", "kota": SEMUA_KOTA, "cards_df": None, "card_responses": {},
        "res_df": None, "payload": None, "hasil_id_map": {}, "selected_detail_id": None,
        "used_cfg": None, "msg": None, "rated": {},
    }
    for k, v in defaults.items():
        st.session_state.setdefault(k, v)


init_state()
S = st.session_state


def go(step):
    S.step = step
    S.msg = None


def start_session():
    S.session_id = f"S-{datetime.now():%y%m%d%H%M%S}-{secrets.token_hex(2)}"[:20]
    S.rated = {}
    go(1)


def submit_categories():
    chosen = S.get("w_cats") or []
    if not 1 <= len(chosen) <= 5:
        S.msg = "Pilih antara 1 sampai 5 kategori terlebih dahulu."
        return
    S.explicit_cats = list(chosen)
    go(2)


def submit_budget_region():
    S.budget_tier = S.w_budget
    S.provinsi = S.w_prov
    S.kota = S.w_kota
    k_val = CFG["k"]
    if k_val > 0:
        S.cards_df = RECOMMENDER.select_elicitation_cards(
            provinsi=S.provinsi, explicit_cats=S.explicit_cats, k=k_val,
            strategy=CFG["strategy"], seed=int(datetime.now().timestamp()) % 10000,
        )
        S.card_responses = {int(r["id_destinasi"]): "netral" for _, r in S.cards_df.iterrows()}
        go(3)
    else:
        S.cards_df = DF.iloc[0:0]
        S.card_responses = {}
        compute_results()


def submit_cards():
    S.card_responses = {
        id_d: (S.get(f"card_{id_d}") or "netral") for id_d in S.card_responses
    }
    compute_results()


def compute_results():
    cfg = dict(CFG)
    liked_ids = [i for i, r in S.card_responses.items() if r == "suka"]
    shown_ids = list(S.card_responses.keys())
    kota_arg = None if S.kota == SEMUA_KOTA else S.kota
    res_df, payload, p_u = RECOMMENDER.recommend(
        explicit_cats=S.explicit_cats, budget_tier=S.budget_tier, provinsi=S.provinsi, kota=kota_arg,
        liked_ids=liked_ids, shown_ids=shown_ids, model_type=cfg["model_type"], weights=cfg["weights"],
        top_n=cfg["top_n"], max_per_category=cfg["max_per_category"], session_id=S.session_id,
    )
    S.hasil_id_map = DB.log_session_and_results(
        session_id=S.session_id, tipe="nyata", budget_tier=S.budget_tier, provinsi=S.provinsi,
        kota=kota_arg, k=cfg["k"], strategy=cfg["strategy"], explicit_cats=S.explicit_cats,
        card_responses=S.card_responses, payload=payload, p_u=p_u, res_df=res_df,
    )
    S.res_df, S.payload, S.used_cfg = res_df, payload, cfg
    go(4)


def open_detail(dest_id):
    S.selected_detail_id = dest_id
    go(5)


def save_rating(dest_id):
    stars = S.get(f"rate_{dest_id}")
    if stars is None:
        S.msg = "Pilih jumlah bintang terlebih dahulu."
        return
    rating = int(stars) + 1  # st.feedback('stars') mengembalikan 0–4
    id_hasil = S.hasil_id_map.get(int(dest_id))
    if id_hasil:
        DB.save_feedback(id_hasil, rating)
        S.rated[int(dest_id)] = rating
        S.msg = None


# =============================================================================
# TAMPILAN — MODE PENGGUNA BARU
# =============================================================================
def progress_pills(step):
    html = []
    for i, lbl in enumerate(STEP_LABELS):
        cls = "pill-now" if i == step else ("pill-done" if i < step else "pill-next")
        html.append(f"<span class='pill {cls}'>{lbl}</span>")
    st.markdown("".join(html), unsafe_allow_html=True)


def show_msg():
    if S.msg:
        st.error(S.msg)


def view_home():
    st.subheader("Rekomendasi Destinasi Wisata Indonesia")
    st.write(
        "Temukan destinasi yang sesuai minat, anggaran, dan lokasi tujuan Anda dalam **3 langkah singkat**, "
        "tanpa akun atau riwayat kunjungan (*cold-start friendly*)."
    )
    c1, c2, c3 = st.columns(3)
    c1.metric("Destinasi bersih", f"{len(DF):,}".replace(",", "."))
    c2.metric("Provinsi", DF["provinsi"].nunique())
    c3.metric("Kategori wisata", DF["kategori"].nunique())
    st.caption(
        f"Model aktif: **{MODEL_LABELS.get(CFG['model_type'], CFG['model_type'])}** · "
        f"Strategi elisitasi: **{CFG['strategy']}** (k = {CFG['k']}) · Top-N = {CFG['top_n']}"
    )
    st.button("Mulai cari rekomendasi →", type="primary", on_click=start_session)


def view_categories():
    st.subheader("Langkah 1 · Pilih kategori minat wisata")
    st.caption("Pilih minimal **1** dan maksimal **5** kategori yang Anda sukai.")
    cats = sorted(DF["kategori"].unique())
    st.pills("Kategori", cats, selection_mode="multi", default=S.explicit_cats, key="w_cats",
             format_func=lambda c: c.title(), label_visibility="collapsed")
    show_msg()
    c1, c2 = st.columns([1, 2])
    c1.button("← Beranda", on_click=go, args=(0,), width="stretch")
    c2.button("Lanjut ke Langkah 2 →", type="primary", on_click=submit_categories, width="stretch")


def view_budget_region():
    st.subheader("Langkah 2 · Anggaran tiket & wilayah tujuan")
    st.radio(
        "Anggaran tiket masuk", options=[1, 2, 3], index=S.budget_tier - 1, key="w_budget",
        format_func=lambda t: {1: "Hemat — tiket ≤ Rp20.000", 2: "Menengah — Rp20.001 sampai Rp50.000",
                               3: "Bebas — semua nominal tiket"}[t],
    )
    provs = sorted(DF["provinsi"].unique())
    st.selectbox("Provinsi tujuan", provs, index=provs.index(S.provinsi) if S.provinsi in provs else 0, key="w_prov")
    kotas = [SEMUA_KOTA] + sorted(k for k in DF.loc[DF["provinsi"] == S.w_prov, "kota_kabupaten"].unique() if k)
    st.selectbox("Kota/kabupaten (opsional)", kotas,
                 index=kotas.index(S.kota) if S.kota in kotas else 0, key="w_kota")
    c1, c2 = st.columns([1, 2])
    c1.button("← Langkah 1", on_click=go, args=(1,), width="stretch")
    label = "Lanjut ke kartu destinasi →" if CFG["k"] > 0 else "Tampilkan rekomendasi →"
    c2.button(label, type="primary", on_click=submit_budget_region, width="stretch")


def view_cards():
    cards = S.cards_df
    st.subheader(f"Langkah 3 · Respons kartu destinasi ({len(cards)} kartu)")
    st.caption("Tandai destinasi yang menarik bagi Anda agar sistem dapat membentuk profil semantik.")
    for idx, (_, r) in enumerate(cards.iterrows(), start=1):
        id_d = int(r["id_destinasi"])
        with st.container(border=True):
            img = find_image(r["path_gambar"])
            if img:
                st.image(img, width="stretch")
            st.markdown(f"**{idx}. {r['nama_wisata']}**")
            st.markdown(
                f"<div class='meta'>{r['kategori'].title()} · {r['kota_kabupaten']} · Tiket "
                f"{format_rupiah(r['harga_tiket_wisata'])} ({TIER_LABELS[int(r['tier_harga'])]})</div>",
                unsafe_allow_html=True,
            )
            snip = (r["deskripsi"][:160] + "…") if r["status_deskripsi"] == "valid" else \
                f"Destinasi kategori {r['kategori']} di {r['kota_kabupaten']}, {r['provinsi']}."
            st.caption(snip)
            st.segmented_control(
                "Respons", options=list(RESP_LABELS), format_func=RESP_LABELS.get,
                default=S.card_responses.get(id_d, "netral"), key=f"card_{id_d}", label_visibility="collapsed",
            )
    c1, c2 = st.columns([1, 2])
    c1.button("← Langkah 2", on_click=go, args=(2,), width="stretch")
    c2.button("Tampilkan rekomendasi Top-N ✨", type="primary", on_click=submit_cards, width="stretch")


def results_map(res_df):
    ref_lat, ref_lon = S.payload["profil"]["ref_lat"], S.payload["profil"]["ref_lon"]
    pts = res_df[["peringkat", "nama_wisata", "kategori", "latitude", "longitude", "jarak_km"]].copy()
    pts["label"] = pts["peringkat"].astype(str)
    pts["info"] = pts.apply(lambda r: f"#{r['peringkat']} {r['nama_wisata']} ({r['jarak_km']:.0f} km)", axis=1)
    ref = pd.DataFrame([{"latitude": ref_lat, "longitude": ref_lon, "info": "Titik acuan lokasi tujuan"}])
    lat_span = max(pts["latitude"].max() - pts["latitude"].min(), 0.05)
    lon_span = max(pts["longitude"].max() - pts["longitude"].min(), 0.05)
    zoom = float(np.clip(np.log2(360 / (max(lat_span, lon_span) * 1.6)) - 0.6, 4, 13))
    deck = pdk.Deck(
        map_style=None,
        initial_view_state=pdk.ViewState(latitude=float(pts["latitude"].mean()),
                                         longitude=float(pts["longitude"].mean()), zoom=zoom),
        layers=[
            pdk.Layer("ScatterplotLayer", ref, get_position="[longitude, latitude]", get_radius=1,
                      radius_min_pixels=7, get_fill_color=[234, 104, 52], stroked=True,
                      get_line_color=[255, 255, 255], line_width_min_pixels=2, pickable=True),
            pdk.Layer("ScatterplotLayer", pts, get_position="[longitude, latitude]", get_radius=1,
                      radius_min_pixels=11, get_fill_color=[26, 115, 232], stroked=True,
                      get_line_color=[255, 255, 255], line_width_min_pixels=2, pickable=True),
            pdk.Layer("TextLayer", pts, get_position="[longitude, latitude]", get_text="label",
                      get_size=13, get_color=[255, 255, 255], get_alignment_baseline="'center'"),
        ],
        tooltip={"text": "{info}"},
    )
    st.pydeck_chart(deck, height=320)
    st.caption("🔵 destinasi rekomendasi (nomor = peringkat) · 🟠 titik acuan lokasi tujuan")


def view_results():
    res_df, cfg = S.res_df, S.used_cfg
    kota_txt = f" ({S.kota})" if S.kota != SEMUA_KOTA else ""
    st.subheader(f"Hasil rekomendasi Top-{len(res_df)} — {S.provinsi}{kota_txt}")
    n_suka = sum(1 for v in S.card_responses.values() if v == "suka")
    st.caption(
        f"Sesi **{S.session_id}** · Model **{MODEL_LABELS.get(cfg['model_type'])}** · "
        f"Anggaran **{TIER_LABELS[S.budget_tier]}** · Minat **{', '.join(S.explicit_cats)}** · "
        f"Kartu disukai: **{n_suka}**"
    )
    if len(res_df) == 0:
        st.warning("Tidak ada destinasi yang bisa direkomendasikan untuk kombinasi ini.")
    else:
        if S.kota != SEMUA_KOTA and "di_kota_tujuan" in res_df:
            n_in = int(res_df["di_kota_tujuan"].sum())
            if n_in < len(res_df):
                n_kota = int(((DF["provinsi"] == S.provinsi) & (DF["kota_kabupaten"] == S.kota)).sum())
                st.info(
                    f"{S.kota} hanya punya {n_kota} destinasi di dataset"
                    + (", sebagian sudah tampil sebagai kartu di Langkah 3" if n_in < n_kota else "")
                    + f". Peringkat 1–{n_in} berada di {S.kota}; sisanya dari kota lain di {S.provinsi} dengan skor tertinggi."
                    if n_in > 0 else
                    f"Tidak ada destinasi di {S.kota} yang bisa direkomendasikan, jadi ditampilkan "
                    f"destinasi dengan skor tertinggi di {S.provinsi}."
                )
        results_map(res_df)
        for _, r in res_df.iterrows():
            with st.container(border=True):
                c1, c2 = st.columns([4, 1])
                c1.markdown(f"**#{int(r['peringkat'])} {r['nama_wisata']}**")
                c1.markdown(
                    f"<div class='meta'>{r['kategori'].title()} · {r['kota_kabupaten']} · "
                    f"Tiket <b>{format_rupiah(r['harga_tiket_wisata'])}</b> · {r['jarak_km']:.0f} km"
                    + ("" if r.get("di_kota_tujuan", True) else f" · <b>di luar {S.kota}</b>")
                    + "</div>",
                    unsafe_allow_html=True,
                )
                c2.markdown(f"<div style='text-align:right'><span class='match'>{r['skor_total']*100:.1f}%</span></div>",
                            unsafe_allow_html=True)
                st.markdown(f"<div class='reason'><b>Alasan:</b> {r['alasan']}</div>", unsafe_allow_html=True)
                rated = S.rated.get(int(r["id_destinasi"]))
                label = f"Detail & penilaian" + (f" · sudah dinilai {rated}/5" if rated else "")
                st.button(label, key=f"det_{int(r['id_destinasi'])}", on_click=open_detail,
                          args=(int(r["id_destinasi"]),))
    with st.expander("Luaran JSON terstruktur (untuk laporan)"):
        st.json(S.payload, expanded=False)
        st.download_button("Unduh JSON", json.dumps(S.payload, indent=2, ensure_ascii=False),
                           file_name=f"rekomendasi_{S.session_id}.json", mime="application/json")
    c1, c2 = st.columns(2)
    c1.button("↻ Ubah preferensi (Langkah 1)", on_click=go, args=(1,), width="stretch")
    c2.button("Mulai sesi baru", on_click=start_session, width="stretch")


def view_detail():
    res_df, cfg = S.res_df, S.used_cfg
    r = res_df[res_df["id_destinasi"] == S.selected_detail_id].iloc[0]
    id_d = int(r["id_destinasi"])
    w1, w2, w3, w4 = cfg["weights"]
    img = find_image(r["path_gambar"])
    if img:
        st.image(img, width="stretch")
    st.subheader(r["nama_wisata"])
    st.markdown(
        f"<div class='meta'>{r['kategori'].title()} · {r['kota_kabupaten']}, {r['provinsi']} · "
        f"Koordinat ({r['latitude']:.4f}, {r['longitude']:.4f}) · Jarak {r['jarak_km']:.1f} km</div>",
        unsafe_allow_html=True,
    )
    desc = r["deskripsi"] if r["status_deskripsi"] == "valid" else \
        "(Deskripsi tidak relevan/tersedia — vektor dibentuk dari atribut terstruktur.)"
    st.write(desc[:450] + ("…" if len(desc) > 450 else ""))

    st.markdown("##### Estimasi biaya perjalanan")
    total = int(r["harga_tiket_wisata"]) + int(r["estimasi_penginapan"]) + int(r["estimasi_transport"])
    c = st.columns(4)
    c[0].metric("Tiket masuk", format_rupiah(r["harga_tiket_wisata"]))
    c[1].metric("Penginapan/malam", format_rupiah(r["estimasi_penginapan"]))
    c[2].metric("Transport lokal", format_rupiah(r["estimasi_transport"]))
    c[3].metric("Estimasi total", format_rupiah(total))

    st.markdown(f"##### Rincian skor kecocokan ({r['skor_total']*100:.1f}%)")
    for label, val, w in [
        ("Kemiripan semantik cos(pᵤ, tᵢ)", r["s_semantik"], w1),
        ("Kesesuaian kategori", r["s_kategori"], w2),
        ("Kesesuaian anggaran", r["s_harga"], w3),
        ("Kedekatan lokasi", r["s_lokasi"], w4),
    ]:
        st.progress(float(np.clip(val, 0, 1)),
                    text=f"**{label}** — nilai {val:.3f} × bobot {w:.2f} = kontribusi {val*w:.3f}")

    st.markdown("##### Seberapa relevan rekomendasi ini untuk Anda?")
    if id_d in S.rated:
        st.success(f"✓ Terima kasih! Rating {S.rated[id_d]}/5 sudah tersimpan ke tabel feedback.")
    else:
        st.feedback("stars", key=f"rate_{id_d}")
        show_msg()
        st.button("Simpan penilaian", type="primary", on_click=save_rating, args=(id_d,))
    st.button("← Kembali ke hasil Top-N", on_click=go, args=(4,))


def user_tab():
    progress_pills(S.step)
    {0: view_home, 1: view_categories, 2: view_budget_region, 3: view_cards,
     4: view_results, 5: view_detail}[S.step]()


# =============================================================================
# TAMPILAN — PANEL ADMIN / PENELITI
# =============================================================================
def admin_password_ok():
    try:
        pwd = st.secrets.get("ADMIN_PASSWORD")
    except Exception:
        pwd = None
    if not pwd:
        return True
    if S.get("admin_ok"):
        return True
    entered = st.text_input("Kata sandi admin", type="password")
    if entered:
        if entered == pwd:
            S.admin_ok = True
            st.rerun()
        st.error("Kata sandi salah.")
    return False


def admin_tab():
    st.subheader("Panel Admin / Peneliti")
    if not admin_password_ok():
        return
    models = list(RES["embeddings"].keys())
    if "indobert" not in models:
        st.info(f"IndoBERT belum aktif ({RES['status_bert']}). Taruh `indobert_embeddings.npy` hasil ekspor "
                "Colab di folder `data/` lalu muat ulang aplikasi. Sementara ini hanya TF-IDF yang tersedia.")

    st.markdown("##### Konfigurasi model aktif")
    c1, c2 = st.columns(2)
    m = c1.selectbox("Model representasi teks", models, index=models.index(CFG["model_type"]),
                     format_func=MODEL_LABELS.get)
    strat_opts = ["diverse", "terpopuler", "acak"]
    s = c2.selectbox("Strategi elisitasi kartu", strat_opts, index=strat_opts.index(CFG["strategy"]))
    c3, c4 = st.columns(2)
    k_opts, n_opts = [0, 3, 5, 10], [3, 5, 10]
    k = c3.selectbox("Jumlah kartu (k)", k_opts, index=k_opts.index(CFG["k"]) if CFG["k"] in k_opts else 2)
    n = c4.selectbox("Top-N", n_opts, index=n_opts.index(CFG["top_n"]) if CFG["top_n"] in n_opts else 1)

    w = CFG["weights"]
    c = st.columns(4)
    w1 = c[0].number_input("w₁ semantik", 0.0, 1.0, float(w[0]), 0.05, format="%.2f")
    w2 = c[1].number_input("w₂ kategori", 0.0, 1.0, float(w[1]), 0.05, format="%.2f")
    w3 = c[2].number_input("w₃ harga", 0.0, 1.0, float(w[2]), 0.05, format="%.2f")
    w4 = c[3].number_input("w₄ lokasi", 0.0, 1.0, float(w[3]), 0.05, format="%.2f")
    total = w1 + w2 + w3 + w4
    ok_sum = abs(total - 1.0) < 1e-6
    (st.success if ok_sum else st.error)(f"Total bobot: {total:.2f} (wajib = 1,00)".replace(".", ",", 1))

    if st.button("Simpan konfigurasi", type="primary", disabled=not ok_sum):
        weights = tuple(round(x, 3) for x in (w1, w2, w3, w4))
        CFG.update({"model_type": m, "strategy": s, "k": k, "top_n": n, "weights": weights})
        DB.save_config(m, *weights, top_n=n)
        st.success(f"✓ Konfigurasi aktif diperbarui untuk semua pengguna dan disimpan ke SQLite "
                   f"({MODEL_LABELS[m]}, k={k}, {s}, Top-{n}).")

    st.divider()
    st.markdown("##### Evaluasi simulasi 30 persona")
    st.caption("Ground truth: destinasi di provinsi persona yang kategorinya sesuai minat dan tier harganya ≤ anggaran.")
    c1, c2 = st.columns(2)
    if c1.button("Evaluasi konfigurasi di atas", width="stretch"):
        with st.spinner("Menjalankan simulasi…"):
            r = run_persona_evaluation(RECOMMENDER, RES["personas"], model_type=m, k_cards=k,
                                       strategy=s, top_n=n, weights=(w1, w2, w3, w4))
        S.eval_single = pd.DataFrame([{kk: vv for kk, vv in r.items() if not kk.startswith("_")}])
    if c2.button("Bandingkan semua model & strategi", width="stretch"):
        with st.spinner("Membandingkan model dan strategi…"):
            S.eval_all = compare_models_wilcoxon(RECOMMENDER, RES["personas"], models, k_cards=5, top_n=5)
    if S.get("eval_single") is not None:
        st.dataframe(S.eval_single, hide_index=True, width="stretch")
    if S.get("eval_all") is not None:
        tbl, wil = S.eval_all
        st.dataframe(tbl, hide_index=True, width="stretch")
        if wil is None:
            st.caption("Uji Wilcoxon IndoBERT vs TF-IDF membutuhkan kedua model aktif.")
        elif wil["p_value"] is None:
            st.caption("Uji Wilcoxon: skor NDCG@5 kedua model identik pada sampel persona ini.")
        else:
            st.caption(f"Uji Wilcoxon NDCG@5 (IndoBERT vs TF-IDF, strategi diverse, n={wil['n']}): "
                       f"stat = {wil['stat']:.4f}, p-value = {wil['p_value']:.4f}")

    st.divider()
    st.markdown("##### Log feedback pengguna (SQLite)")
    fb = DB.get_feedback_summary()
    if len(fb) == 0:
        st.caption("Belum ada penilaian dari pengguna.")
    else:
        c1, c2 = st.columns(2)
        c1.metric("Jumlah penilaian", len(fb))
        c2.metric("Rata-rata rating relevansi", f"{fb['rating_relevansi'].mean():.2f} / 5")
        st.dataframe(fb, hide_index=True, width="stretch")
    with st.expander("Isi basis data (12 tabel)"):
        st.dataframe(DB.get_table_counts(), hide_index=True, width="stretch")
        st.caption(f"Sumber data: {RES['sumber']}")


# =============================================================================
# =============================================================================
# TAMPILAN — HASIL PENGUJIAN (publik)
# =============================================================================
UJI_DIR = os.path.join(DATA_DIR, "pengujian")


@st.cache_data
def load_test_results():
    f_path = os.path.join(UJI_DIR, "hasil_fungsional.json")
    p_path = os.path.join(UJI_DIR, "hasil_performa.json")
    fung = json.load(open(f_path, encoding="utf-8")) if os.path.exists(f_path) else None
    perf = json.load(open(p_path, encoding="utf-8")) if os.path.exists(p_path) else None
    return fung, perf


def _fmt_table(rows, cols, rename=None, digits=3):
    df = pd.DataFrame(rows)[cols]
    if "model" in df:
        df["model"] = df["model"].map(MODEL_LABELS).fillna(df["model"])
    for c in df.columns:
        if pd.api.types.is_float_dtype(df[c]):
            df[c] = df[c].map(lambda v: f"{v:.{digits}f}".replace(".", ","))
    return df.rename(columns=rename or {})


def _img(name, caption):
    path = os.path.join(UJI_DIR, name)
    if os.path.exists(path):
        st.image(path, caption=caption, width="stretch")


def results_tab():
    st.subheader("Hasil Pengujian Sistem")
    fung, perf = load_test_results()
    if fung is None and perf is None:
        st.info("Hasil pengujian belum tersedia. Taruh `hasil_fungsional.json` dan `hasil_performa.json` di folder `data/pengujian/`.")
        return
    st.caption("Hasil pengujian fungsional (black-box) dan pengujian performa model "
               "pada 956 destinasi. Detail metode ada di laporan project Kelompok 2.")

    sub_f, sub_p = st.tabs(["Pengujian fungsional", "Performa model"])

    with sub_f:
        if fung is None:
            st.info("Hasil pengujian fungsional belum tersedia.")
        else:
            df = pd.DataFrame(fung)
            n_ok = int((df["status"] == "Berhasil").sum())
            c1, c2, c3 = st.columns(3)
            c1.metric("Skenario diuji", len(df))
            c2.metric("Berhasil", n_ok)
            c3.metric("Tingkat keberhasilan", f"{n_ok / len(df) * 100:.0f}%")
            st.caption("Metode black-box, dijalankan otomatis dengan Streamlit AppTest.")
            fitur = ["Semua fitur"] + list(dict.fromkeys(df["fitur"]))
            pilih = st.selectbox("Saring berdasarkan fitur", fitur)
            if pilih != "Semua fitur":
                df = df[df["fitur"] == pilih]
            tabel = df[["id", "fitur", "skenario", "harapan", "hasil", "status"]].rename(columns={
                "id": "ID", "fitur": "Fitur", "skenario": "Skenario", "harapan": "Hasil yang diharapkan",
                "hasil": "Hasil pengujian", "status": "Status"}).set_index("ID")
            st.table(tabel)
            st.download_button("Unduh hasil fungsional (JSON)", json.dumps(fung, indent=1, ensure_ascii=False),
                               file_name="hasil_fungsional.json", mime="application/json")

    with sub_p:
        if perf is None:
            st.info("Hasil pengujian performa belum tersedia.")
            return
        p100 = {r["model"]: r for r in perf["persona100"]}
        w100 = perf["wilcoxon_100"]
        st.markdown("##### Ringkasan (100 persona, strategi diverse)")
        c = st.columns(4)
        for col, key in zip(c[:3], ["Precision@5", "Recall@5", "NDCG@5"]):
            b, t = p100["indobert"][key], p100["tfidf"][key]
            col.metric(f"{key} IndoBERT", f"{b:.3f}".replace(".", ","),
                       delta=f"{b - t:+.3f} vs TF-IDF".replace(".", ","))
        c[3].metric("Wilcoxon NDCG@5", f"p = {w100['p']:.4f}".replace(".", ","),
                    delta="signifikan" if w100["p"] < 0.05 else "tidak signifikan",
                    delta_color="normal" if w100["p"] < 0.05 else "off")
        _img("g1_model.png", "Perbandingan metrik TF-IDF dan IndoBERT pada 100 persona")

        st.markdown("##### Perbandingan model × strategi elisitasi (30 persona)")
        st.dataframe(_fmt_table(perf["utama"], ["model", "strategi", "Precision@5", "Recall@5", "NDCG@5", "Coverage", "ILD_ruang_TFIDF"],
                                {"model": "Model", "strategi": "Strategi", "ILD_ruang_TFIDF": "ILD (ruang TF-IDF)"}),
                     hide_index=True, width="stretch")
        wl = perf["wilcoxon_30"]
        st.caption("Uji Wilcoxon NDCG@5 (30 persona): " + "; ".join(
            f"{s}: p = {wl[s]['p']:.3f}".replace(".", ",") if wl[s]["p"] is not None else f"{s}: identik"
            for s in ["acak", "terpopuler", "diverse"]) + " — tidak signifikan karena sebagian besar persona memperoleh NDCG yang sama.")

        st.markdown("##### Uji ablasi bobot komponen skor (100 persona)")
        _img("g2_ablasi.png", "NDCG@5 pada berbagai konfigurasi bobot")
        st.dataframe(_fmt_table(perf["ablasi"], ["konfigurasi", "model", "Precision@5", "Recall@5", "NDCG@5", "Coverage"],
                                {"konfigurasi": "Konfigurasi bobot", "model": "Model"}),
                     hide_index=True, width="stretch")
        st.info("Tanpa komponen semantik, NDCG@5 justru tertinggi karena ground truth persona sintetis disusun dari "
                "kategori dan harga. Evaluasi sintetis belum mengukur manfaat semantik IndoBERT secara penuh, "
                "sehingga diperlukan penilaian pengguna nyata.")

        st.markdown("##### Pengaruh jumlah kartu elisitasi (30 persona)")
        _img("g3_k.png", "Precision@5 dan Recall@5 untuk k = 0, 3, 5, 10")

        st.markdown("##### Waktu komputasi")
        wt = perf["waktu_ms"]
        labels = {"praproses_csv_mentah": "Pra-pemrosesan CSV mentah (sekali saat start)", "bangun_tfidf": "Membangun TF-IDF (sekali saat start)",
                  "muat_indobert_npy": "Memuat embedding IndoBERT (sekali saat start)", "elisitasi_kartu": "Memilih 5 kartu elisitasi",
                  "rekomendasi_tfidf": "Rekomendasi Top-5 (TF-IDF)", "rekomendasi_indobert": "Rekomendasi Top-5 (IndoBERT)",
                  "rekomendasi_jatim_indobert": "Rekomendasi Top-5, kandidat terbanyak (IndoBERT)", "evaluasi_30_persona": "Evaluasi 30 persona"}
        st.dataframe(pd.DataFrame([{"Proses": labels.get(k, k), "Waktu (ms)": f"{v:.1f}".replace(".", ",")} for k, v in wt.items()]),
                     hide_index=True, width="stretch")
        st.download_button("Unduh hasil performa (JSON)", json.dumps(perf, indent=1, ensure_ascii=False),
                           file_name="hasil_performa.json", mime="application/json")


# =============================================================================
tab_user, tab_uji, tab_admin = st.tabs(["🗺️ Mode Pengguna Baru", "📊 Hasil Pengujian", "⚙️ Panel Admin / Peneliti"])
with tab_user:
    user_tab()
with tab_uji:
    results_tab()
with tab_admin:
    admin_tab()
