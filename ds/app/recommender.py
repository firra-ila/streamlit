"""
recommender.py
Logika inti sistem rekomendasi destinasi wisata (cold start), dipindahkan dari notebook
DS2_Kelompok2_Rekomendasi_Wisata_ColdStart.ipynb tanpa mengubah rumus:
  - Proses 1.0  : pra-pemrosesan & profiling dataset
  - Representasi: TF-IDF (dihitung saat aplikasi start) & IndoBERT (dimuat dari file .npy)
  - Proses 2.0-4.0: TourismRecommender (elisitasi kartu, profil pengguna, skor heterogen, re-ranking)
  - Evaluasi    : Precision@K, Recall@K, NDCG@K, Coverage, ILD, simulasi persona
  - Basis data  : TourismDatabase (SQLite, 12 tabel)
Tidak membutuhkan torch/transformers saat aplikasi berjalan.
"""
import os
import re
import math
import json
import sqlite3

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from scipy.stats import wilcoxon

DB_PATH = "data/wisata_rekomendasi.db"

# =============================================================================
# PROSES 1.0 — PRA-PEMROSESAN DATA
# =============================================================================
VALID_CATS = {
    'air terjun', 'alun-alun', 'bukit', 'cafe view', 'candi', 'gunung',
    'kebun binatang', 'lembah', 'mall', 'monumen', 'museum', 'pantai',
    'rumah adat', 'taman', 'wahana keluarga', 'wisata alam', 'wisata edukasi',
    'wisata kerajaan', 'wisata kuliner', 'wisata lampion', 'wisata religi',
    'wisata tematik'
}

TYPO_MAP = {
    'wisate alam': 'wisata alam',
    'wisawi alam': 'wisata alam',
    'wisawa alam': 'wisata alam',
    'wisaub alam': 'wisata alam',
    'wisatr alam': 'wisata alam',
    'wisath alam': 'wisata alam',
}

def norm_cat(c):
    if not isinstance(c, str):
        return ''
    c_clean = re.sub(r'\s+', ' ', c.strip().lower())
    return TYPO_MAP.get(c_clean, c_clean)

def parse_coord(val, is_lat=True):
    if not isinstance(val, str) or not val.strip():
        return np.nan
    s = val.strip().replace(',', '.')
    if s.count('.') <= 1:
        try:
            v = float(s)
            if (is_lat and -12 <= v <= 7) or (not is_lat and 94 <= v <= 142):
                return v
        except ValueError:
            pass
    neg = s.startswith('-')
    digits = re.sub(r'[^0-9]', '', s)
    if not digits:
        return np.nan
    for k in ([1, 2] if is_lat else [2, 3]):
        if len(digits) > k:
            cand = (-1 if neg else 1) * float(digits[:k] + '.' + digits[k:])
            if (is_lat and -11.5 <= cand <= 6.5) or (not is_lat and 94.5 <= cand <= 141.5):
                return cand
    return np.nan

def load_and_clean_dataset(filepath):
    with open(filepath, 'r', encoding='utf-8', errors='replace') as f:
        raw_lines = f.read().splitlines()

    # 1. Row stitching
    records = []
    buf = ""
    for line in raw_lines[1:]:
        first_field = line.split(';', 1)[0]
        if norm_cat(first_field) in VALID_CATS or first_field.startswith('Kebun Binatang Cikembulan;'):
            if buf:
                records.append(buf)
            buf = line
        else:
            buf += " " + line.strip()
    if buf:
        records.append(buf)

    rows = []
    for rec in records:
        r = rec.rstrip(';')
        parts = r.split(';')
        if parts[0].startswith('Kebun Binatang Cikembulan'):
            rows.append({
                'kategori': 'kebun binatang',
                'nama_wisata': 'Kebun Binatang Cikembulan',
                'latitude': -7.105,
                'longitude': 107.905,
                'alamat': ", ".join(parts[:10]).replace('"', ''),
                'provinsi': parts[10].strip(),
                'kota_kabupaten': parts[11].strip(),
                'nama_lengkap': parts[12].strip(),
                'deskripsi': parts[13].strip(),
                'path_gambar': parts[15].strip(),
                'harga_tiket_wisata': parts[16].strip(),
                'estimasi_penginapan': parts[17].strip(),
                'estimasi_transport': parts[18].strip(),
            })
            continue
        if len(parts) == 14:
            desc, pg, ht, ep, et = parts[8], parts[10], parts[11], parts[12], parts[13]
        elif len(parts) > 14:
            desc = ";".join(parts[8:-5])
            pg, ht, ep, et = parts[-4], parts[-3], parts[-2], parts[-1]
        else:
            desc = parts[8] if len(parts) > 8 else ''
            pg, ht, ep, et = '', '', '', ''
        rows.append({
            'kategori': norm_cat(parts[0]),
            'nama_wisata': parts[1].strip(),
            'latitude': parse_coord(parts[2], True),
            'longitude': parse_coord(parts[3], False),
            'alamat': parts[4].strip(),
            'provinsi': parts[5].strip(),
            'kota_kabupaten': parts[6].strip(),
            'nama_lengkap': parts[7].strip(),
            'deskripsi': desc.strip(),
            'path_gambar': pg.strip(),
            'harga_tiket_wisata': ht.strip(),
            'estimasi_penginapan': ep.strip(),
            'estimasi_transport': et.strip(),
        })

    df = pd.DataFrame(rows)
    n_reconstructed = len(df)

    # 2. Imputasi provinsi kosong
    def impute_prov(row):
        if row['provinsi']:
            return row['provinsi']
        txt = f"{row['nama_wisata']} {row['kota_kabupaten']} {row['alamat']}".lower()
        if 'jakarta' in txt:
            return 'DKI Jakarta'
        if any(k in txt for k in ['banten', 'serang', 'tangerang', 'lebak', 'pandeglang', 'rangkasbitung', 'cilegon']):
            return 'Banten'
        if any(k in txt for k in ['jawa barat', 'garut', 'bandung', 'cikembulan', 'bogor', 'bekasi', 'depok']):
            return 'Jawa Barat'
        if 'jawa timur' in txt:
            return 'Jawa Timur'
        if 'jawa tengah' in txt:
            return 'Jawa Tengah'
        if 'yogyakarta' in txt:
            return 'Daerah Istimewa Yogyakarta'
        if 'bali' in txt:
            return 'Bali'
        return 'DKI Jakarta'

    df['provinsi'] = df.apply(impute_prov, axis=1)
    df['kota_kabupaten'] = df['kota_kabupaten'].apply(lambda x: re.sub(r'[^\x00-\x7F]+', '', str(x)).strip())

    # 3. Biaya riil & imputasi median kategori untuk baris terpotong
    for col in ['harga_tiket_wisata', 'estimasi_penginapan', 'estimasi_transport']:
        df[col] = pd.to_numeric(df[col], errors='coerce')
        med_by_cat = df.groupby('kategori')[col].transform('median')
        df[col] = df[col].fillna(med_by_cat).fillna(df[col].median()).round().astype(int)

    # Pemetaan tier_harga
    def get_tier(h):
        if h <= 20000:
            return 1
        elif h <= 50000:
            return 2
        return 3
    df['tier_harga'] = df['harga_tiket_wisata'].apply(get_tier)

    # 4. Normalisasi nama & deduplikasi
    df['nama_norm'] = df['nama_wisata'].apply(
        lambda s: re.sub(r'\s+(Bali|Lombok Timur|Lombok|Garut)$', '', s, flags=re.I).strip()
    )
    df['lat_r'] = df['latitude'].round(4)
    df['lon_r'] = df['longitude'].round(4)
    df = df.drop_duplicates(subset=['nama_norm', 'kategori'], keep='first')
    df = df.drop_duplicates(subset=['kota_kabupaten', 'lat_r', 'lon_r', 'kategori'], keep='first')
    df = df.drop(columns=['lat_r', 'lon_r']).reset_index(drop=True)
    df['nama_wisata'] = df['nama_norm']
    df = df.drop(columns=['nama_norm'])

    # 5. Validasi deskripsi & pembentukan teks_semantik
    GENERIC_BAD = [
        'deskripsi tidak ditemukan', 'berikut ini adalah daftar',
        'adalah sebuah wilayah kabupaten', 'adalah sebuah kabupaten',
        'adalah ibu kota kabupaten', 'adalah sebuah kecamatan',
        'adalah sebuah provinsi di indonesia', 'adalah sebuah negara di belahan',
        'merupakan kota terbesar', 'adalah salah satu kota yang berada'
    ]
    GENERIC_TOKENS = {
        'wisata', 'pantai', 'gunung', 'taman', 'museum', 'candi', 'pura',
        'air', 'terjun', 'bukit', 'danau', 'kota', 'desa', 'alun', 'pasar', 'masjid'
    }
    def validate_desc(row):
        d = str(row['deskripsi']).strip()
        if not d or len(d) < 30:
            return 'kosong'
        dl = d.lower()
        for bad in GENERIC_BAD:
            if bad in dl:
                return 'tidak_relevan'
        tokens = [t.lower() for t in re.findall(r'[a-zA-Z]{4,}', row['nama_wisata'])
                  if t.lower() not in GENERIC_TOKENS]
        if tokens and not any(t in dl for t in tokens):
            return 'tidak_relevan'
        return 'valid'

    df['status_deskripsi'] = df.apply(validate_desc, axis=1)
    df['teks_semantik'] = df.apply(
        lambda r: f"{r['nama_wisata']} | {r['kategori']} | {r['kota_kabupaten']} | {r['provinsi']}" +
                  (f" | {r['deskripsi']}" if r['status_deskripsi'] == 'valid' else ""),
        axis=1
    )
    df.insert(0, 'id_destinasi', range(1, len(df) + 1))

    stats = {
        'baris_fisik': len(raw_lines) - 1,
        'entitas_rekonstruksi': n_reconstructed,
        'entitas_bersih': len(df),
        'jumlah_provinsi': df['provinsi'].nunique(),
        'jumlah_kota': df['kota_kabupaten'].replace('', np.nan).nunique(),
        'jumlah_kategori': df['kategori'].nunique(),
    }
    return df, stats


# =============================================================================
# REPRESENTASI TEKS
# =============================================================================
ID_STOPWORDS = [
    'yang','dan','di','ke','dari','ini','itu','dengan','untuk','pada','adalah',
    'sebagai','dalam','oleh','atau','juga','akan','telah','dapat','tidak','ada',
    'tersebut','sebuah','merupakan','menjadi','lebih','sangat','banyak','serta',
    'antara','saat','hingga','sampai','karena','namun','tetapi','seperti','yaitu',
    'yakni','bisa','memiliki','berada','terletak','secara','tahun','orang','para',
    'bagi','atas','bawah','sekitar','masih','hanya','sudah','belum','agar','supaya',
    'lain','lainnya','bagian','tempat','daerah','wilayah','indonesia','kabupaten','kota','provinsi'
]

def clean_text_for_tfidf(s):
    s = str(s).lower()
    s = re.sub(r'[^a-z0-9\s]', ' ', s)
    return re.sub(r'\s+', ' ', s).strip()


def clean_text_for_tfidf(s):
    s = str(s).lower()
    s = re.sub(r'[^a-z0-9\s]', ' ', s)
    return re.sub(r'\s+', ' ', s).strip()


def build_tfidf(texts):
    """TF-IDF baseline leksikal — parameter sama dengan notebook."""
    vec = TfidfVectorizer(preprocessor=clean_text_for_tfidf, stop_words=ID_STOPWORDS, min_df=2)
    return vec.fit_transform(texts)


def load_indobert_embeddings(path, n_rows):
    """Memuat embedding IndoBERT hasil ekspor Colab. None bila tidak ada / jumlah baris tidak cocok."""
    if not os.path.exists(path):
        return None, "berkas tidak ditemukan"
    X = np.load(path)
    if X.shape[0] != n_rows:
        return None, f"jumlah baris embedding ({X.shape[0]}) tidak sama dengan jumlah destinasi ({n_rows})"
    return X.astype(np.float32), "ok"


# =============================================================================
# PROSES 2.0 – 4.0 — MESIN REKOMENDASI
# =============================================================================
def haversine_km(lat1, lon1, lat2, lon2):
    R = 6371.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * R * math.asin(math.sqrt(a))

def format_rupiah(n):
    return f"Rp{int(n):,}".replace(",", ".")

TIER_LABELS = {1: "Hemat", 2: "Menengah", 3: "Bebas"}

# Titik pusat kota populer (fallback bila kota belum ter-centroid dengan baik)
CITY_CENTROID_OVERRIDE = {
    ('Bali', 'Denpasar'): (-8.6500, 115.2200),
    ('DKI Jakarta', 'Jakarta Pusat'): (-6.1862, 106.8341),
    ('Daerah Istimewa Yogyakarta', 'Yogyakarta'): (-7.7956, 110.3695),
    ('Jawa Barat', 'Bandung'): (-6.9175, 107.6191),
    ('Jawa Timur', 'Surabaya'): (-7.2575, 112.7521),
    ('Jawa Timur', 'Malang'): (-7.9666, 112.6326),
}

class TourismRecommender:
    def __init__(self, df, embeddings_dict):
        self.df = df.reset_index(drop=True).copy()
        self.embeddings = embeddings_dict
        # Proksi popularitas (karena dataset belum memiliki kolom rating):
        # destinasi berdeskripsi valid & panjang teks lebih informatif dianggap lebih dikenal luas
        self.df['pop_proxy'] = (
            (self.df['status_deskripsi'] == 'valid').astype(float) * 2.0 +
            np.log1p(self.df['deskripsi'].fillna('').str.len()) / 10.0
        )

    def get_reference_point(self, provinsi, kota=None):
        if kota and (provinsi, kota) in CITY_CENTROID_OVERRIDE:
            return CITY_CENTROID_OVERRIDE[(provinsi, kota)]
        if kota:
            sub = self.df[(self.df['provinsi'] == provinsi) & (self.df['kota_kabupaten'].str.lower() == kota.lower())]
            if len(sub) > 0:
                return float(sub['latitude'].mean()), float(sub['longitude'].mean())
        sub_prov = self.df[self.df['provinsi'] == provinsi]
        if len(sub_prov) > 0:
            return float(sub_prov['latitude'].mean()), float(sub_prov['longitude'].mean())
        return -6.2000, 106.8166

    def select_elicitation_cards(self, provinsi, explicit_cats=None, k=5, strategy='diverse', seed=42):
        '''Proses 2.0: Memilih k kartu destinasi untuk tahap elisitasi.'''
        if k <= 0:
            return self.df.iloc[0:0].copy()

        pool = self.df[self.df['provinsi'] == provinsi].copy()
        if len(pool) < k:
            pool = self.df.copy()

        rng = np.random.default_rng(seed)

        if strategy == 'acak':
            idx = rng.choice(pool.index.values, size=min(k, len(pool)), replace=False)
            return pool.loc[idx].copy()

        elif strategy == 'terpopuler':
            return pool.sort_values('pop_proxy', ascending=False).head(k).copy()

        else:  # 'diverse' (default): prioritaskan variasi kategori, termasuk minat eksplisit
            selected = []
            used_ids = set()
            cats_order = []
            if explicit_cats:
                cats_order.extend([c for c in explicit_cats if c in pool['kategori'].values])
            other_cats = [c for c in pool['kategori'].value_counts().index if c not in cats_order]
            cats_order.extend(other_cats)

            # Round-robin antar kategori
            cat_groups = {
                c: pool[pool['kategori'] == c].sort_values('pop_proxy', ascending=False)
                for c in cats_order
            }
            ptr = {c: 0 for c in cats_order}
            while len(selected) < k and cats_order:
                progressed = False
                for c in cats_order:
                    grp = cat_groups[c]
                    if ptr[c] < len(grp):
                        row = grp.iloc[ptr[c]]
                        ptr[c] += 1
                        if row['id_destinasi'] not in used_ids:
                            selected.append(row)
                            used_ids.add(row['id_destinasi'])
                            progressed = True
                            if len(selected) == k:
                                break
                if not progressed:
                    break
            return pd.DataFrame(selected)

    def recommend(
        self,
        explicit_cats,
        budget_tier,
        provinsi,
        kota=None,
        liked_ids=None,
        shown_ids=None,
        model_type='tfidf',
        weights=(0.5, 0.2, 0.1, 0.2),
        sigma=50.0,
        top_n=5,
        max_per_category=3,
        session_id="S-0001"
    ):
        '''Proses 3.0 & 4.0: Pembentukan profil pengguna, perhitungan skor, dan re-ranking.'''
        if model_type not in self.embeddings:
            raise ValueError(f"Model '{model_type}' tidak tersedia. Pilihan: {list(self.embeddings.keys())}")

        w1, w2, w3, w4 = weights
        assert abs(sum(weights) - 1.0) < 1e-6, "Jumlah bobot w1+w2+w3+w4 harus sama dengan 1!"

        X = self.embeddings[model_type]
        liked_ids = list(liked_ids or [])
        exclude_ids = set(liked_ids) | set(shown_ids or [])

        # --- Proses 3.0: Pembentukan Profil Pengguna ---
        liked_mask = self.df['id_destinasi'].isin(liked_ids)
        liked_rows = self.df[liked_mask]

        # Profil kategori q_u(c)
        exp_set = list(explicit_cats or [])
        n_exp = len(exp_set)
        if len(liked_rows) > 0:
            liked_cat_prop = liked_rows['kategori'].value_counts(normalize=True).to_dict()
        else:
            liked_cat_prop = {}

        all_cats = set(exp_set) | set(liked_cat_prop.keys())
        q_u = {}
        for c in all_cats:
            p_exp = (1.0 / n_exp) if (n_exp > 0 and c in exp_set) else 0.0
            p_card = liked_cat_prop.get(c, 0.0)
            if len(liked_rows) > 0 and n_exp > 0:
                q_u[c] = 0.5 * p_exp + 0.5 * p_card
            elif len(liked_rows) > 0:
                q_u[c] = p_card
            else:
                q_u[c] = p_exp
        max_q = max(q_u.values()) if q_u else 1.0

        # Profil teks p_u
        if len(liked_rows) > 0:
            liked_indices = liked_rows.index.tolist()
            p_u = np.asarray(X[liked_indices].mean(axis=0))
            if p_u.ndim == 1:
                p_u = p_u.reshape(1, -1)
        else:
            # Cold start murni (k=0 atau tidak ada kartu disukai): gunakan rata-rata destinasi kategori minat
            fallback_rows = self.df[self.df['kategori'].isin(exp_set)]
            if len(fallback_rows) > 0:
                p_u = np.asarray(X[fallback_rows.index.tolist()].mean(axis=0))
                if p_u.ndim == 1:
                    p_u = p_u.reshape(1, -1)
            else:
                p_u = None

        # Titik acuan geografis
        ref_lat, ref_lon = self.get_reference_point(provinsi, kota)

        # --- Proses 4.0: Seleksi Kandidat ---
        cand = self.df[(self.df['provinsi'] == provinsi) & (~self.df['id_destinasi'].isin(exclude_ids))].copy()
        if len(cand) == 0:
            cand = self.df[~self.df['id_destinasi'].isin(exclude_ids)].copy()

        # 4.1 Kemiripan semantik cos(p_u, t_i)
        if p_u is not None:
            cos_scores = cosine_similarity(p_u, X[cand.index.tolist()])[0]
            cos_scores = np.clip(cos_scores, 0.0, 1.0)
        else:
            cos_scores = np.zeros(len(cand))

        # 4.2 Skor kategori, harga riil, lokasi
        cand['s_semantik'] = cos_scores
        cand['s_kategori'] = cand['kategori'].apply(lambda c: q_u.get(c, 0.0) / max_q if max_q > 0 else 0.0)
        cand['s_harga'] = cand['tier_harga'].apply(
            lambda t: 1.0 if t <= budget_tier else max(0.0, 1.0 - 0.5 * (t - budget_tier))
        )
        cand['jarak_km'] = cand.apply(
            lambda r: haversine_km(ref_lat, ref_lon, r['latitude'], r['longitude']), axis=1
        )
        cand['s_lokasi'] = np.exp(-cand['jarak_km'] / sigma)

        # 4.3 Agregasi terbobot
        cand['skor_total'] = (
            w1 * cand['s_semantik'] +
            w2 * cand['s_kategori'] +
            w3 * cand['s_harga'] +
            w4 * cand['s_lokasi']
        )

        # 4.4 Pengurutan & Re-ranking keberagaman
        # Bila kota dipilih: destinasi di kota tujuan didahulukan (prioritas kota),
        # baru sisanya diisi destinasi lain di provinsi yang sama.
        if kota:
            cand['di_kota_tujuan'] = cand['kota_kabupaten'].str.lower() == kota.lower()
        else:
            cand['di_kota_tujuan'] = True
        cand_sorted = cand.sort_values('skor_total', ascending=False)
        in_city = cand_sorted[cand_sorted['di_kota_tujuan']]
        out_city = cand_sorted[~cand_sorted['di_kota_tujuan']]

        selected_rows = []
        selected_ids = set()
        cat_counts = {}

        def take(rows, use_cap):
            for _, row in rows.iterrows():
                if len(selected_rows) >= top_n:
                    return
                if row['id_destinasi'] in selected_ids:
                    continue
                c = row['kategori']
                if use_cap and cat_counts.get(c, 0) >= max_per_category:
                    continue
                selected_rows.append(row)
                selected_ids.add(row['id_destinasi'])
                cat_counts[c] = cat_counts.get(c, 0) + 1

        take(in_city, use_cap=True)    # kota tujuan, dengan batas per kategori
        if kota:
            take(in_city, use_cap=False)   # kota tujuan masih kurang: batas kategori dilonggarkan
        take(out_city, use_cap=True)   # baru diisi dari kota lain di provinsi yang sama (skor tertinggi)

        res_df = pd.DataFrame(selected_rows).reset_index(drop=True)
        res_df.insert(0, 'peringkat', range(1, len(res_df) + 1))

        # 4.5 Penyusunan alasan rekomendasi
        lokasi_label = kota if kota else provinsi
        alasan_list = []
        json_hasil = []
        for _, r in res_df.iterrows():
            reasons = []
            if r['s_kategori'] >= 0.5:
                reasons.append("kategori sesuai minat")
            if r['s_semantik'] >= 0.25:
                reasons.append(f"deskripsi mirip kartu pilihan (cos {r['s_semantik']:.2f})")
            reasons.append(f"tiket {format_rupiah(r['harga_tiket_wisata'])} ({TIER_LABELS[int(r['tier_harga'])]})")
            if kota and not r['di_kota_tujuan']:
                reasons.append(f"di luar {kota} ({r['kota_kabupaten']}), {r['jarak_km']:.0f} km dari {kota}")
            else:
                reasons.append(f"{r['jarak_km']:.0f} km dari {lokasi_label}")
            alasan_str = "; ".join(reasons)
            alasan_list.append(alasan_str)

            json_hasil.append({
                "peringkat": int(r['peringkat']),
                "id_destinasi": int(r['id_destinasi']),
                "destinasi": r['nama_wisata'],
                "kategori": r['kategori'],
                "kota": r['kota_kabupaten'],
                "provinsi": r['provinsi'],
                "skor": round(float(r['skor_total']), 4),
                "biaya": {
                    "tiket": int(r['harga_tiket_wisata']),
                    "penginapan": int(r['estimasi_penginapan']),
                    "transport": int(r['estimasi_transport'])
                },
                "komponen": {
                    "semantik": round(float(r['s_semantik']), 4),
                    "kategori": round(float(r['s_kategori']), 4),
                    "harga": round(float(r['s_harga']), 4),
                    "lokasi": round(float(r['s_lokasi']), 4)
                },
                "jarak_km": round(float(r['jarak_km']), 2),
                "di_kota_tujuan": bool(r['di_kota_tujuan']),
                "alasan": reasons
            })

        res_df['alasan'] = alasan_list

        payload = {
            "id_sesi": session_id,
            "model": model_type,
            "top_n": top_n,
            "bobot": {"w1": w1, "w2": w2, "w3": w3, "w4": w4},
            "profil": {
                "dist_kategori": {k: round(v, 4) for k, v in q_u.items()},
                "ref_lat": round(ref_lat, 5),
                "ref_lon": round(ref_lon, 5),
                "anggaran_tier": budget_tier
            },
            "hasil": json_hasil
        }
        return res_df, payload, p_u


# =============================================================================
# EVALUASI
# =============================================================================
def compute_ndcg(relevances, k):
    rel = np.asarray(relevances[:k], dtype=float)
    if rel.size == 0 or np.sum(rel) == 0:
        return 0.0
    dcg = np.sum((2 ** rel - 1) / np.log2(np.arange(2, rel.size + 2)))
    ideal = np.sort(rel)[::-1]
    idcg = np.sum((2 ** ideal - 1) / np.log2(np.arange(2, ideal.size + 2)))
    return float(dcg / idcg) if idcg > 0 else 0.0

def compute_ild(rec_indices, X_mat):
    if len(rec_indices) < 2:
        return 0.0
    sim = cosine_similarity(X_mat[rec_indices])
    n = len(rec_indices)
    triu = sim[np.triu_indices(n, k=1)]
    return float(np.mean(1.0 - np.clip(triu, 0.0, 1.0)))

def generate_synthetic_personas(df, n_personas=25, seed=42):
    rng = np.random.default_rng(seed)
    # Pilih provinsi dengan minimal 15 destinasi agar simulasi bermakna
    prov_counts = df['provinsi'].value_counts()
    valid_provs = prov_counts[prov_counts >= 15].index.tolist()
    personas = []
    for i in range(n_personas):
        prov = rng.choice(valid_provs)
        sub = df[df['provinsi'] == prov]
        avail_cats = sub['kategori'].value_counts()
        avail_cats = avail_cats[avail_cats >= 2].index.tolist()
        if len(avail_cats) < 2:
            avail_cats = sub['kategori'].unique().tolist()
        n_c = min(int(rng.integers(2, 4)), len(avail_cats))
        cats = rng.choice(avail_cats, size=n_c, replace=False).tolist()
        budget = int(rng.choice([1, 2, 3], p=[0.5, 0.35, 0.15]))
        personas.append({
            'id': f'P-{i+1:03d}',
            'provinsi': prov,
            'explicit_cats': cats,
            'budget_tier': budget
        })
    return personas

def run_persona_evaluation(recommender, personas, model_type='tfidf', k_cards=5,
                           strategy='diverse', top_n=5, weights=(0.5, 0.2, 0.1, 0.2)):
    precisions, recalls, ndcgs, ilds = [], [], [], []
    all_recommended_ids = set()
    df = recommender.df
    X_mat = recommender.embeddings[model_type]

    for idx_p, p in enumerate(personas):
        prov = p['provinsi']
        cats = p['explicit_cats']
        B = p['budget_tier']

        # Ground truth item relevan di provinsi tsb: sesuai kategori minat & tier <= B
        gt_df = df[(df['provinsi'] == prov) & (df['kategori'].isin(cats)) & (df['tier_harga'] <= B)]
        if len(gt_df) < 2:
            gt_df = df[(df['provinsi'] == prov) & (df['kategori'].isin(cats))]
        gt_ids = set(gt_df['id_destinasi'].tolist())
        if not gt_ids:
            continue

        # Simulasi elisitasi kartu
        cards = recommender.select_elicitation_cards(prov, cats, k=k_cards, strategy=strategy, seed=100 + idx_p)
        liked = cards[cards['id_destinasi'].isin(gt_ids)]['id_destinasi'].tolist()
        shown = cards['id_destinasi'].tolist()
        eval_gt = gt_ids - set(shown)
        if not eval_gt:
            continue

        res_df, _, _ = recommender.recommend(
            explicit_cats=cats, budget_tier=B, provinsi=prov,
            liked_ids=liked, shown_ids=shown,
            model_type=model_type, weights=weights, top_n=top_n
        )
        rec_ids = res_df['id_destinasi'].tolist()
        all_recommended_ids.update(rec_ids)

        hits = [1 if rid in eval_gt else 0 for rid in rec_ids]
        precisions.append(sum(hits) / top_n)
        recalls.append(sum(hits) / len(eval_gt))
        ndcgs.append(compute_ndcg(hits, top_n))

        rec_idx = df[df['id_destinasi'].isin(rec_ids)].index.tolist()
        ilds.append(compute_ild(rec_idx, X_mat))

    coverage = len(all_recommended_ids) / len(df)
    return {
        'model': model_type,
        'strategi': strategy,
        'k': k_cards,
        'Precision@5': round(float(np.mean(precisions)), 4),
        'Recall@5': round(float(np.mean(recalls)), 4),
        'NDCG@5': round(float(np.mean(ndcgs)), 4),
        'Coverage': round(float(coverage), 4),
        'Diversity(ILD)': round(float(np.mean(ilds)), 4),
        '_ndcg_list': ndcgs
    }


def compare_models_wilcoxon(recommender, personas, models, k_cards=5, top_n=5, weights=(0.5, 0.2, 0.1, 0.2)):
    """Tabel evaluasi semua model x strategi + uji Wilcoxon NDCG IndoBERT vs TF-IDF (strategi diverse)."""
    rows, ndcg_by_model = [], {}
    for m in models:
        for strat in ['acak', 'terpopuler', 'diverse']:
            r = run_persona_evaluation(recommender, personas, model_type=m, k_cards=k_cards,
                                       strategy=strat, top_n=top_n, weights=weights)
            if strat == 'diverse':
                ndcg_by_model[m] = r['_ndcg_list']
            rows.append({k: v for k, v in r.items() if not k.startswith('_')})
    wil = None
    if 'tfidf' in ndcg_by_model and 'indobert' in ndcg_by_model:
        a, b = np.array(ndcg_by_model['indobert']), np.array(ndcg_by_model['tfidf'])
        if len(a) == len(b) and np.any(a - b != 0):
            stat, pval = wilcoxon(a, b)
            wil = {"stat": float(stat), "p_value": float(pval), "n": int(len(a))}
        else:
            wil = {"stat": None, "p_value": None, "n": int(len(a))}
    return pd.DataFrame(rows), wil


# =============================================================================
# BASIS DATA RELASIONAL (SQLite — 12 tabel)
# =============================================================================
class TourismDatabase:
    def __init__(self, db_path=DB_PATH):
        self.db_path = db_path
        self._init_schema()

    def _conn(self):
        conn = sqlite3.connect(self.db_path)
        conn.execute("PRAGMA foreign_keys = ON;")
        return conn

    def _init_schema(self):
        ddl = '''
        CREATE TABLE IF NOT EXISTS provinsi (
            id_provinsi INTEGER PRIMARY KEY,
            nama_provinsi VARCHAR(60) UNIQUE NOT NULL
        );
        CREATE TABLE IF NOT EXISTS kota_kabupaten (
            id_kota INTEGER PRIMARY KEY,
            id_provinsi INTEGER NOT NULL REFERENCES provinsi(id_provinsi),
            nama_kota VARCHAR(80) NOT NULL
        );
        CREATE TABLE IF NOT EXISTS kategori (
            id_kategori INTEGER PRIMARY KEY,
            nama_kategori VARCHAR(40) UNIQUE NOT NULL
        );
        CREATE TABLE IF NOT EXISTS destinasi (
            id_destinasi INTEGER PRIMARY KEY,
            id_kategori INTEGER NOT NULL REFERENCES kategori(id_kategori),
            id_kota INTEGER REFERENCES kota_kabupaten(id_kota),
            nama_wisata VARCHAR(120) NOT NULL,
            nama_lengkap VARCHAR(200),
            latitude REAL NOT NULL,
            longitude REAL NOT NULL,
            alamat VARCHAR(255),
            deskripsi TEXT,
            status_deskripsi VARCHAR(15) NOT NULL,
            teks_semantik TEXT NOT NULL,
            harga_tiket_wisata INTEGER DEFAULT 0,
            estimasi_penginapan INTEGER,
            estimasi_transport INTEGER,
            tier_harga INTEGER NOT NULL CHECK (tier_harga BETWEEN 1 AND 3),
            path_gambar VARCHAR(255)
        );
        CREATE TABLE IF NOT EXISTS embedding_destinasi (
            id_embedding INTEGER PRIMARY KEY AUTOINCREMENT,
            id_destinasi INTEGER NOT NULL REFERENCES destinasi(id_destinasi),
            jenis_model VARCHAR(10) NOT NULL,
            vektor BLOB NOT NULL,
            UNIQUE (id_destinasi, jenis_model)
        );
        CREATE TABLE IF NOT EXISTS sesi_pengguna (
            id_sesi VARCHAR(20) PRIMARY KEY,
            tipe VARCHAR(10) NOT NULL,
            anggaran_maks_tier INTEGER NOT NULL,
            id_provinsi_tujuan INTEGER REFERENCES provinsi(id_provinsi),
            id_kota_tujuan INTEGER REFERENCES kota_kabupaten(id_kota),
            k INTEGER NOT NULL,
            strategi_elisitasi VARCHAR(12),
            waktu_mulai TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        );
        CREATE TABLE IF NOT EXISTS sesi_kategori_minat (
            id_sesi VARCHAR(20) REFERENCES sesi_pengguna(id_sesi),
            id_kategori INTEGER REFERENCES kategori(id_kategori),
            PRIMARY KEY (id_sesi, id_kategori)
        );
        CREATE TABLE IF NOT EXISTS pilihan_kartu (
            id_pilihan INTEGER PRIMARY KEY AUTOINCREMENT,
            id_sesi VARCHAR(20) NOT NULL REFERENCES sesi_pengguna(id_sesi),
            id_destinasi INTEGER NOT NULL REFERENCES destinasi(id_destinasi),
            respons VARCHAR(8) NOT NULL
        );
        CREATE TABLE IF NOT EXISTS profil_pengguna (
            id_profil INTEGER PRIMARY KEY AUTOINCREMENT,
            id_sesi VARCHAR(20) UNIQUE NOT NULL REFERENCES sesi_pengguna(id_sesi),
            vektor_p_u BLOB,
            dist_kategori TEXT,
            ref_lat REAL,
            ref_lon REAL
        );
        CREATE TABLE IF NOT EXISTS konfigurasi_model (
            id_konfigurasi INTEGER PRIMARY KEY AUTOINCREMENT,
            jenis_model VARCHAR(10) NOT NULL,
            w1 REAL, w2 REAL, w3 REAL, w4 REAL,
            top_n INTEGER DEFAULT 5,
            aktif INTEGER DEFAULT 0
        );
        CREATE TABLE IF NOT EXISTS hasil_rekomendasi (
            id_hasil INTEGER PRIMARY KEY AUTOINCREMENT,
            id_sesi VARCHAR(20) NOT NULL REFERENCES sesi_pengguna(id_sesi),
            id_destinasi INTEGER NOT NULL REFERENCES destinasi(id_destinasi),
            id_konfigurasi INTEGER NOT NULL REFERENCES konfigurasi_model(id_konfigurasi),
            peringkat INTEGER NOT NULL,
            skor_total REAL,
            s_semantik REAL, s_kategori REAL, s_harga REAL, s_lokasi REAL,
            alasan TEXT
        );
        CREATE TABLE IF NOT EXISTS feedback (
            id_feedback INTEGER PRIMARY KEY AUTOINCREMENT,
            id_hasil INTEGER NOT NULL REFERENCES hasil_rekomendasi(id_hasil),
            rating_relevansi INTEGER CHECK (rating_relevansi BETWEEN 1 AND 5),
            waktu TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        );
        '''
        with self._conn() as conn:
            conn.executescript(ddl)

    def populate_master_data(self, df, default_model='tfidf'):
        with self._conn() as conn:
            cur = conn.cursor()
            # Cek apakah sudah terisi
            if cur.execute("SELECT COUNT(*) FROM destinasi").fetchone()[0] > 0:
                return
            # 1. Provinsi
            provs = sorted(df['provinsi'].unique())
            prov_map = {p: i + 1 for i, p in enumerate(provs)}
            cur.executemany("INSERT INTO provinsi VALUES (?, ?)", [(v, k) for k, v in prov_map.items()])

            # 2. Kota/Kabupaten
            kota_pairs = df[['provinsi', 'kota_kabupaten']].drop_duplicates()
            kota_pairs = kota_pairs[kota_pairs['kota_kabupaten'] != '']
            kota_map = {}
            for idx, (_, r) in enumerate(kota_pairs.iterrows(), start=1):
                kota_map[(r['provinsi'], r['kota_kabupaten'])] = idx
                cur.execute("INSERT INTO kota_kabupaten VALUES (?, ?, ?)",
                            (idx, prov_map[r['provinsi']], r['kota_kabupaten']))

            # 3. Kategori
            cats = sorted(df['kategori'].unique())
            cat_map = {c: i + 1 for i, c in enumerate(cats)}
            cur.executemany("INSERT INTO kategori VALUES (?, ?)", [(v, k) for k, v in cat_map.items()])

            # 4. Destinasi
            dest_rows = []
            for _, r in df.iterrows():
                id_kota = kota_map.get((r['provinsi'], r['kota_kabupaten']), None)
                dest_rows.append((
                    int(r['id_destinasi']), cat_map[r['kategori']], id_kota,
                    r['nama_wisata'], r['nama_lengkap'], float(r['latitude']), float(r['longitude']),
                    r['alamat'], r['deskripsi'], r['status_deskripsi'], r['teks_semantik'],
                    int(r['harga_tiket_wisata']), int(r['estimasi_penginapan']), int(r['estimasi_transport']),
                    int(r['tier_harga']), r['path_gambar']
                ))
            cur.executemany(
                "INSERT INTO destinasi VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                dest_rows
            )

            # 5. Konfigurasi awal
            cur.execute(
                "INSERT INTO konfigurasi_model (jenis_model, w1, w2, w3, w4, top_n, aktif) VALUES (?,?,?,?,?,?,?)",
                (default_model, 0.5, 0.2, 0.1, 0.2, 5, 1)
            )
            conn.commit()

    def save_config(self, jenis_model, w1, w2, w3, w4, top_n=5):
        with self._conn() as conn:
            conn.execute("UPDATE konfigurasi_model SET aktif = 0")
            cur = conn.execute(
                "INSERT INTO konfigurasi_model (jenis_model, w1, w2, w3, w4, top_n, aktif) VALUES (?,?,?,?,?,?,1)",
                (jenis_model, w1, w2, w3, w4, top_n)
            )
            return cur.lastrowid

    def get_active_config_id(self):
        with self._conn() as conn:
            row = conn.execute("SELECT id_konfigurasi FROM konfigurasi_model WHERE aktif = 1 ORDER BY id_konfigurasi DESC LIMIT 1").fetchone()
            return row[0] if row else 1

    def log_session_and_results(self, session_id, tipe, budget_tier, provinsi, kota,
                                k, strategy, explicit_cats, card_responses, payload, p_u, res_df):
        with self._conn() as conn:
            cur = conn.cursor()
            p_row = cur.execute("SELECT id_provinsi FROM provinsi WHERE nama_provinsi = ?", (provinsi,)).fetchone()
            id_prov = p_row[0] if p_row else None
            id_kota = None
            if kota and id_prov:
                k_row = cur.execute(
                    "SELECT id_kota FROM kota_kabupaten WHERE id_provinsi = ? AND nama_kota = ?",
                    (id_prov, kota)
                ).fetchone()
                id_kota = k_row[0] if k_row else None

            cur.execute(
                "INSERT OR REPLACE INTO sesi_pengguna (id_sesi, tipe, anggaran_maks_tier, id_provinsi_tujuan, id_kota_tujuan, k, strategi_elisitasi) VALUES (?,?,?,?,?,?,?)",
                (session_id, tipe, budget_tier, id_prov, id_kota, k, strategy)
            )
            for c in explicit_cats:
                c_row = cur.execute("SELECT id_kategori FROM kategori WHERE nama_kategori = ?", (c,)).fetchone()
                if c_row:
                    cur.execute("INSERT OR IGNORE INTO sesi_kategori_minat VALUES (?, ?)", (session_id, c_row[0]))

            for id_dest, resp in card_responses.items():
                cur.execute("INSERT INTO pilihan_kartu (id_sesi, id_destinasi, respons) VALUES (?,?,?)",
                            (session_id, int(id_dest), resp))

            pu_blob = p_u.astype(np.float32).tobytes() if p_u is not None else b""
            cur.execute(
                "INSERT OR REPLACE INTO profil_pengguna (id_sesi, vektor_p_u, dist_kategori, ref_lat, ref_lon) VALUES (?,?,?,?,?)",
                (session_id, pu_blob, json.dumps(payload['profil']['dist_kategori']),
                 payload['profil']['ref_lat'], payload['profil']['ref_lon'])
            )

            cfg_id = self.get_active_config_id()
            hasil_id_map = {}
            for _, r in res_df.iterrows():
                cur.execute(
                    '''INSERT INTO hasil_rekomendasi
                    (id_sesi, id_destinasi, id_konfigurasi, peringkat, skor_total, s_semantik, s_kategori, s_harga, s_lokasi, alasan)
                    VALUES (?,?,?,?,?,?,?,?,?,?)''',
                    (session_id, int(r['id_destinasi']), cfg_id, int(r['peringkat']),
                     float(r['skor_total']), float(r['s_semantik']), float(r['s_kategori']),
                     float(r['s_harga']), float(r['s_lokasi']), r['alasan'])
                )
                hasil_id_map[int(r['id_destinasi'])] = cur.lastrowid
            conn.commit()
            return hasil_id_map

    def get_active_config(self):
        """Konfigurasi model aktif (jenis_model, bobot, top_n) dari tabel konfigurasi_model."""
        with self._conn() as conn:
            row = conn.execute(
                "SELECT jenis_model, w1, w2, w3, w4, top_n FROM konfigurasi_model "
                "WHERE aktif = 1 ORDER BY id_konfigurasi DESC LIMIT 1"
            ).fetchone()
        if not row:
            return None
        return {"model_type": row[0], "weights": (row[1], row[2], row[3], row[4]), "top_n": row[5]}

    def get_table_counts(self):
        with self._conn() as conn:
            names = [r[0] for r in conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%' ORDER BY name")]
            return pd.DataFrame(
                [(n, conn.execute(f"SELECT COUNT(*) FROM {n}").fetchone()[0]) for n in names],
                columns=["tabel", "jumlah_baris"])

    def save_feedback(self, id_hasil, rating):
        with self._conn() as conn:
            conn.execute("INSERT INTO feedback (id_hasil, rating_relevansi) VALUES (?, ?)", (int(id_hasil), int(rating)))
            conn.commit()

    def get_feedback_summary(self):
        with self._conn() as conn:
            return pd.read_sql_query('''
                SELECT f.id_feedback, h.id_sesi, d.nama_wisata, k.nama_kategori,
                       h.peringkat, ROUND(h.skor_total, 4) AS skor_total,
                       f.rating_relevansi, f.waktu
                FROM feedback f
                JOIN hasil_rekomendasi h ON f.id_hasil = h.id_hasil
                JOIN destinasi d ON h.id_destinasi = d.id_destinasi
                JOIN kategori k ON d.id_kategori = k.id_kategori
                ORDER BY f.waktu DESC
            ''', conn)
