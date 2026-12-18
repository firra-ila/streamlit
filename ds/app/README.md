# Rekomendasi Destinasi Wisata Indonesia (Cold Start) — Aplikasi Streamlit

Versi aplikasi web dari notebook `DS2_Kelompok2_Rekomendasi_Wisata_ColdStart.ipynb` (Kelompok 2, Data Science DS2).
Rumus dan alurnya sama dengan notebook. Bedanya, tampilan `ipywidgets` diganti Streamlit agar bisa dibuka lewat link.

## Isi folder

```
app/
├── app.py                  # antarmuka: tab Mode Pengguna Baru + Panel Admin/Peneliti
├── recommender.py          # logika inti dari notebook (pra-pemrosesan, TourismRecommender, evaluasi, SQLite)
├── ekspor_dari_colab.py    # sel tambahan untuk notebook: ekspor CSV bersih + embedding IndoBERT
├── requirements.txt
├── .streamlit/config.toml  # warna tema
└── data/
    ├── destinasi_bersih.csv                 # 956 destinasi hasil Proses 1.0
    ├── wisata_indonesia_final_Running.csv   # dataset mentah (cadangan)
    └── indobert_embeddings.npy              # ← TAMBAHKAN dari Colab (lihat langkah 1)
```

`data/wisata_rekomendasi.db` (SQLite 12 tabel) dibuat otomatis saat aplikasi pertama kali jalan.

## 1. Ekspor embedding IndoBERT dari Colab

Aplikasi tidak memuat model IndoBERT. Ia hanya membaca embedding destinasi yang sudah dihitung, sehingga ringan dan cepat.

1. Buka notebook di Colab, jalankan sel 1–4 (sampai vektorisasi IndoBERT selesai).
2. Tambahkan sel baru berisi kode dari `ekspor_dari_colab.py`, lalu jalankan.
   Notebook `..._plus_ekspor.ipynb` sudah berisi sel ini di bagian paling bawah.
3. `streamlit_data.zip` akan terunduh. Salin `indobert_embeddings.npy` (dan `destinasi_bersih.csv`) ke folder `data/`.

Tanpa berkas `.npy`, aplikasi tetap jalan dengan TF-IDF saja dan Panel Admin menampilkan pemberitahuan.

## 2. Menjalankan di komputer sendiri

```bash
cd app
pip install -r requirements.txt
streamlit run app.py
```

Buka http://localhost:8501.

## 3. Deploy gratis (agar dosen bisa membuka link)

**Streamlit Community Cloud**
1. Unggah folder `app/` ke repositori GitHub (boleh publik). Berkas `.npy` ±3 MB aman diunggah.
2. Masuk ke https://share.streamlit.io → *Create app* → pilih repo, branch, dan file utama `app.py`
   (atau `app/app.py` bila folder ini berada di dalam repo).
3. Opsional: di *Advanced settings → Secrets*, isi `ADMIN_PASSWORD = "sandi-kalian"` agar Panel Admin dikunci.

**Hugging Face Spaces** (alternatif): buat Space baru dengan SDK *Streamlit*, lalu unggah isi folder `app/`.

Catatan: penyimpanan di layanan gratis bersifat sementara. Isi SQLite (sesi, feedback) bisa hilang saat aplikasi di-restart. Untuk demo dan pengujian pengguna, unduh atau tangkap layar log feedback dari Panel Admin setelah sesi uji.

## 4. Gambar destinasi (opsional)

Kolom `path_gambar` berisi folder seperti `gambar_wisata/Air_Terjun_Aling-Aling`.
Bila folder `gambar_wisata/` disalin ke `data/`, gambar pertama di tiap folder otomatis tampil di kartu dan halaman detail.

## Fitur

**Mode Pengguna Baru** — Beranda → Langkah 1 (1–5 kategori minat) → Langkah 2 (anggaran tier & wilayah) →
Langkah 3 (kartu elisitasi Suka/Netral/Lewati) → Hasil Top-N (peta, skor, alasan, unduh JSON) →
Detail (estimasi biaya, rincian 4 komponen skor, rating bintang 1–5 ke tabel `feedback`).

**Panel Admin / Peneliti** — pilih model (TF-IDF/IndoBERT), strategi elisitasi, k, Top-N, bobot w₁–w₄
(berlaku untuk semua pengguna dan disimpan ke `konfigurasi_model`); evaluasi 30 persona
(Precision@5, Recall@5, NDCG@5, Coverage, ILD); perbandingan semua model × strategi + uji Wilcoxon;
log feedback dan jumlah baris tiap tabel.

## 5. Tab "Hasil Pengujian" (publik)

Tab ini menampilkan hasil uji fungsional dan uji performa model dari folder `data/pengujian/`:
`hasil_fungsional.json`, `hasil_performa.json`, dan grafik `g1_model.png`, `g2_ablasi.png`, `g3_k.png`.
Tab ini tidak ikut terkunci kata sandi admin, jadi siapa pun yang membuka link aplikasi bisa melihatnya.

Untuk memperbarui hasilnya: jalankan ulang skrip di `pengujian_project.zip` (`fungsional.py`, `perf.py`),
salin JSON dan grafik barunya ke `data/pengujian/`, lalu push ke GitHub. Karena hasilnya di-cache,
lakukan **Reboot app** di dashboard Streamlit bila angka lama masih tampil.
