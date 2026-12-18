# @title 10. Ekspor Data & Embedding untuk Aplikasi Streamlit
# Jalankan setelah sel 3 (pra-pemrosesan) dan sel 4 (vektorisasi) selesai.
# Hasilnya: streamlit_data.zip berisi destinasi_bersih.csv + indobert_embeddings.npy
# Salin kedua berkas itu ke folder app/data/ pada repo Streamlit.
import zipfile

EXPORT_DIR = "streamlit_data"
os.makedirs(EXPORT_DIR, exist_ok=True)

df_dest.to_csv(os.path.join(EXPORT_DIR, "destinasi_bersih.csv"), index=False)
print(f"destinasi_bersih.csv  : {len(df_dest)} destinasi")

if X_indobert is not None:
    np.save(os.path.join(EXPORT_DIR, "indobert_embeddings.npy"), X_indobert.astype(np.float32))
    print(f"indobert_embeddings.npy: {X_indobert.shape}")
else:
    print("IndoBERT tidak aktif; aplikasi akan memakai TF-IDF saja.")

with zipfile.ZipFile("streamlit_data.zip", "w", zipfile.ZIP_DEFLATED) as zf:
    for fn in os.listdir(EXPORT_DIR):
        zf.write(os.path.join(EXPORT_DIR, fn), arcname=fn)

try:
    from google.colab import files
    files.download("streamlit_data.zip")
except ImportError:
    print("Berkas tersimpan di streamlit_data.zip")
