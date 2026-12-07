import pandas as pd
from pathlib import Path

# 1. Menentukan base directory (folder tempat script Python ini berada)
BASE_DIR = Path(__file__).resolve().parent

# Tentukan path file input
path_benchmark_zs = BASE_DIR / 'benchmark_zeroshot.json'
path_evaluated_llm = BASE_DIR / 'dataset_evaluated_llm.csv'

# 2. Membaca file JSON dan CSV
df_benchmark = pd.read_json(path_benchmark_zs)
df_llm = pd.read_csv(path_evaluated_llm)

# 3. Memilih kolom yang dibutuhkan dan mengubah namanya langsung
# Dari JSON: id -> Text ID, text -> Zero-Shot
df_benchmark = df_benchmark[['id', 'text']].rename(
    columns={'id': 'Text ID', 'text': 'Zero-Shot'}
)

# Dari CSV: id -> Text ID, Framework -> One-Shot
# (Menggunakan kata kunci 'id' sesuai request, disamakan ke 'Text ID' untuk proses merge)
df_llm = df_llm[['id', 'Framework']].rename(
    columns={'id': 'Text ID', 'Framework': 'One-Shot'}
)

# 4. Menggabungkan (Merge) kedua dataframe berdasarkan 'Text ID'
final_df = df_benchmark.merge(df_llm, on='Text ID')

# 5. Mengurutkan kolom (Total ada 3 kolom)
columns_order = ['Text ID', 'Zero-Shot', 'One-Shot']
final_df = final_df[columns_order]

# 6. Menyimpan hasil gabungan ke file CSV baru
output_path = BASE_DIR / 'dataset_evaluated_ie_llm.csv'
final_df.to_csv(output_path, index=False)

print(f"Selesai! File berhasil digabungkan ke {output_path.name}")