import pandas as pd
from pathlib import Path

# 1. Menentukan base directory (folder tempat script Python ini berada)
# Ini memastikan relative path bekerja dengan benar dari mana pun script dieksekusi
BASE_DIR = Path(__file__).resolve().parent

# Jika file JSON berada di folder yang sama dengan script:
path_base_zs = BASE_DIR / 'base_zeroshot_8b.json'
path_ft_zs   = BASE_DIR / 'ft_zeroshot_8b.json'
path_base_os = BASE_DIR / 'base_oneshot_8b.json'
path_ft_os   = BASE_DIR / 'ft_oneshot_8b.json'

# --- OPSIONAL ---
# Jika file JSON kamu berada di dalam sub-folder bernama 'data', ubah menjadi seperti ini:
# path_base_zs = BASE_DIR / 'data' / 'dataset_evaluated_basezeroshot.json'
# -----------------

# 2. Membaca file JSON menggunakan path relatif yang sudah ditentukan
df_base_zs = pd.read_json(path_base_zs)
df_base_os = pd.read_json(path_base_os)
df_ft_zs = pd.read_json(path_ft_zs)
df_ft_os = pd.read_json(path_ft_os)

# 3. Mengubah nama kolom
df_base_zs = df_base_zs.rename(columns={'id': 'Text ID', 'text': 'Base_ZeroShot'})
df_base_os = df_base_os.rename(columns={'id': 'Text ID', 'text': 'Base_OneShot'})
df_ft_zs = df_ft_zs.rename(columns={'id': 'Text ID', 'text': 'FineTuned_ZeroShot'})
df_ft_os = df_ft_os.rename(columns={'id': 'Text ID', 'text': 'FineTuned_OneShot'})

# 4. Menggabungkan (Merge) data
final_df = df_base_zs.merge(df_ft_zs, on='Text ID') \
                     .merge(df_base_os, on='Text ID') \
                     .merge(df_ft_os, on='Text ID')

# 5. Mengurutkan kolom
columns_order = ['Text ID', 'Base_ZeroShot', 'FineTuned_ZeroShot', 'Base_OneShot', 'FineTuned_OneShot']
final_df = final_df[columns_order]

# 6. Menyimpan hasil gabungan ke file CSV (relatif di folder yang sama)
output_path = BASE_DIR / 'dataset_evaluated_ie_8b.csv'
final_df.to_csv(output_path, index=False)

print(f"Selesai! File berhasil digabungkan ke {output_path.name}")