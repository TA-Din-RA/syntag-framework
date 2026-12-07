import pandas as pd
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
# csv_path_bz = BASE_DIR / 'eval_base_zeroshot.csv'
# csv_path_bo = BASE_DIR / 'eval_base_oneshot.csv'
# csv_path_fz = BASE_DIR / 'eval_finetuned_zeroshot.csv'
# csv_path_fo = BASE_DIR / 'eval_finetuned_oneshot.csv'
csv_path_gz = BASE_DIR / 'eval_groq_zeroshot.csv'

# df_bz = pd.read_csv(csv_path_bz)
# df_bo = pd.read_csv(csv_path_bo)
# df_fz = pd.read_csv(csv_path_fz)
# df_fo = pd.read_csv(csv_path_fo)
df_gz = pd.read_csv(csv_path_gz)

# kolom_numerik = df_bz.drop(columns=['id'], errors='ignore')
# mean_values_bz = kolom_numerik.mean()
# kolom_numerik = df_bo.drop(columns=['id'], errors='ignore')
# mean_values_bo = kolom_numerik.mean()
# kolom_numerik = df_fz.drop(columns=['id'], errors='ignore')
# mean_values_fz = kolom_numerik.mean()
# kolom_numerik = df_fo.drop(columns=['id'], errors='ignore')
# mean_values_fo = kolom_numerik.mean()
kolom_numerik = df_gz.drop(columns=['id'], errors='ignore')
mean_values_gz = kolom_numerik.mean()

# print(f"--- Mean tiap kolom file {csv_path_bz} ---")
# print(mean_values_bz)
# print(f"--- Mean tiap kolom file {csv_path_bo} ---")
# print(mean_values_bo)
# print(f"--- Mean tiap kolom file {csv_path_fz} ---")
# print(mean_values_fz)
# print(f"--- Mean tiap kolom file {csv_path_fo} ---")
# print(mean_values_fo)
print(f"--- Mean tiap kolom file {csv_path_gz} ---")
print(mean_values_gz)
