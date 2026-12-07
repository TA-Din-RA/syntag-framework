import pandas as pd
from pathlib import Path
import json

BASE_DIR = Path(__file__).resolve().parent
# 1. Load kedua file CSV menggunakan relative path
# Sesuaikan 'evaluationresults_zeroshot_ie.csv' dengan nama file zero-shot kamu yang sebenarnya
df_zero = pd.read_csv(BASE_DIR / 'evaluationresults_zeroshot_ie.csv')
df_one = pd.read_csv(BASE_DIR / 'evaluationresults_oneshot_ie.csv')

# 2. Ubah nama kolom (rename) dari masing-masing file agar sesuai format baru
df_zero = df_zero.rename(columns={
    "Base Model": "Base_ZeroShot",
    "Fine-Tuned Model": "FineTuned_ZeroShot"
})

df_one = df_one.rename(columns={
    "Base Model": "Base_OneShot",
    "Fine-Tuned Model": "FineTuned_OneShot"
})

# 3. Ambil kolom yang diperlukan saja untuk digabungkan berdasarkan 'Text ID'
df_zero_subset = df_zero[["Text ID", "Base_ZeroShot", "FineTuned_ZeroShot"]]
df_one_subset = df_one[["Text ID", "Base_OneShot", "FineTuned_OneShot"]]

# 4. Gabungkan (Merge) kedua DataFrame berdasarkan 'Text ID'
# Menggunakan how='outer' untuk memastikan jika ada ID yang kelewat di salah satu file, datanya tidak hilang
merged_df = pd.merge(df_zero_subset, df_one_subset, on="Text ID", how="outer")

# 5. Simpan hasil penggabungan menjadi satu file baru dengan relative path
merged_df.to_csv(BASE_DIR / 'dataset_evaluated_8b.csv', index=False)

print("Proses penggabungan selesai! File 'dataset_evaluated_8b.csv' berhasil dibuat.")

# --- TAMBAHAN: PROSES PEMBUATAN 4 FILE JSON PER SKENARIO ---

# Definisikan 4 skenario kolom model beserta nama file output-nya
scenarios = {
    "Base_ZeroShot": "base_zeroshot_8b.json",
    "FineTuned_ZeroShot": "ft_zeroshot_8b.json",
    "Base_OneShot": "base_oneshot_8b.json",
    "FineTuned_OneShot": "ft_oneshot_8b.json"
}

# Lakukan loop untuk membuat masing-masing file JSON langsung dari merged_df
for model_column, file_name in scenarios.items():
    json_output = []
    
    for _, row in merged_df.iterrows():
        model_prediction = row[model_column]
        
        json_output.append({
            "id": row["Text ID"],
            "text": str(model_prediction).strip() if pd.notna(model_prediction) else ""
        })
    
    # Simpan ke file JSON menggunakan relative path
    output_path = BASE_DIR / file_name
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(json_output, f, ensure_ascii=False, indent=4)
        
    print(f"File JSON '{file_name}' berhasil dibuat!")