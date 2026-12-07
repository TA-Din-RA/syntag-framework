import pandas as pd
from pathlib import Path

# 1. Baca file CSV
# Jika file berada di folder berbeda, sesuaikan jalurnya (misal: 'path/to/evaluationresults_zeroshot_groq_ie.csv')
BASE_DIR = Path(__file__).resolve().parent
df = pd.read_csv(BASE_DIR / 'evaluationresults_zeroshot_groq_ie.csv')

# 2. Pilih kolom yang dibutuhkan dan ubah nama kolom agar sesuai dengan key JSON yang diinginkan
# 'Text ID' menjadi 'id', 'Groq openai/gpt-oss-120b' menjadi 'text'
df_json = df[['Text ID', 'Groq openai/gpt-oss-120b']].rename(
    columns={
        'Text ID': 'id',
        'Groq openai/gpt-oss-120b': 'text'
    }
)

# 3. Ekspor ke file JSON dengan format orientasi 'records' agar menghasilkan list of dict
# orient='records' akan menghasilkan format: [{"id": 1, "text": "..."}, {"id": 2, "text": "..."}]
# force_ascii=False digunakan agar karakter non-ASCII (jika ada) tidak berubah menjadi kode unik
df_json.to_json(BASE_DIR / 'benchmark_zeroshot.json', orient='records', indent=4, force_ascii=False)

print("File benchmark_zeroshot.json berhasil dibuat!")