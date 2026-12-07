import re
import os
import json

script_dir = os.path.dirname(os.path.abspath(__file__))
log_file_path = os.path.join(script_dir, "abstrak-generation.log")
json_file_path = os.path.join(script_dir, "information_dataset/extracted_abstrak.json")

retry_pattern = re.compile(r"Tunggu (\d+\.\d+)s\.\.\. \(percobaan (\d+)/\d+\)")
error_pattern = re.compile(r"\[ERROR\]")
stop_pattern = re.compile(r"Berhenti karena API gagal total")

all_wait_times = []
current_text_wait_time = 0.0
last_attempt = 0

def save_text_data():
    global current_text_wait_time, last_attempt
    if current_text_wait_time > 0:
        all_wait_times.append(current_text_wait_time)
    
    current_text_wait_time = 0.0
    last_attempt = 0

if os.path.exists(log_file_path):
    with open(log_file_path, "r", encoding="utf-8") as file:
        for line in file:
            retry_match = retry_pattern.search(line)
            if retry_match:
                wait_time = float(retry_match.group(1))
                current_attempt = int(retry_match.group(2))
                
                if current_attempt == 1 and last_attempt >= 1:
                    save_text_data()
                    
                current_text_wait_time += wait_time
                last_attempt = current_attempt
                continue
                
            if error_pattern.search(line) or stop_pattern.search(line):
                save_text_data()
                continue
    save_text_data()

count_entitas = 0
count_relasi = 0
count_judul = 0
count_masalah = 0
count_domain = 0
count_metodologi = 0
count_dataset = 0
count_evaluasi = 0
count_hasil = 0
total_data_json = 0

if os.path.exists(json_file_path):
    with open(json_file_path, "r", encoding="utf-8") as f:
        try:
            data_json = json.load(f)
            
            if isinstance(data_json, list):
                total_data_json = len(data_json)
                for item in data_json:
                    item_str = json.dumps(item, ensure_ascii=False)
                    
                    if "[Entitas]" in item_str: count_entitas += 1
                    if "[Relasi Antar Entitas]" in item_str: count_relasi += 1
                    if "[Judul Penelitian]" in item_str: count_judul += 1
                    if "[Masalah Penelitian]" in item_str: count_masalah += 1
                    if "[Domain/Topik]" in item_str: count_domain += 1
                    if "[Metodologi/Pendekatan]" in item_str: count_metodologi += 1
                    if "[Dataset/Sumber Data]" in item_str: count_dataset += 1
                    if "[Pendekatan Evaluasi/Validasi]" in item_str: count_evaluasi += 1
                    if "[Hasil/Temuan Utama]" in item_str: count_hasil += 1
                    
        except json.JSONDecodeError:
            print(f"Error: Format JSON pada file {json_file_path} tidak valid.")

print("=== HASIL ANALISIS RATE LIMIT ===")
if all_wait_times:
    total_texts = len(all_wait_times)
    avg_wait = sum(all_wait_times) / total_texts
    max_wait = max(all_wait_times)
    
    print(f"Rata-rata waktu tunggu / teks   : {avg_wait:.2f} detik")
    print(f"Waktu tunggu paling lama / teks : {max_wait:.2f} detik")
else:
    print("Tidak ada log rate limit yang ditemukan atau file log tidak ada.")

print("\n=== HASIL ANALISIS JSON EKSTRAKSI ===")
if total_data_json > 0:
    print(f"Total data dalam file JSON                 : {total_data_json} data")
    print(f"Mengandung [Entitas]                       : {count_entitas} data")
    print(f"Mengandung [Relasi Antar Entitas]          : {count_relasi} data")
    print(f"Mengandung [Judul Penelitian]              : {count_judul} data")
    print(f"Mengandung [Masalah Penelitian]            : {count_masalah} data")
    print(f"Mengandung [Domain/Topik]                  : {count_domain} data")
    print(f"Mengandung [Metodologi/Pendekatan]         : {count_metodologi} data")
    print(f"Mengandung [Dataset/Sumber Data]           : {count_dataset} data")
    print(f"Mengandung [Pendekatan Evaluasi/Validasi]  : {count_evaluasi} data")
    print(f"Mengandung [Hasil/Temuan Utama]            : {count_hasil} data")
else:
    print("Data JSON kosong atau file tidak ditemukan.")