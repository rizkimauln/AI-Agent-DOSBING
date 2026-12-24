# Sistem Rekomendasi Dosen Pembimbing & Panduan Seminar Proposal

[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://agentdosen.streamlit.app)

Aplikasi berbasis Agentic AI untuk membantu mahasiswa Teknik Informatika dalam mencari rekomendasi dosen pembimbing Tugas Akhir berdasarkan kesesuaian topik riset dan rekam jejak publikasi, serta menyediakan informasi panduan dan formulir Seminar Proposal (Sempro).

**Demo Aplikasi:** [https://agentdosen.streamlit.app](https://agentdosen.streamlit.app)

## Fitur Utama

* **Rekomendasi Dosen Pembimbing:** Mencocokkan topik riset mahasiswa dengan bidang keahlian dan rekam jejak publikasi dosen menggunakan pencarian semantik, lalu menyaring 3 kandidat terbaik beserta alasan akademik, bukti publikasi, email, dan tautan Google Scholar.

* **Panduan Seminar Proposal:** Menjawab pertanyaan seputar persyaratan, alur pelaksanaan, indikator penilaian, revisi, SK pembimbing, dan menyediakan tautan dokumen resmi.

* **Informasi Profil Dosen:** Menampilkan detail bidang keahlian dan daftar publikasi dosen tertentu atau membandingkan antar dosen.

* **Caching Embedding Otomatis:** Menyimpan representasi vektor ke berkas lokal (`data/embeddings.pt`) agar proses pemuatan aplikasi pada eksekusi berikutnya lebih cepat.

## Arsitektur & Teknologi

* **Antarmuka:** Streamlit (tampilan chat terpusat dan minimalis).

* **LLM Agent:** Google Gemini (`gemini-3.5-flash-lite`) melalui pustaka `google-genai` dengan mekanisme *manual tool calling*.

* **Semantic Retrieval:** `firqaaa/indo-sentence-bert-base` (Sentence-BERT dengan *tokenizer* WordPiece) dan PyTorch.

## Struktur Direktori

```
rekomendasi-dosbing-agent/
├── app.py                                   # Antarmuka utama Streamlit
├── core/
│   ├── __init__.py
│   ├── agent.py                             # Logika LLM Agent & pemanggilan tool
│   └── retriever.py                         # Pencarian semantik Indo-SBERT & caching
├── data/
│   ├── dataset_dosenif.json                 # Dataset profil & publikasi dosen
│   ├── panduan_sempro.json                  # Dataset panduan & tautan dokumen Sempro
│   └── embeddings.pt                        # Cache vektor (dibuat otomatis saat run pertama)
├── notebooks/
│   └── Eksperimen_IndoSBERT_Retrieval.ipynb
├── .env                                     # Konfigurasi API key (tidak di-commit)
├── .gitignore
├── requirements.txt
└── README.md
```

## Cara Menjalankan Proyek

### 1. Prasyarat

Pastikan Python 3.10 atau versi lebih baru sudah terpasang, serta siapkan API key Google Gemini dari Google AI Studio.

### 2. Instalasi Dependensi

Buat *virtual environment* dan instal seluruh pustaka yang diperlukan:

```
python -m venv .venv
```

Aktifkan *virtual environment* (Windows PowerShell):

```
.venv\Scripts\Activate.ps1
```

Instal dependensi:

```
pip install -r requirements.txt
```

### 3. Konfigurasi Environment

Buat berkas `.env` pada direktori utama proyek dan tambahkan API key Gemini:

```
GEMINI_API_KEY=masukkan_api_key_anda_di_sini
```

### 4. Menjalankan Aplikasi

Pastikan `dataset_dosenif.json` dan `panduan_sempro.json` sudah berada di dalam folder `data/`, lalu jalankan:

```
streamlit run app.py
```

Pada eksekusi pertama, sistem akan mengunduh model Indo-SBERT dan membangun berkas cache `data/embeddings.pt`. Eksekusi selanjutnya akan langsung memuat vektor dari cache.

## Contoh Penggunaan

* **Rekomendasi Dosen:** *"Rekomendasikan dosen pembimbing untuk topik deteksi ujaran kebencian pada media sosial menggunakan deep learning."*

* **Panduan Sempro:** *"Apa saja berkas persyaratan untuk mendaftar Seminar Proposal?"*

* **Penilaian Sempro:** *"Bagaimana bobot penilaian Seminar Proposal dan syarat kelulusannya?"*

* **Detail Dosen:** *"Tampilkan profil dan contoh publikasi dari [Nama Dosen]."*

---

Copyright © 2026 Rizki Maulana (1237050088). Informatics Engineering, UIN Sunan Gunung Djati Bandung. All rights reserved.