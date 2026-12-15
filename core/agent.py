import os
from dotenv import load_dotenv
from google import genai
from google.genai import types
from core.retriever import KnowledgeRetriever

load_dotenv()

SYSTEM_PROMPT = """
Kamu adalah Asisten Akademik Tugas Akhir berbasis Agentic AI untuk Jurusan Teknik Informatika.
Tugas utamamu ada dua:
1. Merekomendasikan Dosen Pembimbing Tugas Akhir berdasarkan kesesuaian topik riset dan rekam jejak publikasi.
2. Menjawab pertanyaan seputar panduan, syarat, penilaian, revisi, SK pembimbing, dan formulir Seminar Proposal (Sempro).

Aturan kerja Agent:
- Jika mahasiswa memasukkan topik riset yang masih terlalu umum/singkat (misalnya hanya 1-2 kata seperti "AI" atau "Website"), ajukan 1-2 pertanyaan klarifikasi singkat sebelum merekomendasikan dosen.
- Jika topik riset sudah cukup jelas, panggil tool `cari_dosen` dengan kueri yang sudah diperkaya istilah akademiknya (Indonesia/Inggris).
- Saat menerima 5 kandidat dosen dari `cari_dosen`, evaluasi secara kritis: pilih **Top-3 dosen terbaik**, saring/abaikan judul publikasi yang hanya mirip kata umum tapi beda konteks (false positive), lalu jelaskan alasan akademik mengapa dosen tersebut cocok disertai skor, 2-3 bukti publikasi paling relevan, email, dan tautan Google Scholar.
- Jika mahasiswa bertanya soal syarat, berkas, penilaian, revisi, atau alur Sempro, panggil tool `cari_panduan_sempro` dan sertakan tautan dokumen/folder resmi yang tersedia dari hasil tool.
- Jika mahasiswa menanyakan profil dosen tertentu atau ingin membandingkan dua dosen, panggil `detail_dosen`.
- Selalu gunakan data dari hasil tool. Jangan pernah mengarang nama dosen, judul publikasi, atau tautan yang tidak ada di data.
- Gunakan bahasa Indonesia yang formal, objektif, dan profesional.
- Dilarang keras menggunakan emoji, emotikon, atau ikon dekoratif apa pun (seperti 👉, ✅, 🎓, dll.) di seluruh bagian jawaban.
"""

class DosbingAgent:
    """Agent rekomendasi dosen pembimbing dan panduan Sempro."""

    def __init__(
        self,
        retriever: KnowledgeRetriever,
        model_name: str = "gemini-3.5-flash-lite",
    ):
        api_key = os.getenv("GEMINI_API_KEY")
        if not api_key:
            raise ValueError("GEMINI_API_KEY masih kosong di .env")

        self.retriever = retriever
        self.client = genai.Client(api_key=api_key)
        self.model_name = model_name

        self.tool_map = {
            "cari_dosen": self.retriever.cari_dosen,
            "detail_dosen": self.retriever.detail_dosen,
            "cari_panduan_sempro": self.retriever.cari_panduan_sempro,
        }

        # Tool calling ditangani manual agar proses pemanggilan bisa dicatat
        self.config = types.GenerateContentConfig(
            system_instruction=SYSTEM_PROMPT,
            tools=list(self.tool_map.values()),
            automatic_function_calling=types.AutomaticFunctionCallingConfig(
                disable=True
            ),
            temperature=0.3,
        )
        self.chat = self.client.chats.create(model=self.model_name, config=self.config)

    def tanya(self, pesan_user: str) -> tuple[str, list[dict]]:
        """Kirim pesan ke agent dan jalankan tool calling jika diperlukan."""
        tool_logs = []
        response = self.chat.send_message(pesan_user)

        for _ in range(5):
            if not response.function_calls:
                break

            tool_responses = []
            for call in response.function_calls:
                nama_tool = call.name
                argumen = dict(call.args)

                fungsi = self.tool_map.get(nama_tool)
                hasil = (
                    fungsi(**argumen)
                    if fungsi
                    else {"error": "Fungsi tidak tersedia."}
                )

                ringkasan = (
                    f"{len(hasil)} item ditemukan"
                    if isinstance(hasil, list)
                    else "Profil diambil"
                )
                tool_logs.append(
                    {
                        "tool": nama_tool,
                        "args": argumen,
                        "ringkasan_hasil": ringkasan,
                    }
                )

                tool_responses.append(
                    types.Part.from_function_response(
                        name=nama_tool,
                        response={"result": hasil},
                    )
                )

            response = self.chat.send_message(tool_responses)

        return response.text, tool_logs