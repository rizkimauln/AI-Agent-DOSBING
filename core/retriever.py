import json
import os
import torch
from sentence_transformers import SentenceTransformer, util

MODEL_NAME = "firqaaa/indo-sentence-bert-base"
W_BIDANG = 0.4
W_PUB = 0.6

NORMALISASI_BIDANG = {
    "dss": "Decision Support System (Sistem Pendukung Keputusan)",
    "ai": "Artificial Intelligence (Kecerdasan Buatan)",
    "artificial intelegence": "Artificial Intelligence (Kecerdasan Buatan)",
    "artificial intelligence": "Artificial Intelligence (Kecerdasan Buatan)",
    "se": "Software Engineering (Rekayasa Perangkat Lunak)",
    "software engineering": "Software Engineering (Rekayasa Perangkat Lunak)",
    "si": "Information System (Sistem Informasi)",
    "information system": "Information System (Sistem Informasi)",
    "ar": "Augmented Reality (Realitas Tertambah)",
    "gis": "Geographic Information System (Sistem Informasi Geografis)",
    "natural language processing": "Natural Language Processing (Pemrosesan Bahasa Alami)",
    "machine learning": "Machine Learning (Pembelajaran Mesin)",
    "image processing": "Image Processing (Pengolahan Citra Digital)",
}


class KnowledgeRetriever:
    """Pencarian semantik berbasis Indo-SBERT untuk data dosen dan panduan Sempro."""

    def __init__(
        self,
        dosen_path: str = "data/dataset_dosenif.json",
        sempro_path: str = "data/panduan_sempro.json",
        cache_path: str = "data/embeddings.pt",
    ):
        self.dosen_path = dosen_path
        self.sempro_path = sempro_path
        self.cache_path = cache_path

        self.model = SentenceTransformer(MODEL_NAME)
        self.dosen = self._load_and_clean_dosen(dosen_path)
        self.sempro = self._load_json(sempro_path)

        self._load_or_build_embeddings()

    def _load_json(self, path: str) -> list:
        with open(path, encoding="utf-8", errors="replace") as f:
            return json.load(f)

    def _load_and_clean_dosen(self, path: str) -> list:
        data = self._load_json(path)
        for d in data:
            bidang_bersih = []
            for item in d.get("bidang_keahlian", []):
                for sub in item.split(";"):
                    teks = sub.strip().rstrip(".")
                    if not teks:
                        continue
                    teks_norm = NORMALISASI_BIDANG.get(teks.lower(), teks)
                    bidang_bersih.append(teks_norm)
            d["bidang_keahlian_clean"] = bidang_bersih or ["Informatika"]
        return data

    def _load_or_build_embeddings(self):
        if os.path.exists(self.cache_path):
            cache = torch.load(self.cache_path, map_location="cpu", weights_only=False)
            if (
                cache.get("jumlah_dosen") == len(self.dosen)
                and cache.get("jumlah_sempro") == len(self.sempro)
            ):
                self.emb_bidang = cache["emb_bidang"]
                self.emb_pub = cache["emb_pub"]
                self.emb_sempro = cache["emb_sempro"]
                return

        self.emb_bidang = [
            self.model.encode(d["bidang_keahlian_clean"], convert_to_tensor=True)
            for d in self.dosen
        ]
        self.emb_pub = [
            self.model.encode(d.get("rekam_jejak_publikasi", []), convert_to_tensor=True)
            for d in self.dosen
        ]

        teks_sempro = [
            f"{p['tahap']} - {p['kategori']}. {p['judul']}. "
            f"Kata kunci: {', '.join(p.get('kata_kunci', []))}. {p['konten']}"
            for p in self.sempro
        ]
        self.emb_sempro = self.model.encode(teks_sempro, convert_to_tensor=True)

        os.makedirs(os.path.dirname(self.cache_path), exist_ok=True)
        torch.save(
            {
                "jumlah_dosen": len(self.dosen),
                "jumlah_sempro": len(self.sempro),
                "emb_bidang": self.emb_bidang,
                "emb_pub": self.emb_pub,
                "emb_sempro": self.emb_sempro,
            },
            self.cache_path,
        )

    def cari_dosen(self, topik: str, top_n: int = 5, top_pub: int = 5) -> list[dict]:
        """Cari kandidat dosen relevan berdasarkan topik riset."""
        emb_topik = self.model.encode(topik, convert_to_tensor=True)
        hasil = []

        for d, eb, ep in zip(self.dosen, self.emb_bidang, self.emb_pub):
            sim_bidang = util.cos_sim(emb_topik, eb)[0].max().item()
            sim_pub = util.cos_sim(emb_topik, ep)[0]

            k = min(top_pub, len(sim_pub))
            top = torch.topk(sim_pub, k=k)
            skor_pub = top.values[: min(3, k)].mean().item()
            skor_akhir = W_BIDANG * sim_bidang + W_PUB * skor_pub

            hasil.append(
                {
                    "nama": d["nama"],
                    "email": d.get("email", "-"),
                    "scholar_url": d.get("scholar_url", "-"),
                    "bidang_keahlian": d.get("bidang_keahlian", []),
                    "total_publikasi": len(d.get("rekam_jejak_publikasi", [])),
                    "sim_bidang": round(sim_bidang, 4),
                    "sim_publikasi": round(skor_pub, 4),
                    "skor_akhir": round(skor_akhir, 4),
                    "publikasi_relevan": [
                        {
                            "judul": d["rekam_jejak_publikasi"][idx],
                            "kemiripan": round(val.item(), 4),
                        }
                        for val, idx in zip(top.values, top.indices)
                    ],
                }
            )

        hasil.sort(key=lambda x: x["skor_akhir"], reverse=True)
        return hasil[:top_n]

    def detail_dosen(self, nama_dosen: str) -> dict:
        """Ambil profil dosen berdasarkan nama."""
        query = nama_dosen.lower().strip()
        for d in self.dosen:
            if query in d["nama"].lower():
                return {
                    "nama": d["nama"],
                    "email": d.get("email", "-"),
                    "scholar_url": d.get("scholar_url", "-"),
                    "bidang_keahlian": d.get("bidang_keahlian", []),
                    "total_publikasi": len(d.get("rekam_jejak_publikasi", [])),
                    "contoh_publikasi": d.get("rekam_jejak_publikasi", [])[:10],
                }
        return {"pesan": f"Dosen '{nama_dosen}' tidak ditemukan."}

    def cari_panduan_sempro(self, pertanyaan: str, top_n: int = 3) -> list[dict]:
        """Cari informasi panduan dan formulir Sempro."""
        emb_q = self.model.encode(pertanyaan, convert_to_tensor=True)
        skor = util.cos_sim(emb_q, self.emb_sempro)[0]
        top = torch.topk(skor, k=min(top_n, len(self.sempro)))

        hasil = []
        for val, idx in zip(top.values, top.indices):
            item = self.sempro[idx]
            hasil.append(
                {
                    "tahap": item["tahap"],
                    "kategori": item["kategori"],
                    "judul": item["judul"],
                    "konten": item["konten"],
                    "tautan_dokumen": item.get("tautan_dokumen", []),
                    "skor_kemiripan": round(val.item(), 4),
                }
            )
        return hasil