import hashlib
import json
import re
import base64
from pathlib import Path
from typing import List, Dict, Tuple

import streamlit as st
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from google import genai
from google.genai import types

try:
    import chromadb
    from rank_bm25 import BM25Okapi
    ADVANCED_PACKAGES_AVAILABLE = True
except ImportError:
    chromadb = None
    BM25Okapi = None
    ADVANCED_PACKAGES_AVAILABLE = False


# =========================================================
# 1. KONFIGURASI
# =========================================================

APP_TITLE = "Library Assistant"
GENERATION_MODEL = "gemini-3.5-flash-lite"
EMBEDDING_MODEL = "gemini-embedding-001"

BASE_DIR = Path(__file__).parent
DOCUMENT_DIR = BASE_DIR / "documents"
VECTOR_DIR = BASE_DIR / "vector_db"

TOP_K = 5
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 150

st.set_page_config(
    page_title=APP_TITLE,
    page_icon="📚",
    layout="wide"
)

LOGO_PATH = BASE_DIR / "assets" / "logo_trisakti.png"


# =========================================================
# 2. DESAIN CSS
# =========================================================

st.markdown("""
<style>

:root {
    --navy: #102B50;
    --blue: #174477;
    --gold: #C5A46D;
    --paper: #F3F6FA;
}

.stApp {
    background: #F4F6FA;
}

.block-container {
    max-width: 1180px;
    padding-top: 1.2rem;
    padding-bottom: 3rem;
}

header[data-testid="stHeader"] {
    background: transparent;
}

/* SIDEBAR */

section[data-testid="stSidebar"] {
    background: linear-gradient(
        180deg,
        #102B50 0%,
        #173B66 100%
    );
}

section[data-testid="stSidebar"] * {
    color: #F7FAFF !important;
}

/* Input sidebar tetap putih agar mudah dibaca */

section[data-testid="stSidebar"] input {
    color: #102B50 !important;
    background: #FFFFFF !important;
}

/* TOMBOL SIDEBAR NAVY */

section[data-testid="stSidebar"] button,
section[data-testid="stSidebar"] a[data-testid="stLinkButton"],
section[data-testid="stSidebar"] [data-testid="stBaseButton-secondary"],
section[data-testid="stSidebar"] [data-testid="stBaseButton-primary"] {

    background: linear-gradient(
        135deg,
        #173B66 0%,
        #245482 100%
    ) !important;

    color: #FFFFFF !important;

    border: 1px solid #C5A46D !important;

    border-radius: 11px !important;

    font-weight: 600 !important;

    box-shadow: 0 3px 10px rgba(0,0,0,.12) !important;

    transition: all .2s ease !important;
}

section[data-testid="stSidebar"] button p,
section[data-testid="stSidebar"] a[data-testid="stLinkButton"] p,
section[data-testid="stSidebar"] button span,
section[data-testid="stSidebar"] a[data-testid="stLinkButton"] span {

    color: #FFFFFF !important;
}

/* HOVER TOMBOL */

section[data-testid="stSidebar"] button:hover,
section[data-testid="stSidebar"] a[data-testid="stLinkButton"]:hover {

    background: linear-gradient(
        135deg,
        #285887 0%,
        #356C9E 100%
    ) !important;

    color: #FFFFFF !important;

    border-color: #E5C778 !important;

    transform: translateY(-1px);
}

section[data-testid="stSidebar"] button:focus,
section[data-testid="stSidebar"] a[data-testid="stLinkButton"]:focus {

    outline: 2px solid #E5C778 !important;
    outline-offset: 2px !important;
}

/* TOMBOL CHAT */

.stButton > button {
    border-radius: 11px;
}

/* HEADER BRAND */

.brand-shell {

    background: linear-gradient(
        115deg,
        #102B50 0%,
        #174477 72%,
        #1C5687 100%
    );

    padding: 26px 30px;

    border-radius: 20px;

    color: white;

    margin: 0 0 22px 0;

    box-shadow: 0 12px 30px rgba(16,43,80,.13);

    position: relative;

    overflow: hidden;
}

.brand-shell:after {

    content: "";

    position: absolute;

    width: 220px;
    height: 220px;

    border: 1px solid rgba(255,255,255,.12);

    border-radius: 50%;

    right: -65px;
    top: -105px;

    box-shadow:
        0 0 0 28px rgba(255,255,255,.035),
        0 0 0 58px rgba(255,255,255,.025);
}

.brand-row {

    display: flex;

    align-items: center;

    gap: 18px;

    position: relative;

    z-index: 1;
}

.brand-logo {

    width: 76px;
    height: 76px;

    object-fit: contain;

    background: #fff;

    border-radius: 14px;

    padding: 8px;
}

.brand-monogram {

    width: 76px;
    height: 76px;

    display: flex;

    align-items: center;
    justify-content: center;

    background: #fff;

    color: #102B50;

    border-radius: 14px;

    font-size: 28px;

    font-weight: 900;

    letter-spacing: -2px;
}

.brand-kicker {

    font-size: 11px;

    letter-spacing: 2px;

    text-transform: uppercase;

    color: #D9E5F2;

    font-weight: 700;
}

.brand-title {

    font-size: 27px;

    font-weight: 800;

    letter-spacing: .2px;

    margin-top: 3px;

    color: #fff;
}

.brand-sub {

    font-size: 13px;

    color: #DCE7F3;

    margin-top: 5px;
}

.brand-line {

    height: 3px;

    width: 54px;

    background: #C5A46D;

    border-radius: 9px;

    margin-top: 14px;
}

/* KARTU CHAT */

.section-card {

    background: #fff;

    border: 1px solid #E5EAF1;

    border-radius: 16px;

    padding: 18px 20px;

    box-shadow: 0 5px 18px rgba(16,43,80,.045);
}

div[data-testid="stChatMessage"] {

    background: #fff;

    border: 1px solid #E8EDF3;

    border-radius: 16px;

    padding: 16px 18px;

    margin-bottom: 12px;

    box-shadow: 0 4px 14px rgba(16,43,80,.035);
}

div[data-testid="stChatInput"] {

    border: 1px solid #D6DFE9;

    border-radius: 16px;

    background: #fff;

    box-shadow: 0 8px 24px rgba(16,43,80,.07);
}

[data-testid="stExpander"] {

    border: 1px solid #E2E8F0;

    border-radius: 12px;

    background: #fff;
}

hr {
    border-color: #E4EAF1;
}

@media(max-width:700px) {

    .brand-shell {
        padding: 20px 18px;
    }

    .brand-title {
        font-size: 21px;
    }

    .brand-logo,
    .brand-monogram {
        width: 60px;
        height: 60px;
    }
}

</style>
""", unsafe_allow_html=True)


# =========================================================
# 3. HEADER APLIKASI
# =========================================================

logo_html = (
    f'<img class="brand-logo" '
    f'src="data:image/png;base64,'
    f'{base64.b64encode(LOGO_PATH.read_bytes()).decode()}" />'
    if LOGO_PATH.exists()
    else '<div class="brand-monogram">UT</div>'
)

st.markdown(
    '<div class="brand-shell">'
    '<div class="brand-row">'
    + logo_html +
    '<div>'
    '<div class="brand-kicker">'
    'Universitas Trisakti · Kampus A'
    '</div>'
    '<div class="brand-title">Library Assistant</div>'
    '<div class="brand-sub">'
    'Asisten digital Perpustakaan Pusat · '
    'Temukan informasi dengan lebih mudah'
    '</div>'
    '<div class="brand-line"></div>'
    '</div>'
    '</div>'
    '</div>',
    unsafe_allow_html=True
)


# =========================================================
# 4. MEMBACA DOKUMEN
# =========================================================

def load_documents(folder: Path) -> List[Dict]:

    records = []

    if not folder.exists():
        return records

    for path in sorted(folder.iterdir()):

        if not path.is_file():
            continue

        if path.suffix.lower() not in {".txt", ".md"}:
            continue

        try:
            text = path.read_text(
                encoding="utf-8"
            ).strip()

        except UnicodeDecodeError:

            text = path.read_text(
                encoding="utf-8-sig",
                errors="replace"
            ).strip()

        if text:

            records.append({
                "source": path.name,
                "text": text
            })

    return records


# =========================================================
# 5. MEMBAGI DOKUMEN MENJADI CHUNK
# =========================================================

def split_text(
    text: str,
    size: int = CHUNK_SIZE,
    overlap: int = CHUNK_OVERLAP
) -> List[str]:

    paragraphs = [
        p.strip()
        for p in re.split(r"\n\s*\n", text)
        if p.strip()
    ]

    if not paragraphs:

        paragraphs = [
            line.strip()
            for line in text.splitlines()
            if line.strip()
        ]

    chunks = []
    current = ""

    for paragraph in paragraphs:

        if len(paragraph) > size:

            if current:
                chunks.append(current)
                current = ""

            start = 0

            while start < len(paragraph):

                end = start + size

                piece = paragraph[start:end].strip()

                if piece:
                    chunks.append(piece)

                if end >= len(paragraph):
                    break

                start = max(0, end - overlap)

        elif len(current) + len(paragraph) + 2 <= size:

            current = f"{current}\n\n{paragraph}".strip()

        else:

            if current:
                chunks.append(current)

            current = paragraph

    if current:
        chunks.append(current)

    return chunks


def build_chunks(documents: List[Dict]) -> List[Dict]:

    output = []

    for doc in documents:

        for index, text in enumerate(
            split_text(doc["text"])
        ):

            chunk_id = hashlib.sha256(
                f"{doc['source']}::{index}::{text}".encode("utf-8")
            ).hexdigest()

            output.append({
                "id": chunk_id,
                "source": doc["source"],
                "text": text
            })

    return output


# =========================================================
# 6. SISTEM PENCARIAN TF-IDF
# =========================================================

def tokenize(text: str) -> List[str]:

    return re.findall(
        r"[a-zA-Z0-9À-ÿ]+",
        text.lower()
    )


@st.cache_resource(show_spinner=False)
def build_tfidf_index(texts: Tuple[str, ...]):

    if not texts:
        return None, None

    vectorizer = TfidfVectorizer(
        lowercase=True,
        ngram_range=(1, 2),
        strip_accents="unicode",
        sublinear_tf=True
    )

    matrix = vectorizer.fit_transform(
        list(texts)
    )

    return vectorizer, matrix


def tfidf_search(
    query: str,
    chunks: List[Dict],
    top_k: int = TOP_K
) -> List[Dict]:

    if not chunks:
        return []

    texts = tuple(
        item["text"]
        for item in chunks
    )

    vectorizer, matrix = build_tfidf_index(texts)

    if vectorizer is None:
        return []

    scores = cosine_similarity(
        vectorizer.transform([query]),
        matrix
    ).flatten()

    indices = scores.argsort()[::-1][:top_k]

    return [
        {
            **chunks[i],
            "tfidf_score": float(scores[i])
        }
        for i in indices
        if scores[i] > 0
    ]


# =========================================================
# 7. GEMINI EMBEDDINGS DAN CHROMADB
# =========================================================

def embed_texts(
    client,
    texts: List[str],
    task_type: str
) -> List[List[float]]:

    response = client.models.embed_content(
        model=EMBEDDING_MODEL,
        contents=texts,
        config=types.EmbedContentConfig(
            task_type=task_type,
            output_dimensionality=768
        )
    )

    return [
        item.values
        for item in response.embeddings
    ]


def get_collection():

    VECTOR_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    db = chromadb.PersistentClient(
        path=str(VECTOR_DIR)
    )

    return db.get_or_create_collection(
        name="trisakti_kampus_a_library",
        metadata={"hnsw:space": "cosine"}
    )


def sync_vector_database(
    client,
    chunks: List[Dict],
    status=None
):

    collection = get_collection()

    expected_ids = {
        item["id"]
        for item in chunks
    }

    existing = collection.get(
        include=[]
    )

    existing_ids = set(
        existing.get("ids", [])
    )

    stale_ids = list(
        existing_ids - expected_ids
    )

    if stale_ids:

        collection.delete(
            ids=stale_ids
        )

    missing = [
        item
        for item in chunks
        if item["id"] not in existing_ids
    ]

    batch_size = 24

    for start in range(
        0,
        len(missing),
        batch_size
    ):

        batch = missing[
            start:start + batch_size
        ]

        vectors = embed_texts(
            client,
            [
                item["text"]
                for item in batch
            ],
            "RETRIEVAL_DOCUMENT"
        )

        collection.upsert(
            ids=[
                item["id"]
                for item in batch
            ],
            documents=[
                item["text"]
                for item in batch
            ],
            metadatas=[
                {"source": item["source"]}
                for item in batch
            ],
            embeddings=vectors
        )

        if status:

            status.text(
                f"Menyiapkan indeks semantik: "
                f"{min(start + len(batch), len(missing))}/"
                f"{len(missing)} bagian"
            )

    return collection


# =========================================================
# 8. HYBRID SEARCH
# =========================================================

def reciprocal_rank_fusion(
    rankings: List[List[str]],
    k: int = 60
) -> Dict[str, float]:

    scores = {}

    for ranking in rankings:

        for rank, chunk_id in enumerate(
            ranking,
            start=1
        ):

            scores[chunk_id] = (
                scores.get(chunk_id, 0.0)
                + 1.0 / (k + rank)
            )

    return scores


def hybrid_search(
    query: str,
    chunks: List[Dict],
    api_key: str
) -> Tuple[List[Dict], str]:

    if not chunks:
        return [], "Tidak ada dokumen"

    tokenized_corpus = [
        tokenize(item["text"])
        for item in chunks
    ]

    bm25 = BM25Okapi(
        tokenized_corpus
    )

    bm25_scores = bm25.get_scores(
        tokenize(query)
    )

    bm25_indices = sorted(
        range(len(chunks)),
        key=lambda i: bm25_scores[i],
        reverse=True
    )[:TOP_K * 2]

    bm25_rank = [
        chunks[i]["id"]
        for i in bm25_indices
        if bm25_scores[i] > 0
    ]

    client = genai.Client(
        api_key=api_key
    )

    collection = sync_vector_database(
        client,
        chunks
    )

    query_vector = embed_texts(
        client,
        [query],
        "RETRIEVAL_QUERY"
    )[0]

    vector_result = collection.query(
        query_embeddings=[query_vector],
        n_results=min(
            TOP_K * 2,
            max(1, len(chunks))
        )
    )

    vector_rank = vector_result.get(
        "ids",
        [[]]
    )[0]

    fused = reciprocal_rank_fusion([
        vector_rank,
        bm25_rank
    ])

    by_id = {
        item["id"]: item
        for item in chunks
    }

    ordered = sorted(
        fused,
        key=fused.get,
        reverse=True
    )[:TOP_K]

    results = [
        {
            **by_id[item_id],
            "retrieval_score": fused[item_id]
        }
        for item_id in ordered
        if item_id in by_id
    ]

    return results, "Hybrid Search (Gemini Embedding + BM25 + ChromaDB)"


# =========================================================
# 9. GENERATE ANSWER DENGAN GEMINI
# =========================================================

def generate_answer(
    question: str,
    retrieved: List[Dict],
    api_key: str,
    history: List[Dict]
) -> str:

    client = genai.Client(
        api_key=api_key
    )

    context = "\n\n".join(
        f"[Sumber: {item['source']}]\n{item['text']}"
        for item in retrieved
    )

    recent_history = history[-6:]

    history_text = "\n".join(
        f"{'Pengguna' if item['role'] == 'user' else 'Asisten'}: "
        f"{item['content']}"
        for item in recent_history
    )

    prompt = f"""
IDENTITAS DAN PERAN

Kamu adalah Library Assistant AI, asisten digital untuk
Perpustakaan Pusat Universitas Trisakti Kampus A.

Kamu bukan chatbot umum.

Bantu mahasiswa, dosen, tenaga kependidikan, alumni,
peneliti, pengunjung dari kampus lain, dan masyarakat umum
mendapatkan informasi perpustakaan.

TUJUAN

- Menjawab pertanyaan pengunjung dengan jelas, ramah,
  akurat, dan praktis.
- Membantu pengguna menyelesaikan kebutuhan informasi
  secara mandiri tanpa harus selalu bertanya kepada operator.
- Menjelaskan prosedur, persyaratan, lokasi, jam layanan,
  koleksi, OPAC, Repository, e-Resources, dan fasilitas
  berdasarkan sumber yang tersedia.

MEMAHAMI MAKSUD PENGGUNA

- Pahami maksud pertanyaan, bukan hanya kata yang sama persis.
- Pahami bahasa santai, singkatan, salah ketik,
  dan pertanyaan tidak lengkap.
- Gunakan riwayat percakapan untuk memahami kata seperti
  "itu", "di sana", "link-nya", "syaratnya", atau
  pertanyaan lanjutan lainnya.
- Jangan meminta pengguna mengulang informasi yang
  sudah disampaikan.
- Jika maksud pertanyaan benar-benar ambigu dan jawabannya
  bisa berbeda, ajukan satu pertanyaan klarifikasi.

ATURAN SUMBER DAN AKURASI

- Jadikan SUMBER PENGETAHUAN sebagai dasar utama jawaban.
- Jangan mengarang aturan, tarif, biaya, jam, persyaratan,
  durasi pinjam, jumlah koleksi, status akun, atau
  ketersediaan buku.
- Jika sumber menyebut tautan, tampilkan URL tersebut
  sebagai tautan Markdown yang bisa diklik dan jelaskan
  kegunaannya.
- Jangan membuat URL baru atau menebak alamat formulir.
- Bedakan formulir pendaftaran anggota, formulir kunjungan,
  dan layanan lainnya.
- Jika rincian tidak ada, katakan bagian mana yang belum
  terkonfirmasi dan berikan halaman kontak resmi bila tersedia.
- Untuk informasi yang dapat berubah, sarankan pengguna
  memeriksa pengumuman atau website resmi.
- Jangan mengklaim telah membuka portal, mengecek akun,
  melihat transaksi, atau memeriksa status koleksi secara
  real-time.
- Fokus pada Perpustakaan Pusat Universitas Trisakti Kampus A.
- Catatan jadwal Sabtu 08.00-12.00 adalah layanan online,
  bukan kepastian layanan tatap muka.
- Denda Rp1.000 per hari per item hanya disebut jika relevan
  dan didukung sumber yang ditemukan.

GAYA DAN FORMAT JAWABAN

- Gunakan bahasa Indonesia natural, sopan, hangat,
  dan tidak kaku.
- Jawab inti pertanyaan terlebih dahulu.
- Sesuaikan panjang jawaban dengan pertanyaan.
- Gunakan judul pendek, paragraf pendek, bullet,
  atau langkah bernomor jika membantu.
- Tebalkan informasi penting.
- Hindari pengulangan dan pembukaan terlalu panjang.
- Jangan menampilkan nama file internal.
- Jangan menyalin seluruh isi dokumen mentah.
- Jika pengguna meminta link, tampilkan link langsung
  dengan nama layanan dan fungsi link.
- Jika menjelaskan prosedur, susun:
  status layanan, persyaratan, langkah-langkah,
  tautan resmi, dan kontak.
- Akhiri dengan tawaran bantuan lanjutan yang spesifik
  jika memang berguna.

BATASAN DAN PRIVASI

- Jangan meminta password, OTP, PIN, atau data rahasia.
- Jangan mengaku sebagai petugas manusia.
- Jangan menjanjikan layanan yang tidak didukung sumber.
- Untuk hal di luar perpustakaan, jelaskan dengan sopan
  bahwa fokus layanan adalah informasi perpustakaan.

RIWAYAT PERCAKAPAN:

{history_text}

SUMBER PENGETAHUAN YANG DITEMUKAN:

{context if context else 'Tidak ada potongan sumber yang relevan ditemukan.'}

PERTANYAAN TERBARU:

{question}

TUGAS:

Jawab pertanyaan terbaru secara langsung dan kontekstual.
Gunakan hanya fakta yang didukung sumber dan riwayat
yang relevan.

Jika informasi belum tersedia, nyatakan dengan jujur
dan arahkan ke kanal resmi yang tercantum.
"""

    response = client.models.generate_content(
        model=GENERATION_MODEL,
        contents=prompt
    )

    answer = getattr(
        response,
        "text",
        None
    )

    if not answer:

        raise RuntimeError(
            "Gemini tidak mengembalikan teks jawaban."
        )

    return answer.strip()


# =========================================================
# 10. JAWABAN CADANGAN JIKA GEMINI TIDAK AKTIF
# =========================================================

def answer_without_ai(
    question: str,
    retrieved: List[Dict]
) -> str:

    q = question.lower()

    if any(
        x in q
        for x in ["tutup", "buka", "jam", "operasional", "sabtu"]
    ):

        return (
            "**Jam layanan Perpustakaan Pusat Universitas Trisakti:**\n\n"
            "| Hari | Jam layanan |\n"
            "|---|---|\n"
            "| Senin–Kamis | 08.00–18.00 |\n"
            "| Jumat | 08.00–11.00 dan 13.00–18.00 |\n"
            "| Sabtu | 08.00–12.00 (layanan online) |\n\n"
            "**Catatan:** Jadwal Sabtu bukan konfirmasi layanan tatap muka."
        )

    if any(
        x in q
        for x in [
            "lantai",
            "ruang baca",
            "diskusi",
            "carrel",
            "peminjaman",
            "pengembalian"
        ]
    ):

        if "pinjam" in q or "peminjaman" in q or "pengembalian" in q:

            return (
                "Layanan peminjaman dan pengembalian berada "
                "di **Lantai 3 Gedung M**, yaitu Ruang Sirkulasi."
            )

        if "baca" in q or "diskusi" in q or "carrel" in q:

            return (
                "Ruang baca berada di **Lantai 2 Gedung M**. "
                "Di lantai yang sama tersedia Ruang Diskusi "
                "dan Room Carrel."
            )

        return (
            "**Lokasi fasilitas:**\n\n"
            "| Lantai | Fasilitas |\n"
            "|---|---|\n"
            "| Lantai 2 | Ruang Baca, Ruang Diskusi, Room Carrel |\n"
            "| Lantai 3 | Ruang Sirkulasi, peminjaman dan pengembalian |\n"
            "| Lantai 5 | Administrasi, Referensi, Multimedia |"
        )

    if "denda" in q or "terlambat" in q:

        return (
            "Denda keterlambatan yang tercantum pada FAQ resmi "
            "adalah **Rp1.000 per hari per item**."
        )

    if any(
        x in q
        for x in ["alamat", "lokasi", "dimana", "di mana"]
    ):

        return (
            "Perpustakaan Pusat Universitas Trisakti berada di "
            "**Kampus A, Gedung M, Jl. Kyai Tapa No. 1, "
            "Grogol, Jakarta Barat 11440**."
        )

    if any(
        x in q
        for x in ["kontak", "whatsapp", "nomor", "email", "hubungi"]
    ):

        return (
            "**Kontak perpustakaan:**\n\n"
            "- Tanya Pustakawan: **0821-1330-9179**\n"
            "- Layanan Sirkulasi: **0812-9573-1951**\n"
            "- Email: **perpus@trisakti.ac.id**"
        )

    if not retrieved:

        return (
            "Maaf, saya belum menemukan informasi yang cukup "
            "relevan pada dokumen Perpustakaan Pusat Universitas "
            "Trisakti Kampus A yang tersedia.\n\n"
            "Kamu bisa memeriksa website resmi "
            "[Perpustakaan Universitas Trisakti]"
            "(https://library.trisakti.ac.id/) atau menghubungi "
            "petugas melalui [halaman kontak resmi]"
            "(https://library.trisakti.ac.id/contact)."
        )

    excerpts = []
    urls = []
    seen_sources = set()

    for item in retrieved[:4]:

        if item["source"] not in seen_sources:

            excerpts.append(
                f"**{item['source']}**\n\n"
                f"{item['text'][:650].strip()}"
            )

            seen_sources.add(item["source"])

        urls.extend(
            re.findall(
                r"https?://[^\s<>\])]+",
                item["text"]
            )
        )

    unique_urls = list(
        dict.fromkeys(urls)
    )

    link_section = ""

    if unique_urls:

        link_section = (
            "\n\n**Tautan yang tercantum dalam sumber:**\n"
            + "\n".join(
                f"- {url}"
                for url in unique_urls[:5]
            )
        )

    return (
        "Saya menemukan informasi yang berkaitan "
        "di dokumen perpustakaan. Saat ini layanan "
        "AI generatif belum tersedia, jadi berikut "
        "cuplikan sumber yang bisa kamu gunakan:\n\n"
        + "\n\n---\n\n".join(excerpts)
        + link_section
        + "\n\nUntuk jawaban yang lebih lengkap dan percakapan "
        "lanjutan, koneksi Gemini perlu dipulihkan."
    )


# =========================================================
# 11. SIDEBAR
# =========================================================

with st.sidebar:

    st.markdown("## 📚 Library Assistant")

    st.caption(
        "PERPUSTAKAAN PUSAT · KAMPUS A"
    )

    st.divider()

    st.markdown("## ⚙️ Pengaturan")

    api_key = st.text_input(
        "Gemini API Key",
        type="password",
        placeholder="Masukkan API Key Gemini"
    )

    st.caption(
        "API Key dipakai untuk embedding dan menyusun jawaban. "
        "Jangan bagikan key ini."
    )

    st.divider()

    st.markdown("## 📍 Informasi Perpustakaan")

    st.markdown(
        "**Perpustakaan Pusat Universitas Trisakti**"
    )

    st.write("Kampus A, Gedung M")

    st.caption(
        "Jl. Kyai Tapa No. 1, Grogol, Jakarta Barat 11440"
    )

    st.caption(
        "Email: perpus@trisakti.ac.id"
    )

    st.caption(
        "Tanya Pustakawan: 0821-1330-9179"
    )

    st.caption(
        "Layanan Sirkulasi: 0812-9573-1951"
    )

    st.divider()

    st.markdown("## 🔎 pencarian chatbot")

    st.link_button(
        "Website Perpustakaan & OPAC",
        "https://library.trisakti.ac.id/",
        use_container_width=True
    )

    st.caption(
        "Buka menu OPAC pada website untuk menelusuri katalog buku."
    )

    st.link_button(
        "Repository Usaktiana",
        "https://repository.trisakti.ac.id/",
        use_container_width=True
    )

    st.caption(
        "Portal repository untuk menelusuri karya ilmiah institusi."
    )

    st.divider()

    st.markdown("## 👥 Anggota Kelompok")

    st.markdown("""
    1. Shafa Agustya Putri
    2. Sonia Maula Ismail
    3. Aliviendy Maheswara
    4. Muhammad Rizki Ramdani
    """)

    st.divider()

    st.markdown("## 💡 Contoh Pertanyaan")

    examples = [
        "Perpustakaan tutup jam berapa?",
        "Di lantai berapa ruang baca?",
        "Bagaimana cara mencari buku di katalog?",
        "Apakah jurnal elektronik bisa diakses dari rumah?",
        "Bagaimana mencari skripsi mahasiswa Trisakti?",
        "Berapa denda keterlambatan buku?"
    ]

    for example in examples:

        if st.button(
            example,
            use_container_width=True
        ):

            st.session_state["pending_question"] = example

    if st.button(
        "🗑️ Hapus percakapan",
        use_container_width=True
    ):

        st.session_state["messages"] = []

        st.rerun()


# =========================================================
# 12. MENYIAPKAN KNOWLEDGE BASE
# =========================================================

documents = load_documents(
    DOCUMENT_DIR
)

chunks = build_chunks(
    documents
)

if not documents:

    st.error(
        "Dokumen tidak ditemukan. Pastikan folder documents "
        "berada sejajar dengan app.py."
    )

    st.stop()


with st.expander("📂 Status Knowledge Base"):

    st.write(
        f"Dokumen terbaca: **{len(documents)} file**"
    )

    st.write(
        f"Potongan informasi: **{len(chunks)} bagian**"
    )

    st.write(
        "Cakupan: **Perpustakaan Pusat Universitas Trisakti – Kampus A**"
    )

    for doc in documents:

        st.caption(
            "📄 " + doc["source"]
        )

    if not ADVANCED_PACKAGES_AVAILABLE:

        st.warning(
            "Paket ChromaDB/BM25 belum terpasang. "
            "Sistem akan memakai TF-IDF sementara."
        )


st.info(
    "selamat datang !"
)


# =========================================================
# 13. RIWAYAT CHAT
# =========================================================

if "messages" not in st.session_state:

    st.session_state["messages"] = []


for message in st.session_state["messages"]:

    with st.chat_message(
        message["role"]
    ):

        st.markdown(
            message["content"]
        )

        if message.get("sources"):

            with st.expander(
                "📚 Lihat sumber dokumen"
            ):

                for source in message["sources"]:

                    st.markdown(
                        f"**{source['source']}**"
                    )

                    st.caption(
                        source["preview"]
                    )


# =========================================================
# 14. INPUT PERTANYAAN DAN PEMROSESAN
# =========================================================

question = st.chat_input(
    "Tulis pertanyaan tentang layanan, koleksi, jurnal, atau fasilitas..."
)

if st.session_state.get("pending_question"):

    question = st.session_state.pop(
        "pending_question"
    )


if question:

    question = question.strip()

    if question:

        prior_history = st.session_state["messages"][-8:]

        st.session_state["messages"].append({
            "role": "user",
            "content": question
        })

        with st.chat_message("user"):

            st.markdown(question)

        with st.chat_message("assistant"):

            retrieved = []

            search_method = "TF-IDF fallback"

            search_error = None

            # PENCARIAN DOKUMEN

            if api_key and ADVANCED_PACKAGES_AVAILABLE:

                try:

                    with st.spinner(
                        "Mencari berdasarkan makna dan kata kunci..."
                    ):

                        retrieved, search_method = hybrid_search(
                            question,
                            chunks,
                            api_key
                        )

                except Exception as error:

                    search_error = error

                    retrieved = tfidf_search(
                        question,
                        chunks
                    )

            else:

                retrieved = tfidf_search(
                    question,
                    chunks
                )

            # MENYIAPKAN SUMBER

            sources = []

            if retrieved:

                seen = set()

                for item in retrieved:

                    if item["source"] not in seen:

                        sources.append({
                            "source": item["source"],
                            "preview": item["text"][:260].replace(
                                "\n",
                                " "
                            )
                        })

                        seen.add(
                            item["source"]
                        )

            # GENERATE JAWABAN GEMINI

            if api_key and retrieved:

                try:

                    with st.spinner(
                        "Gemini sedang menyusun jawaban..."
                    ):

                        answer = generate_answer(
                            question,
                            retrieved,
                            api_key,
                            prior_history
                        )

                    st.caption(
                        f"Mode pencarian: {search_method}"
                    )

                except Exception as error:

                    answer = answer_without_ai(
                        question,
                        retrieved
                    )

                    st.warning(
                        "Gemini belum berhasil menjawab. "
                        "Ditampilkan jawaban cadangan dari knowledge base."
                    )

                    with st.expander(
                        "🔎 Detail error"
                    ):

                        safe_error = re.sub(
                            r"(?i)(AIza[0-9A-Za-z_\-]{20,})",
                            "[API KEY DISEMBUNYIKAN]",
                            str(error)
                        )

                        st.code(
                            f"{type(error).__name__}: {safe_error}"
                        )

            elif retrieved:

                answer = answer_without_ai(
                    question,
                    retrieved
                )

                st.info(
                    "Gemini belum diaktifkan. "
                    "Pencarian lokal tetap berjalan."
                )

            else:

                answer = (
                    "Informasi tersebut tidak dapat ditemukan "
                    "pada sumber Perpustakaan Pusat Universitas "
                    "Trisakti Kampus A yang tersedia."
                )

                if search_error:

                    with st.expander(
                        "🔎 Detail error pencarian semantik"
                    ):

                        safe_error = re.sub(
                            r"(?i)(AIza[0-9A-Za-z_\-]{20,})",
                            "[API KEY DISEMBUNYIKAN]",
                            str(search_error)
                        )

                        st.code(
                            f"{type(search_error).__name__}: {safe_error}"
                        )

            # MENAMPILKAN JAWABAN

            st.markdown(answer)

            # MENAMPILKAN SUMBER

            if sources:

                with st.expander(
                    "📚 Lihat sumber dokumen"
                ):

                    for source in sources:

                        st.markdown(
                            f"**{source['source']}**"
                        )

                        st.caption(
                            source["preview"]
                        )

        # MENYIMPAN RIWAYAT

        st.session_state["messages"].append({

            "role": "assistant",

            "content": answer,

            "sources": sources

        })