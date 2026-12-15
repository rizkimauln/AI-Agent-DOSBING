import html
import streamlit as st
from core.retriever import KnowledgeRetriever
from core.agent import DosbingAgent

st.set_page_config(
    page_title="Asisten Tugas Akhir",
    layout="centered",
    initial_sidebar_state="collapsed",
)

st.markdown(
    """
    <style>
        header, footer, #MainMenu, [data-testid="stSidebar"], [data-testid="collapsedControl"] {
            display: none !important;
        }
        .block-container {
            max-width: 780px;
            padding-top: 2rem;
            padding-bottom: 5rem;
        }
        @keyframes typing-bounce {
            0%, 80%, 100% { transform: translateY(0); opacity: 0.4; }
            40% { transform: translateY(-5px); opacity: 1; }
        }
    </style>
    """,
    unsafe_allow_html=True,
)


def render_user_message(text: str):
    """Menampilkan bubble pesan pengguna di sisi kanan layar."""
    safe_text = html.escape(text).replace("\n", "<br>")
    st.markdown(
        f"""
        <div style="display:flex; justify-content:flex-end; margin:1rem 0;">
            <div style="background-color:#262730; color:#f9fafb; padding:0.7rem 1rem;
                        border-radius:14px 14px 4px 14px; max-width:75%; width:fit-content;
                        line-height:1.5; word-wrap:break-word;">
                {safe_text}
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


@st.cache_resource(show_spinner="Memuat model dan basis pengetahuan...")
def init_retriever():
    return KnowledgeRetriever()


# Inisialisasi modul pencarian (cache global) dan agen (per sesi)
retriever = init_retriever()
if "agent" not in st.session_state:
    st.session_state.agent = DosbingAgent(retriever)
if "messages" not in st.session_state:
    st.session_state.messages = []

# Headline sambutan
if not st.session_state.messages:
    st.markdown(
        """
        <div style="text-align:center; margin-top:18vh; margin-bottom:2rem;">
            <h2 style="margin-bottom:0.35rem; font-weight:600; font-size:1.6rem;">AI Agent Tugas Akhir</h2>
            <p style="color:#9ca3af; font-size:0.95rem; margin:0;">Rekomendasi dosen pembimbing dan panduan Seminar Proposal.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

# Riwayat chat
for msg in st.session_state.messages:
    if msg["role"] == "user":
        render_user_message(msg["content"])
    else:
        st.markdown(msg["content"])

# Input pengguna
prompt = st.chat_input("Tulis topik Tugas Akhir atau pertanyaan Sempro...")

if prompt:
    st.session_state.messages.append({"role": "user", "content": prompt})
    render_user_message(prompt)

    loading_placeholder = st.empty()
    loading_placeholder.markdown(
        """
        <div style="display:inline-flex; align-items:center; gap:5px; padding:0.6rem 0.9rem;
                    background-color:#1a1c24; border:1px solid #2e303e; border-radius:14px; margin:0.5rem 0;">
            <span style="width:7px; height:7px; background-color:#9ca3af; border-radius:50%; animation:typing-bounce 1.2s infinite ease-in-out 0s;"></span>
            <span style="width:7px; height:7px; background-color:#9ca3af; border-radius:50%; animation:typing-bounce 1.2s infinite ease-in-out 0.2s;"></span>
            <span style="width:7px; height:7px; background-color:#9ca3af; border-radius:50%; animation:typing-bounce 1.2s infinite ease-in-out 0.4s;"></span>
        </div>
        """,
        unsafe_allow_html=True,
    )

    try:
        jawaban, _ = st.session_state.agent.tanya(prompt)
    except Exception as e:
        jawaban = f"Terjadi kendala saat memproses permintaan: `{e}`"

    loading_placeholder.empty()
    st.markdown(jawaban)
    st.session_state.messages.append({"role": "assistant", "content": jawaban})