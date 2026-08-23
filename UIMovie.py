from dotenv import load_dotenv
load_dotenv()

import streamlit as st
from langchain_mistralai import ChatMistralAI
from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel
from typing import List, Optional
from langchain_core.output_parsers import PydanticOutputParser

# ---------------- Page config ----------------
st.set_page_config(page_title="Movie Info Extractor", page_icon="🎬", layout="centered")

# ---------------- Model & schema (unchanged) ----------------
@st.cache_resource
def get_model():
    return ChatMistralAI(model="mistral-small-2506")

model = get_model()


class Movie(BaseModel):
    title: str
    release_year: Optional[int]
    genre: List[str]
    director: Optional[str]
    cast: List[str]
    rating: Optional[float]
    summary: str


parser = PydanticOutputParser(pydantic_object=Movie)

prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            """
Extract movie information from the paragraph
     {format_instructions}
""",
        ),
        ("human", "{paragraph}"),
    ]
)

# ---------------- Global CSS ----------------
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Poppins:wght@400;500;600;700&display=swap');

    html, body, [class*="css"] {
        font-family: 'Poppins', sans-serif;
    }

    .stApp {
        background: radial-gradient(circle at top left, #1e1b30 0%, #0f0c1d 55%, #0a0814 100%);
    }

    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    header {visibility: hidden;}

    .hero {
        text-align: center;
        padding: 1.6rem 1rem 1.4rem 1rem;
        margin-bottom: 1.4rem;
        border-radius: 20px;
        background: linear-gradient(135deg, rgba(124,58,237,0.25), rgba(15,12,29,0.1));
        border: 1px solid rgba(255,255,255,0.08);
    }
    .hero h1 {
        font-size: 2rem;
        font-weight: 700;
        margin: 0;
        background: linear-gradient(90deg, #a78bfa, #f472b6, #facc15);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
    }
    .hero p {
        color: #b8b5c9;
        margin-top: 0.4rem;
        font-size: 0.95rem;
    }

    div[data-testid="stTextArea"] textarea {
        border-radius: 14px !important;
        background: rgba(255,255,255,0.03) !important;
        border: 1px solid rgba(255,255,255,0.1) !important;
        color: #eee !important;
    }

    .stButton button {
        border-radius: 12px;
        font-weight: 600;
        border: none;
        background: linear-gradient(135deg, #7c3aed, #ec4899);
        color: white;
        width: 100%;
        padding: 0.6rem 0;
        transition: transform 0.15s ease;
    }
    .stButton button:hover {
        transform: translateY(-2px);
        box-shadow: 0 6px 18px rgba(124,58,237,0.4);
    }

    .movie-card {
        border-radius: 18px;
        padding: 1.4rem 1.6rem;
        margin-top: 1.4rem;
        background: rgba(255,255,255,0.04);
        border: 1px solid rgba(255,255,255,0.08);
    }
    .movie-title {
        font-size: 1.5rem;
        font-weight: 700;
        color: #fff;
        margin-bottom: 0.2rem;
    }
    .movie-year {
        color: #a78bfa;
        font-weight: 600;
        margin-bottom: 0.8rem;
    }
    .movie-label {
        color: #b8b5c9;
        font-size: 0.8rem;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        margin-top: 0.9rem;
        margin-bottom: 0.3rem;
    }
    .tag {
        display: inline-block;
        padding: 0.25rem 0.7rem;
        margin: 0.15rem 0.3rem 0.15rem 0;
        border-radius: 999px;
        background: rgba(124,58,237,0.25);
        color: #d8c9ff;
        font-size: 0.8rem;
        font-weight: 500;
    }
    .rating-badge {
        display: inline-flex;
        align-items: center;
        gap: 0.3rem;
        padding: 0.3rem 0.8rem;
        border-radius: 999px;
        background: rgba(250,204,21,0.15);
        color: #facc15;
        font-weight: 700;
        font-size: 0.95rem;
    }
    .summary-text {
        color: #e5e2f0;
        line-height: 1.6;
        font-size: 0.95rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# ---------------- Hero header ----------------
st.markdown(
    """
    <div class="hero">
        <h1>🎬 Movie Info Extractor</h1>
        <p>Paste a paragraph about a movie and get structured details instantly</p>
    </div>
    """,
    unsafe_allow_html=True,
)

# ---------------- Input ----------------
para = st.text_area(
    "Give your paragraph",
    placeholder="e.g. Inception is a 2010 sci-fi thriller directed by Christopher Nolan, starring Leonardo DiCaprio and Elliot Page...",
    height=160,
    label_visibility="collapsed",
)

extract_clicked = st.button("✨ Extract Movie Info")

# ---------------- Extraction (same logic as original) ----------------
if extract_clicked:
    if not para.strip():
        st.warning("Please enter a paragraph first.")
    else:
        with st.spinner("Extracting movie details..."):
            final_prompt = prompt.invoke(
                {
                    "paragraph": para,
                    "format_instructions": parser.get_format_instructions(),
                }
            )
            response = model.invoke(final_prompt)
            movie_data = parser.parse(response.content)

        # ---------------- Display result as a styled card ----------------
        genre_tags = "".join(f'<span class="tag">{g}</span>' for g in movie_data.genre)
        cast_tags = "".join(f'<span class="tag">{c}</span>' for c in movie_data.cast)

        rating_html = (
            f'<span class="rating-badge">⭐ {movie_data.rating}</span>'
            if movie_data.rating is not None
            else '<span class="rating-badge">⭐ N/A</span>'
        )

        # 

        with st.expander("🔍 Raw parsed object"):
            st.write(movie_data)