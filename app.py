# Improved app.py
# Key changes and hardening added (see chat for summary):
# - Safer Gemini (genai) handling with defensive model selection and clearer error messages
# - Remove duplicate GEMINI_API_KEY assignment
# - Robust model loading and predict error handling
# - Safer normalization of predictions
# - Safer class_map inversion with validation
# - Only save user uploads / history when user is logged in
# - Small Streamlit UI fixes (width numbers, avoid invalid "stretch")
# - Clear comments and TODOs for any environment-specific adjustments

import os
import json
import base64
from pathlib import Path
from typing import List, Tuple

import numpy as np
from PIL import Image
import streamlit as st
import tensorflow as tf
from tensorflow.keras.applications.xception import preprocess_input

try:
    import google.generativeai as genai
    _HAS_GENAI = True
except Exception:
    genai = None
    _HAS_GENAI = False

BASE_DIR = Path(__file__).resolve().parent

from utils.auth_utils import (
    init_db, signup_user, login_user,
    update_profile_pic, get_profile_pic,
    update_user_details, save_user_upload, save_history, get_history_for_user
)

# ---------------- PAGE CONFIG ----------------
st.set_page_config(
    page_title="🐾 AI Model for Dog Breed Detection and Information Generation",
    page_icon="🐕",
    layout="centered"
)
init_db()

# ---------------- BACKGROUND + CSS ----------------
def set_bg():
    bg_path = BASE_DIR / "static" / "bg.jpg"
    if bg_path.exists():
        with open(bg_path, "rb") as f:
            data = f.read()
        b64 = base64.b64encode(data).decode()
        st.markdown(
            f"""
            <style>
            .stApp {{
                background: url("data:image/jpg;base64,{b64}") no-repeat center center fixed;
                background-size: cover;
                background-attachment: fixed;
                background-color: black;
                color: #111827 !important;
                display: flex;
                flex-direction: column;
                justify-content: center;
                min-height: 100vh;
            }}
            .card {{
                background: rgba(255, 255, 255, 0.85);
                backdrop-filter: blur(10px);
                max-width: 750px;
                padding: 2rem;
                border-radius: 1rem;
                margin: 2.5rem auto;
                box-shadow: 0 6px 24px rgba(0,0,0,0.25);
                color: #111827 !important;
            }}
            .card h1, h1, .stMarkdown h1 {{
                text-align: center;
                font-weight: 800 !important;
                margin-bottom: 1rem;
                color: #1e1b4b !important;
            }}
            .card h2, h2, .stMarkdown h2 {{
                font-weight: 700 !important;
                color: #374151 !important;
            }}
            .card h3, h3, .stMarkdown h3 {{
                font-weight: 600 !important;
                color: #374151 !important;
            }}
            .stSubheader, .stMarkdown h4 {{
                color: #374151 !important;
            }}
            .card p, .card li, .card span, label {{
                color: #111827 !important;
            }}
            .stSidebar {{
                background-color: white !important;
                padding: 1rem;
                color: #1e1b4b !important;
            }}
            .stSidebar img {{
                border-radius: 50%;
            }}
            .stSidebar button {{
                width: 100%;
                margin: 0.5rem 0;
                background-color: #6d28d9 !important;
                color: white !important;
                border: none !important;
                padding: 0.6rem;
                border-radius: 6px;
                cursor: pointer;
            }}
            .stSidebar button:hover {{ background-color: #5b21b6 !important; }}
            .stButton>button, .stForm button, .stFileUploader label {{
                background-color: #6d28d9 !important;
                border: none !important;
                padding: 0.6rem 1rem !important;
                border-radius: 8px !important;
                font-weight: 600 !important;
                transition: background 0.3s;
            }}
            .stButton>button:hover, .stForm button:hover, .stFileUploader label:hover {{
                background-color: #5b21b6 !important;
            }}
            .stFileUploader label,
            .stFileUploader label * ,
            .stFileUploader div[role="button"],
            .stFileUploader div[role="button"] * {{
                color: #ffffff !important;
                fill: #ffffff !important;
            }}
            .stTextInput>div>div>input {{
                border: 2px solid #6d28d9 !important;
                border-radius: 6px !important;
                padding: 0.5rem !important;
                background-color: #f9fafb !important;
                color: #111827 !important;
            }}
            .stTextInput>div>div>input:focus {{
                border-color: #5b21b6 !important;
                box-shadow: 0 0 0 2px rgba(109,40,217,0.3);
            }}
            .stTabs [role="tablist"] button {{
                background-color: #ede9fe !important;
                border-radius: 6px 6px 0 0 !important;
                color: #1e1b4b !important;
                font-weight: 600 !important;
            }}
            .stTabs [role="tablist"] button[aria-selected="true"] {{
                background-color: #6d28d9 !important;
                color: white !important;
            }}
            </style>
            """,
            unsafe_allow_html=True
        )

set_bg()

# ---------------- MODEL ----------------
@st.cache_resource
def load_model():
    path = BASE_DIR / "final_Xception_v4.keras"
    if not path.exists():
        st.error(f"❌ Model file not found: {path}")
        return None
    try:
        model = tf.keras.models.load_model(str(path), compile=False)
        return model
    except Exception as e:
        st.error(f"❌ Error loading model: {e}")
        return None

model = load_model()

# Load class indices safely. The file format expected is a mapping like {"breed_name": "index"}
class_map = {}
class_indices_path = BASE_DIR / "utils" / "class_indices.json"
if class_indices_path.exists():
    try:
        with open(class_indices_path) as f:
            d = json.load(f)
        # try invert mapping: value -> key
        # handle both int/string index values and possibly reversed mapping
        # if keys look like indices, invert
        keys_are_indices = all(str(k).isdigit() for k in d.keys())
        if keys_are_indices:
            # mapping index->breed
            class_map = {int(k): v for k, v in d.items()}
        else:
            # mapping breed->index (common). invert to index->breed
            class_map = {int(v): k for k, v in d.items()}
    except Exception as e:
        st.warning(f"Failed to load class indices ({e}). Predictions will use numeric labels.")


def predict_breed(img: Image.Image) -> List[Tuple[str, float]]:
    """Return top-3 predictions as (label, percent)"""
    if model is None:
        return [("Model not loaded", 0.0)]
    try:
        arr = np.array(img.convert("RGB").resize((299, 299)), dtype=np.float32)
        arr = np.expand_dims(arr, axis=0)
        arr = preprocess_input(arr)
        preds = model.predict(arr, verbose=0)[0]
        # defend against NaNs or zero-sum
        preds = np.nan_to_num(preds, copy=False)
        s = np.sum(preds)
        if s <= 0:
            # fallback: uniform
            preds = np.ones_like(preds) / len(preds)
        else:
            preds = preds / s
        top_indices = np.argsort(preds)[::-1][:3]
        results = []
        for i in top_indices:
            label = class_map.get(int(i), f"breed_{i}")
            results.append((label, float(preds[i] * 100)))
        return results
    except Exception as e:
        st.error(f"Prediction failed: {e}")
        return [("Prediction error", 0.0)]

# ---------------- GEMINI (defensive) ----------------
GEMINI_API_KEY = ""
# Prefer Streamlit secrets but fall back to environment variable
if "generative_ai" in st.secrets and "api_key" in st.secrets["generative_ai"]:
    GEMINI_API_KEY = st.secrets["generative_ai"]["api_key"]
else:
    GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY", "")

# Defensive import: genai may not be installed or the API surface may differ
_HAS_GENAI = _HAS_GENAI if '_HAS_GENAI' in globals() else (_HAS_GENAI if '_HAS_GENAI' in locals() else False)
try:
    import google.generativeai as genai  # re-import safe reference if available
    _HAS_GENAI = True
except Exception:
    genai = None
    _HAS_GENAI = _HAS_GENAI or False

# Optional OpenAI fallback
try:
    import openai  # type: ignore
    _HAS_OPENAI = True
except Exception:
    openai = None
    _HAS_OPENAI = False

# Only attempt to configure genai if the package was imported
gmodel = None
gmodel_name = None
if _HAS_GENAI and GEMINI_API_KEY:
    try:
        genai.configure(api_key=GEMINI_API_KEY)
        # list_models() may be a generator; convert to list defensively
        try:
            models = list(genai.list_models())
        except Exception:
            models = []

        # allow a forced model via secrets/env to override automatic selection
        forced_model = None
        if "generative_ai" in st.secrets and "model" in st.secrets["generative_ai"]:
            forced_model = st.secrets["generative_ai"]["model"]
        else:
            forced_model = os.environ.get("GENAI_MODEL", None)

        picked = None
        if forced_model:
            picked = forced_model
        else:
            for m in models:
                name = getattr(m, "name", None) or (m.get("name") if isinstance(m, dict) else None)
                supported = getattr(m, "available_methods", None) or getattr(m, "supported_methods", None) or (m.get("supported_methods") if isinstance(m, dict) else None)
                if supported and ("generateContent" in supported or "generate" in supported or "text" in supported or "chat" in supported):
                    picked = name
                    break
                if name and not picked:
                    picked = name

        if picked:
            gmodel_name = picked
            try:
                # Try to create a model wrapper if available in this genai install
                gmodel = genai.GenerativeModel(gmodel_name) if hasattr(genai, "GenerativeModel") else None
            except Exception:
                gmodel = None
    except Exception as e:
        gmodel = None
        st.warning("Gemini configuration failed: " + str(e))
else:
    if not _HAS_GENAI:
        st.info("google.generativeai not installed. Gemini features disabled.")


def _try_generate_with_gemini_multi(prompt: str, candidate_models: list | None = None) -> tuple:
    """Try to generate text using available genai client in a defensive way.
    Tries multiple candidate models (falls back automatically). Returns (text, model_used) or raises.
    """
    if not _HAS_GENAI or not GEMINI_API_KEY:
        raise RuntimeError("Gemini not configured")

    # build candidate models list
    cand = []
    if candidate_models:
        cand.extend(candidate_models)
    if gmodel_name:
        cand.append(gmodel_name)
    # sensible defaults if nothing provided
    for default in ["models/gemini-2.5-pro", "models/gemini-2.5-flash", "models/gemini-2.5-flash-lite-preview-06-17"]:
        if default not in cand:
            cand.append(default)

    last_exc = None
    for model_try in cand:
        try:
            # try GenerativeModel wrapper first
            if hasattr(genai, "GenerativeModel"):
                try:
                    gm = genai.GenerativeModel(model_try)
                    resp = gm.generate_content(prompt)
                    text = getattr(resp, "text", None) or str(resp)
                    return text.strip(), model_try
                except Exception as e:
                    last_exc = e
                    # inspect for quota-like message and continue to next model
                    msg = str(e)
                    if "Quota" in msg or "quota" in msg or "429" in msg:
                        # continue to next candidate model
                        continue
                    # for other errors, keep trying other models
                    continue
            # try top-level generate
            if hasattr(genai, "generate"):
                try:
                    resp = genai.generate(model=model_try, prompt=prompt)
                    text = getattr(resp, "text", None) or (resp.get("text") if isinstance(resp, dict) else str(resp))
                    return text.strip(), model_try
                except Exception as e:
                    last_exc = e
                    msg = str(e)
                    if "Quota" in msg or "quota" in msg or "429" in msg:
                        continue
                    continue
            # try chat-style
            if hasattr(genai, "chat"):
                try:
                    try:
                        chat_resp = genai.chat.completions.create(model=model_try, messages=[{"role":"user","content":prompt}])
                    except Exception:
                        chat_resp = genai.chat.create(model=model_try, messages=[{"role":"user","content":prompt}])
                    # extract text
                    if hasattr(chat_resp, "candidates"):
                        out = chat_resp.candidates[0].content[0].text
                        return out.strip(), model_try
                    if isinstance(chat_resp, dict):
                        choices = chat_resp.get("choices")
                        if choices:
                            return choices[0].get("message", {}).get("content", "").strip(), model_try
                    return str(chat_resp).strip(), model_try
                except Exception as e:
                    last_exc = e
                    msg = str(e)
                    if "Quota" in msg or "quota" in msg or "429" in msg:
                        continue
                    continue
        except Exception as outer_e:
            last_exc = outer_e
            continue

    # If we exhausted candidates
    if last_exc is not None:
        raise last_exc
    raise RuntimeError("No supported genai generate method found")


def _try_generate_with_openai(prompt: str) -> str:
    """Use OpenAI ChatCompletion as a fallback when Gemini isn't available."""
    if not _HAS_OPENAI:
        raise RuntimeError("OpenAI SDK not installed")
    OPENAI_KEY = ""
    if "openai" in st.secrets and "api_key" in st.secrets["openai"]:
        OPENAI_KEY = st.secrets["openai"]["api_key"]
    else:
        OPENAI_KEY = os.environ.get("OPENAI_API_KEY", "")
    if not OPENAI_KEY:
        raise RuntimeError("OpenAI API key not configured")
    openai.api_key = OPENAI_KEY
    # choose a model the user likely has access to; can be overridden via env/secrets
    chosen = os.environ.get("OPENAI_MODEL", st.secrets.get("openai", {}).get("model", "gpt-4o-mini"))
    resp = openai.ChatCompletion.create(
        model=chosen,
        messages=[
            {"role": "system", "content": "You are a concise assistant that returns 3 one-line facts as numbered lines."},
            {"role": "user", "content": prompt}
        ],
        max_tokens=200,
        temperature=0.2
    )
    txt = resp["choices"][0]["message"]["content"].strip()
    return txt

# ---------------- FALLBACK ----------------
FALLBACK_BREED_INFO = {
    "boxer": [
        "Originated in Germany in the late 19th century.",
        "Bred for hunting and as a working guard/dog; now a popular companion.",
        "Became popular across Europe and North America in the early 20th century."
    ],
    "labrador retriever": [
        "Developed in Newfoundland as a fisherman’s helper.",
        "Bred for retrieving game; excellent swimmers and retrievers.",
        "Gained worldwide popularity as a friendly family and service dog."
    ],
    "german shepherd": [
        "Originated in Germany as a herding dog in the late 19th century.",
        "Bred for herding and protection; widely used in police and service roles.",
        "Exported globally and standardized into modern working lines."
    ]
}


def _humanize(breed_name: str) -> str:
    return str(breed_name).replace("_", " ").replace("-", " ").title()


def _try_generate_with_gemini(prompt: str) -> str:
    """Try to generate text using available genai client in a defensive way.
    Returns generated text or raises an exception.
    """
    if not _HAS_GENAI or not GEMINI_API_KEY:
        raise RuntimeError("Gemini not configured")
    # prefer high-level wrapper if present
    if gmodel is not None:
        try:
            resp = gmodel.generate_content(prompt)
            return getattr(resp, "text", str(resp)).strip()
        except Exception as e:
            # fall through to other APIs
            raise
    # fallback: try genai.generate (older/newer interfaces vary)
    try:
        # many genai versions provide a "generate" or "chat" interface
        if hasattr(genai, "generate"):
            resp = genai.generate(model=gmodel_name, prompt=prompt)
            return getattr(resp, "text", str(resp)).strip()
        if hasattr(genai, "chat"):
            # some versions: genai.chat.completions.create
            chat_resp = genai.chat.completions.create(model=gmodel_name, messages=[{"role":"user","content":prompt}])
            # try a few common locations for text
            if hasattr(chat_resp, "candidates"):
                return chat_resp.candidates[0].content[0].text.strip()
            # dict-style
            if isinstance(chat_resp, dict):
                # navigate predicted structure
                choices = chat_resp.get("choices")
                if choices:
                    return choices[0].get("message", {}).get("content", "").strip()
            return str(chat_resp)
    except Exception as e:
        raise
    raise RuntimeError("No supported genai generate method found")


def breed_info_lines(breed, prefer_api: bool = False):
    name = str(breed).strip().lower()
    display = _humanize(name)
    # If user explicitly wants API and gemini available, try, otherwise fallback local
    if prefer_api and _HAS_GENAI and GEMINI_API_KEY:
        try:
            prompt = (
                f"For the dog breed {breed}, give me 3 short one-line facts: "
                f"1. Ancestry, 2. Purpose, 3. Migration. Keep them concise."
            )
            try:
                text, used_model = _try_generate_with_gemini_multi(prompt, candidate_models=None)
            except TypeError:
                # older genai helper present; fall back to single-return call
                try:
                    text = _try_generate_with_gemini(prompt)
                    used_model = gmodel_name or (st.secrets.get("generative_ai", {}).get("model") if "generative_ai" in st.secrets else None)
                except Exception as _e:
                    raise _e
            lines = [l.strip("-• ") for l in text.split("\n") if l.strip()]
            if lines:
                if "gemini_error" in st.session_state:
                    del st.session_state["gemini_error"]
                return lines[:3], "Gemini"
        except Exception as e:
            st.session_state["gemini_error"] = str(e)
            # fallthrough to fallback/local data
    # Local fallback
    if name in FALLBACK_BREED_INFO:
        return FALLBACK_BREED_INFO[name], "Local"
    return [
        f"Local data not available for {display}.",
        "Purpose: Not available locally.",
        "Migration: Not available locally."
    ], "Local"

# ---------------- SESSION ----------------
if "user" not in st.session_state: st.session_state.user = None
if "page" not in st.session_state: st.session_state.page = "auth"

# ---------------- SIDEBAR ----------------
def sidebar():
    if not st.session_state.user:
        return
    pic_path = get_profile_pic(st.session_state.user["username"])
    if pic_path and Path(pic_path).exists():
        st.sidebar.image(pic_path, width=100)
    else:
        st.sidebar.image("static/dog.jpg", width=100)
    st.sidebar.write(f"{st.session_state.user['full_name']}")
    st.sidebar.write(f"@{st.session_state.user['username']}")
    st.sidebar.markdown("---")
    if st.sidebar.button("Detector"): st.session_state.page = "detector"
    if st.sidebar.button("Profile"): st.session_state.page = "profile"
    if st.sidebar.button("Edit Profile"): st.session_state.page = "edit"
    if st.sidebar.button("History"): st.session_state.page = "history"
    if st.sidebar.button("Logout"):
        st.session_state.user = None
        st.session_state.page = "auth"

# ---------------- AUTH ----------------
def auth_ui():
    st.markdown("<h1 style='text-align:center;color:#1e1b4b'>🐾 AI Model for Dog Breed Detection and Information Generation</h1>", unsafe_allow_html=True)
    st.subheader("🔐 Login / Create Account")
    tabs = st.tabs(["Login","Signup"])
    with tabs[0]:
        u = st.text_input("Username")
        p = st.text_input("Password", type="password")
        if st.button("Login"):
            user = login_user(u.strip(), p.strip())
            if user:
                st.session_state.user = user
                st.session_state.page = "detector"
                st.rerun()
            else:
                st.error("Invalid username or password.")
    with tabs[1]:
        with st.form("signup_form"):
            name = st.text_input("Full Name")
            email = st.text_input("Email")
            un = st.text_input("Choose Username")
            pw = st.text_input("Password", type="password")
            cp = st.text_input("Confirm Password", type="password")
            pic = st.file_uploader("Profile Picture (optional)", type=["jpg","jpeg","png"])
            s = st.form_submit_button("Signup")
            if s:
                if not (name and email and un and pw and cp):
                    st.error("Please fill all fields.")
                elif pw != cp:
                    st.error("Passwords do not match.")
                else:
                    pth = None
                    if pic:
                        (BASE_DIR / "data" / "user_images").mkdir(parents=True, exist_ok=True)
                        pth = BASE_DIR / "data" / "user_images" / f"{un}{Path(pic.name).suffix}"
                        with open(pth,"wb") as f: f.write(pic.getbuffer())
                    if signup_user(name,email,un,pw,str(pth) if pth else None):
                        st.success("Signup successful — please login.")
                    else:
                        st.error("Username or email already exists.")

# ---------------- DETECTOR ----------------
def detector_ui():
    st.markdown("<h1 style='text-align:center;color:#1e1b4b'>🐾 AI Model for Dog Breed Detection and Information Generation</h1>", unsafe_allow_html=True)
    st.subheader("📸 Upload image(s) for detection")
    files = st.file_uploader("Choose dog photos (JPG/PNG)", type=["jpg","jpeg","png"], accept_multiple_files=True, key="upload")
    if files:
        for f in files:
            try:
                image = Image.open(f)
            except Exception as e:
                st.error(f"Failed to open image {f.name}: {e}")
                continue
            st.image(image, caption=f.name, width=400)
            with st.spinner("Analyzing..."):
                preds = predict_breed(image)
            top = preds[0]
            st.markdown(f"### 🏆 Top Prediction: {top[0].replace('_',' ')} — {top[1]:.2f}%")
            st.markdown("📊 Top 3 Predictions:")
            for b, p in preds: st.write(f"- {b.replace('_',' ')} — {p:.2f}%")
            store_key = f"breed_info_{top[0]}"
            if store_key in st.session_state:
                info_lines, info_source = st.session_state[store_key]
            else:
                info_lines, info_source = breed_info_lines(top[0], prefer_api=True)

            st.markdown(
                f"""
                <div style="
                    background: white;
                    padding: 1.5rem;
                    border-radius: 1rem;
                    margin: 1.5rem 0;
                    box-shadow: 0 4px 16px rgba(0,0,0,0.15);
                ">
                    <h2 style="color:#1e1b4b; text-align:center; font-weight:800;">
                        🐶 Breed Info: {top[0].replace('_',' ').title()}
                    </h2>
                    <p style="font-size:0.9rem;color:#6b7280; text-align:center;">Source: <b>{info_source}</b></p>
                    <p><b>Ancestry:</b> {info_lines[0]}</p>
                    <p><b>Purpose:</b> {info_lines[1]}</p>
                    <p><b>Migration:</b> {info_lines[2]}</p>
                </div>
                """,
                unsafe_allow_html=True
            )
            # Regenerate only if gemini configured
            if _HAS_GENAI and GEMINI_API_KEY and st.button(f"Regenerate (Gemini) — {top[0].replace('',' ').title()}"):
                new_lines, new_source = breed_info_lines(top[0], prefer_api=True)
                st.session_state[store_key] = (new_lines, new_source)
                info_lines, info_source = new_lines, new_source
            if st.session_state.get("gemini_error"):
                st.warning("Gemini generation failed: " + str(st.session_state.get("gemini_error")))
            # Only try to save user uploads/history if a user is logged in
            try:
                if st.session_state.user:
                    path = save_user_upload(st.session_state.user["username"], f)
                    save_history(st.session_state.user["username"], path, preds, top[0])
            except Exception:
                # don't break the UI for storage issues
                pass

# ---------------- PROFILE ----------------
def profile_ui():
    u = st.session_state.user
    st.markdown("<h1 style='text-align:center;color:#1e1b4b'>🐾 AI Model for Dog Breed Detection and Information Generation</h1>", unsafe_allow_html=True)
    st.subheader("👤 Profile Information")
    pic = get_profile_pic(u["username"])
    if pic and Path(pic).exists(): st.image(pic, width=150)
    else: st.image("static/dog.jpg", width=150)
    st.write(f"*Name:* {u['full_name']}")
    st.write(f"*Email:* {u['email']}")
    st.write(f"*Username:* @{u['username']}")

# ---------------- EDIT ----------------
def edit_ui():
    u = st.session_state.user
    st.markdown("<h1 style='text-align:center;color:#1e1b4b'>🐾 AI Model for Dog Breed Detection and Information Generation</h1>", unsafe_allow_html=True)
    st.subheader("✏ Edit Profile")
    up = st.file_uploader("Update profile picture", type=["jpg","jpeg","png"])
    name = st.text_input("Full Name", value=u["full_name"])
    email = st.text_input("Email", value=u["email"])
    if st.button("Save Changes"):
        if up:
            (BASE_DIR / "data" / "user_images").mkdir(parents=True, exist_ok=True)
            pth = BASE_DIR / "data" / "user_images" / f"{u['username']}{Path(up.name).suffix}"
            with open(pth,"wb") as f: f.write(up.getbuffer())
            update_profile_pic(u['username'], str(pth))
        update_user_details(u["username"], name, email)
        st.success("Profile updated!")

# ---------------- HISTORY ----------------
def history_ui():
    st.markdown("<h1 style='text-align:center;color:#1e1b4b'>🐾 Detection History</h1>", unsafe_allow_html=True)
    st.subheader("🕘 Your Previous Uploads")
    history = get_history_for_user(st.session_state.user["username"])
    if not history:
        st.info("No history found.")
        return
    for entry in history:
        st.image(entry["image_path"], width=300)
        st.write(f"*Top Breed:* {entry['top_breed']}")
        st.write("*Predictions:*")
        for b, p in entry["predictions"]:
            try: p_val = float(p)
            except: p_val = 0.0
            st.write(f"- {b} — {p_val:.2f}%")
        st.write(f"Uploaded at: {entry['created_at']}")
        st.markdown("---")

# ---------------- RENDER ----------------
if not st.session_state.user:
    auth_ui()
else:
    sidebar()
    page = st.session_state.page
    if page == "detector": detector_ui()
    elif page == "profile": profile_ui()
    elif page == "edit": edit_ui()
    elif page == "history": history_ui()

# End of improved app.py