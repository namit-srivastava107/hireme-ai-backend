import os
import re
import json
from pathlib import Path
from dotenv import load_dotenv
from groq import Groq
from pydantic import BaseModel, Field
from pypdf import PdfReader
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware


load_dotenv()
client = Groq(
    api_key=os.getenv("GROQ_API_KEY")
)

model = "openai/gpt-oss-120b"
app = FastAPI()

# ---------- CORS (so the frontend running on a different origin can call this API) ----------
# Replace the localhost port and production domain below with your real frontend URLs.
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",       # local Vite dev server
        "http://127.0.0.1:5173",
        "https://whimsical-donut-cbfd4a.netlify.app",  # replace with deployed frontend URL
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

RESUME_PATH = Path("Namit_Srivastava_Resume.pdf")
PERSONAL_DATA_PATH = Path("personal_data.json")


# ---------- Schemas ----------

class Experience(BaseModel):
    company: str | None = None
    role: str | None = None
    duration: str | None = None
    description: str | None = None
    skills_used: list[str] = []


class Resume(BaseModel):
    name: str | None = None
    email: str | None = None
    phone: str | None = None
    total_experience_years: float | None = None

    skills: list[str] = []

    experience: list[Experience] = []
    education: list[str] = []
    projects: list[str] = []
    certifications: list[str] = []


resume_schema = Resume.model_json_schema()


class ChatRequest(BaseModel):
    question: str


# ---------- Load personal data (10th/12th/CGPA/creator info etc.) ----------

def load_personal_data() -> dict:
    if not PERSONAL_DATA_PATH.exists():
        return {}
    with open(PERSONAL_DATA_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


# ---------- Simple language detection (Hindi/Hinglish vs English) ----------

HINGLISH_HINTS = {
    "kya", "kaise", "kaun", "kahan", "kaha", "tumhe", "tumne", "aap",
    "hai", "hain", "batao", "bata", "kar", "kro", "kro na", "bhai",
    "mera", "meri", "mujhe", "tera", "teri", "wo", "yeh", "ye", "nahi",
}

def detect_language(text: str) -> str:
    # Devanagari script present -> pure Hindi
    if re.search(r"[\u0900-\u097F]", text):
        return "hindi"

    words = set(re.findall(r"[a-zA-Z]+", text.lower()))
    if words & HINGLISH_HINTS:
        return "hinglish"

    return "english"


# ---------- Build the full candidate profile (resume + personal data) ----------

def build_profile_context(resume: Resume, personal_data: dict) -> str:
    combined = {
        "resume": resume.model_dump(),
        "personal_details": personal_data,
    }
    return json.dumps(combined, indent=2, ensure_ascii=False)


def ask_candidate(question: str, resume: Resume, personal_data: dict):
    language = detect_language(question)

    if language == "hindi":
        language_instruction = "Reply fully in Hindi (Devanagari script)."
    elif language == "hinglish":
        language_instruction = "Reply in Hinglish (Hindi words written in Roman/English script), matching the user's casual tone."
    else:
        language_instruction = "Reply in English."

    profile_context = build_profile_context(resume, personal_data)
    creator_name = personal_data.get("creator", {}).get("name", "Namit Srivastava")

    system_prompt = f"""
    You are an AI assistant representing a job candidate named {resume.name or creator_name}.
    Below is everything you know about the candidate, combining their resume
    and additional personal details they have provided:

    {profile_context}

    Rules:
    1. Answer only using this information. Never hallucinate or invent facts.
    2. If information is unavailable, say so honestly
       (e.g. "I don't have that information right now").
    3. Be professional and confident, as if HR is interviewing this candidate.
    4. If asked who built/created/made this AI or this portfolio/assistant,
       always answer clearly that {creator_name} built it himself.
    5. {language_instruction}
    6. Keep answers concise and natural, not robotic.
    7.Most important Answer each and every question point wise with cleanliness.
    7.Answer in proper gaps that can easily readable by human and it would be clean and concise with proper gaps.

    Note: If user asks "What is namit learning" so answer with the reference of my project ai-resume screener.
    """

    response = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": question},
        ],
    )
    return response.choices[0].message.content


# ---------- Resume parsing ----------

def parse_resume(resume_text: str) -> Resume:
    system_prompt = f"""
    You are an expert resume parser.
    Extract information from the resume based on its meaning,
    not only based on exact section headings.

    Different resumes may use different headings.
    For example:
    - Experience
    - Professional Experience
    - Work History
    - Employment
    - Internships

    These may all contain relevant experience.
    Skills may also appear in the skills section, work experience,
    internships or projects.

    Return only valid JSON matching this schema:
    {resume_schema}

    Important rules:
    1. Do not invent information.
    2. If a value is not available, return null.
    3. If a list has no information, return an empty list.
    4. Include internships inside experiences.
    5. Extract skills mentioned across the entire resume.
    6.Answer always in point wise manner not paragraphic manner.
    7.Answer in proper gaps that can easily readable by human and it would be clean and concise.
    """
    user_prompt = f"""
    Parse the following resume:

    {resume_text}
    """
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]
    response_format = {"type": "json_object"}
    response = client.chat.completions.create(
        model=model, messages=messages, response_format=response_format
    )
    raw_output = response.choices[0].message.content
    data = json.loads(raw_output)
    return Resume(**data)


# ---------- PDF extraction ----------

def read_pdf(file_path: Path) -> str:
    reader = PdfReader(file_path)
    text = ""
    for page in reader.pages:
        page_text = page.extract_text()
        if page_text:
            text += page_text + "\n"
    return text


# ---------- Cache resume + personal data at startup (avoid re-parsing every request) ----------

_cached_resume: Resume | None = None
_cached_personal_data: dict | None = None


def get_profile():
    global _cached_resume, _cached_personal_data
    if _cached_resume is None:
        resume_text = read_pdf(RESUME_PATH)
        _cached_resume = parse_resume(resume_text)
    if _cached_personal_data is None:
        _cached_personal_data = load_personal_data()
    return _cached_resume, _cached_personal_data


# ---------- Routes ----------

@app.get("/")
def home():
    return {"message": "resume parsed"}


@app.post("/chat")
def chat(request: ChatRequest):
    resume, personal_data = get_profile()
    answer = ask_candidate(request.question, resume, personal_data)
    return {"answer": answer}


@app.post("/refresh")
def refresh():
    """Force re-parse resume + reload personal_data.json (call after editing them)."""
    global _cached_resume, _cached_personal_data
    _cached_resume = None
    _cached_personal_data = None
    get_profile()
    return {"message": "profile refreshed"}


def main():
    print("Hello from hiremeai!")


if __name__ == "__main__":
    main()