# Meeting & Debate Intelligence Platform

A full-stack intelligence platform that transcribes, diarizes, analyzes, and summarizes meetings and debates with speaker attribution, synchronized timeline playback, and AI-generated insights. Transcription and speaker detection run locally; summaries, emails, and chat use the Google Gemini API.

---

## Features

- **🎙️ Speech Transcription**: Fast local speech-to-text using `faster-whisper` (CTranslate2), with automatic GPU use and a faster model for long recordings.
- **🌍 100 Languages**: English, Hindi, Marathi, Gujarati, Bengali, Tamil, Telugu and more. A larger Whisper model is used automatically for non-English audio.
- **👥 Speaker Diarization**: Multi-speaker identification and interval tracking using `pyannote.audio 3.1`. Falls back to a single-speaker transcript if diarization is unavailable, and speakers can be re-detected on demand.
- **⏱️ Synchronized Timeline**: Interactive playback bar that syncs audio with the transcript and highlights active speakers.
- **📊 Speaker Analytics**: Automatic talk-time percentage, turn count, average turn length, and interruption detection.
- **❓ Unclear Speech Flagging**: Low-confidence segments are marked "Unclear".
- **🧠 AI Summarization**: Executive overview, key takeaways, action items with owners, and structured debate claims via Google Gemini API. Summaries can be regenerated or translated into another language.
- **📧 Meeting → Email**: Draft a follow-up email from the meeting with a chosen tone and length, and send it via SMTP.
- **💬 Chat with the Meeting**: Ask questions about the transcript and get answers with citations.
- **✏️ Editable Transcripts**: Rename speakers and edit transcript segments directly in the browser; updates propagate everywhere instantly.
- **🔐 User Accounts**: Sign-up and login with email OTP verification, password reset, and sessions. Each user only sees their own conversations.
- **⏹️ Job Control**: Live processing progress and cancellation.
- **💾 Multi-Format Export**: Export conversations as formatted text (`.txt`) or complete structured data (`.json`).

---

## Tech Stack

- **Frontend**: Next.js 16 (App Router), React 19, TypeScript, Vitest
- **Backend**: FastAPI, Uvicorn, Python 3.11
- **AI / ML**: `faster-whisper`, `pyannote.audio`, `torch`, `google-generativeai` (Gemini)
- **Database**: MySQL 8 (`aiomysql`), tables are created automatically on startup
- **Email**: SMTP (OTP, welcome, and meeting emails)
- **Audio**: bundled ffmpeg via `imageio-ffmpeg`

**Supported upload formats:** `wav`, `mp3`, `m4a`, `webm`, `ogg`, `mp4` (audio is extracted). Default max upload: 100 MB.

---

## Prerequisites

- Python 3.11
- Node.js 18+ and npm
- MySQL 8
- Hugging Face **Read** token, with terms accepted for:
  - https://hf.co/pyannote/speaker-diarization-3.1
  - https://hf.co/pyannote/segmentation-3.0
- Google AI Studio API key (Gemini)
- SMTP credentials (a Gmail App Password works)
- Optional: NVIDIA GPU with CUDA for faster processing

---

## Quickstart Guide

### 1. Database Setup

In the MySQL shell:

```sql
CREATE USER 'meeting'@'localhost' IDENTIFIED BY 'choose-a-password';
CREATE DATABASE meeting_intel CHARACTER SET utf8mb4 COLLATE utf8mb4_unicode_ci;
GRANT ALL PRIVILEGES ON meeting_intel.* TO 'meeting'@'localhost';
```

### 2. Backend Setup

```bash
cd backend

# Create & activate a Python 3.11 virtual environment
uv venv .venv --python 3.11
# Or: python -m venv .venv

# Linux / macOS activation:
source .venv/bin/activate
# Windows activation:
.\.venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Create your config file
cp .env.example .env        # Windows: copy .env.example .env
```

Edit the `.env` file in the `backend/` directory:
```env
HUGGINGFACE_TOKEN=your_huggingface_token_here
GOOGLE_API_KEY=your_google_ai_studio_key_here
AUDIO_STORAGE_PATH=./audio_files
MAX_UPLOAD_BYTES=104857600
LOW_CONFIDENCE_THRESHOLD=0.5
WHISPER_MODEL_SIZE=small
ALLOWED_ORIGINS=http://localhost:3000,http://127.0.0.1:3000

# MySQL
MYSQL_HOST=127.0.0.1
MYSQL_PORT=3306
MYSQL_USER=meeting
MYSQL_PASSWORD=choose-a-password
MYSQL_DATABASE=meeting_intel

# Email (OTP + welcome emails)
SMTP_HOST=smtp.gmail.com
SMTP_PORT=587
SMTP_SECURITY=starttls
SMTP_USERNAME=you@gmail.com
SMTP_PASSWORD=your-app-password
SMTP_FROM=you@gmail.com

# Login: generate with  python -c "import secrets;print(secrets.token_hex(32))"
AUTH_SECRET_KEY=your_long_random_secret
```

> **No SMTP yet?** For local development only, set `AUTH_DEV_LOG_OTP=true` to print OTP codes in the backend console. Never enable this in production.

> **Windows + NVIDIA GPU:** pip installs a CPU-only PyTorch. For GPU support:
> ```bash
> pip uninstall -y torch torchaudio
> pip install torch==2.5.1 torchaudio==2.5.1 --index-url https://download.pytorch.org/whl/cu121
> ```

Start the backend server:
```bash
uvicorn app.main:app --reload --port 8000
```
- API Health Check: `http://localhost:8000/health`
- Swagger Documentation: `http://localhost:8000/docs`

The first start downloads the AI models, which can take a few minutes.

---

### 3. Frontend Setup

```bash
cd frontend

# Install Node dependencies
npm install

# Start the development server
npm run dev
```

Open [http://localhost:3000](http://localhost:3000) in your browser.

If the backend is not at `http://localhost:8000`, create `frontend/.env.local`:
```env
NEXT_PUBLIC_API_URL=http://localhost:8000
```

---

## Useful Settings

| Variable | Default | Purpose |
|---|---|---|
| `WHISPER_MODEL_SIZE` | `small` | Use `base` or `tiny` on CPU-only machines |
| `WHISPER_MODEL_SIZE_NON_ENGLISH` | `medium` | Model for Hindi, Marathi, Gujarati, etc. |
| `GEMINI_MODEL` | `gemini-2.5-flash` | Model for summaries, email, and chat |
| `SUMMARY_LANGUAGE` | `auto` | Same as the meeting, or a code like `en` / `hi` |
| `DIARIZATION_FALLBACK` | `true` | Keep a single-speaker transcript if diarization fails |
| `PARALLEL_STEPS` | `auto` | Set `false` if you hit CUDA out-of-memory |
| `OTP_TTL_SECONDS` | `30` | How long each OTP is valid |
| `SESSION_TTL_HOURS` | `168` | Login session length (7 days) |

See `backend/.env.example` for every option.

---

## Running Tests

```bash
# Backend
cd backend
pytest

# Frontend
cd frontend
npm test
npm run typecheck
```

MySQL integration tests need a running MySQL server configured in `backend/.env`.

---

## Project Structure

```
Meeting-intelligence-platform-main/
├── backend/
│   ├── app/
│   │   ├── lib/              # Core logic (analytics, merger, validation, languages, mailer, security)
│   │   ├── routers/          # FastAPI endpoints (auth, conversations, assistant, audio, meta)
│   │   ├── services/         # Whisper, Pyannote, and Gemini service adapters
│   │   ├── config.py         # Application settings
│   │   ├── database.py       # MySQL connection & schema initialization
│   │   ├── models.py         # Data models
│   │   ├── main.py           # FastAPI entrypoint
│   │   └── pipeline.py       # Orchestration pipeline
│   ├── tests/                # Unit and integration test suites
│   ├── requirements.txt      # Python dependencies
│   └── .env.example          # Backend environment template
├── frontend/
│   ├── app/                  # Next.js App Router (UI, auth screens, styles)
│   ├── lib/                  # API client, browser recording & audio sync utilities
│   └── package.json          # Frontend dependencies
├── specs/                    # Project specifications and architecture contracts
├── docs/                     # Spec Kit step-by-step guide
└── README.md
```

---

## Troubleshooting

- **"Cannot use MySQL" on startup**: make sure MySQL is running and the `MYSQL_*` values in `backend/.env` are correct.
- **Everything is one speaker**: check that your Hugging Face token is a Read token and that you accepted both pyannote model terms.
- **Slow on CPU**: set `WHISPER_MODEL_SIZE=base`.
- **Weak Hindi/Marathi/Gujarati accuracy**: set `WHISPER_MODEL_SIZE_NON_ENGLISH=large-v3-turbo`.
- **No OTP email**: use a Gmail App Password, or `AUTH_DEV_LOG_OTP=true` for local development.

---

## License

MIT License.
