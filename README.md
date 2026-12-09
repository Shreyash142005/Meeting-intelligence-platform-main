<div align="center">

# 🎙️ Meeting & Debate Intelligence Platform

### Transcribe 📝 · Identify Speakers 👥 · Analyze 📊 · Summarize 🧠

*Turn any meeting or debate recording into a searchable, speaker-attributed transcript with AI-generated insights.*

![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-0.115-009688?logo=fastapi&logoColor=white)
![Next.js](https://img.shields.io/badge/Next.js-16-000000?logo=nextdotjs&logoColor=white)
![React](https://img.shields.io/badge/React-19-61DAFB?logo=react&logoColor=black)
![TypeScript](https://img.shields.io/badge/TypeScript-5.6-3178C6?logo=typescript&logoColor=white)
![MySQL](https://img.shields.io/badge/MySQL-8-4479A1?logo=mysql&logoColor=white)
![Whisper](https://img.shields.io/badge/faster--whisper-1.1.1-orange)
![Gemini](https://img.shields.io/badge/Google%20Gemini-2.5%20Flash-4285F4?logo=googlegemini&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-green)

</div>

---

## 📑 Table of Contents

- [✨ Features](#-features)
- [🧰 Tech Stack](#-tech-stack)
- [🏗️ How It Works](#️-how-it-works)
- [✅ Prerequisites](#-prerequisites)
- [🚀 Quickstart](#-quickstart)
- [⚙️ Configuration](#️-configuration)
- [🖥️ Using the App](#️-using-the-app)
- [🔌 API Overview](#-api-overview)
- [🗄️ Database](#️-database)
- [🗂️ Project Structure](#️-project-structure)
- [🧪 Running Tests](#-running-tests)
- [🔐 Security & Privacy](#-security--privacy)
- [🩹 Troubleshooting](#-troubleshooting)
- [🤝 Contributing](#-contributing)
- [📄 License](#-license)

---

## ✨ Features

| | Feature | Description |
|---|---|---|
| 🎙️ | **Speech Transcription** | Fast local speech-to-text with `faster-whisper` (CTranslate2); auto-uses GPU and a lighter model for long recordings |
| 🌍 | **100 Languages** | English, Hindi, Marathi, Gujarati, Bengali, Tamil, Telugu and more — a larger Whisper model is picked automatically for non-English audio |
| 👥 | **Speaker Diarization** | Multi-speaker detection with `pyannote.audio 3.1`; falls back to a single-speaker transcript if unavailable; re-detect speakers on demand |
| ⏱️ | **Synchronized Timeline** | Interactive playback bar syncing audio with the transcript and highlighting the active speaker |
| 📊 | **Speaker Analytics** | Talk-time %, turn count, average turn length and interruption detection |
| ❓ | **Unclear Speech Flagging** | Low-confidence segments are marked *Unclear* |
| 🧠 | **AI Summarization** | Executive overview, key takeaways, action items with owners and structured debate claims via Gemini — regenerate or translate anytime |
| 📧 | **Meeting → Email** | Draft a follow-up email with your chosen tone and length, then send it via SMTP |
| 💬 | **Chat with the Meeting** | Ask questions about the transcript and get answers with citations |
| ✏️ | **Editable Transcripts** | Rename speakers and edit segments in the browser — changes propagate everywhere instantly |
| 🔐 | **User Accounts** | Sign-up / login with email OTP verification, password reset and sessions; every user sees only their own data |
| ⏹️ | **Job Control** | Live processing progress with cancellation |
| 💾 | **Multi-Format Export** | Export as formatted text (`.txt`) or full structured data (`.json`) |
| 🎤 | **Record or Upload** | Record straight from the browser or upload a file |

> 📁 **Supported formats:** `wav`, `mp3`, `m4a`, `webm`, `ogg`, `mp4` (audio is extracted) · Default max upload: **100 MB**

---

## 🧰 Tech Stack

**🎨 Frontend**
- ⚛️ Next.js 16 (App Router) + React 19
- 🟦 TypeScript
- 🧪 Vitest

**🧠 Backend**
- ⚡ FastAPI + Uvicorn (Python 3.11)
- 🗣️ `faster-whisper` — speech-to-text
- 👥 `pyannote.audio` — speaker diarization
- 🔥 `torch` / `torchaudio` — ML runtime
- ✨ `google-generativeai` — Gemini for summaries, email and chat
- 🐬 MySQL 8 via `aiomysql` (tables auto-created on startup)
- 📮 SMTP — OTP, welcome and meeting emails
- 🎞️ Bundled ffmpeg via `imageio-ffmpeg`

---

## 🏗️ How It Works

```text
 🎤 Upload / Record
        │
        ▼
 🔧 Audio prep (ffmpeg, normalize)
        │
        ├────────────────────┐
        ▼                    ▼
 🗣️ Whisper            👥 Pyannote       (parallel on big GPUs,
 transcription         diarization        sequential on small ones)
        │                    │
        └────────┬───────────┘
                 ▼
        🔀 Transcript merger  (words ↔ speakers)
                 │
        ┌────────┴─────────┐
        ▼                  ▼
 📊 Analytics        🧠 Gemini summary
 (talk time,         (overview, takeaways,
  turns, interrupts)  actions, claims)
        │                  │
        └────────┬─────────┘
                 ▼
        🐬 MySQL  ──▶  🖥️ Next.js UI
                       (timeline · transcript · chat · email · export)
```

🔒 **Privacy note:** transcription and speaker detection run **locally**. Only text needed for summaries, emails and chat is sent to the Gemini API.

---

## ✅ Prerequisites

| Tool | Version | Notes |
|---|---|---|
| 🐍 Python | **3.11** | Backend |
| 🟢 Node.js | **18+** (20 LTS recommended) | Frontend |
| 🐬 MySQL | **8** | Required |
| 🤗 Hugging Face token | **Read** token | Accept terms for [`speaker-diarization-3.1`](https://hf.co/pyannote/speaker-diarization-3.1) and [`segmentation-3.0`](https://hf.co/pyannote/segmentation-3.0) |
| ✨ Google AI Studio key | — | Gemini API key |
| 📮 SMTP credentials | — | A Gmail App Password works |
| ⚡ NVIDIA GPU + CUDA | *optional* | Much faster processing |

---

## 🚀 Quickstart

### 1️⃣ Clone the repository

```bash
git clone https://github.com/<your-username>/Meeting-intelligence-platform.git
cd Meeting-intelligence-platform
```

### 2️⃣ Set up the database 🐬

In the MySQL shell:

```sql
CREATE USER 'meeting'@'localhost' IDENTIFIED BY 'choose-a-password';
CREATE DATABASE meeting_intel CHARACTER SET utf8mb4 COLLATE utf8mb4_unicode_ci;
GRANT ALL PRIVILEGES ON meeting_intel.* TO 'meeting'@'localhost';
```

> 💡 All tables are created automatically when the backend starts.

### 3️⃣ Set up the backend ⚡

```bash
cd backend

# Create & activate a Python 3.11 virtual environment
uv venv .venv --python 3.11      # or: python -m venv .venv

source .venv/bin/activate        # 🐧🍎 Linux / macOS
.\.venv\Scripts\activate         # 🪟 Windows

pip install -r requirements.txt

cp .env.example .env             # 🪟 Windows: copy .env.example .env
```

✏️ Edit `backend/.env`:

```env
HUGGINGFACE_TOKEN=your_huggingface_token_here
GOOGLE_API_KEY=your_google_ai_studio_key_here
AUDIO_STORAGE_PATH=./audio_files
MAX_UPLOAD_BYTES=104857600
WHISPER_MODEL_SIZE=small
ALLOWED_ORIGINS=http://localhost:3000,http://127.0.0.1:3000

# 🐬 MySQL
MYSQL_HOST=127.0.0.1
MYSQL_PORT=3306
MYSQL_USER=meeting
MYSQL_PASSWORD=choose-a-password
MYSQL_DATABASE=meeting_intel

# 📮 Email (OTP + welcome emails)
SMTP_HOST=smtp.gmail.com
SMTP_PORT=587
SMTP_SECURITY=starttls
SMTP_USERNAME=you@gmail.com
SMTP_PASSWORD=your-app-password
SMTP_FROM=you@gmail.com

# 🔑 Generate with: python -c "import secrets;print(secrets.token_hex(32))"
AUTH_SECRET_KEY=your_long_random_secret
```

> 🧪 **No SMTP yet?** For local development only, set `AUTH_DEV_LOG_OTP=true` to print OTP codes in the backend console. **Never enable this in production.**

<details>
<summary>🪟⚡ <b>Windows + NVIDIA GPU: enable CUDA</b></summary>

`pip` installs a CPU-only PyTorch by default. For GPU support:

```bash
pip uninstall -y torch torchaudio
pip install torch==2.5.1 torchaudio==2.5.1 --index-url https://download.pytorch.org/whl/cu121
```
</details>

▶️ Start the backend:

```bash
uvicorn app.main:app --reload --port 8000
```

- ❤️ Health check → <http://localhost:8000/health>
- 📖 Swagger docs → <http://localhost:8000/docs>

> ⏳ The first start downloads the AI models — this can take a few minutes.

### 4️⃣ Set up the frontend 🎨

```bash
cd frontend
npm install
npm run dev
```

🎉 Open **<http://localhost:3000>** in your browser.

If the backend isn't at `http://localhost:8000`, create `frontend/.env.local`:

```env
NEXT_PUBLIC_API_URL=http://localhost:8000
```

---

## ⚙️ Configuration

| Variable | Default | Purpose |
|---|---|---|
| `HUGGINGFACE_TOKEN` | — | 🤗 Required for pyannote diarization |
| `GOOGLE_API_KEY` | — | ✨ Required for summaries, email and chat |
| `GEMINI_MODEL` | `gemini-2.5-flash` | 🧠 Model used for AI features |
| `WHISPER_MODEL_SIZE` | `small` | 🗣️ Use `base` or `tiny` on CPU-only machines |
| `WHISPER_MODEL_SIZE_NON_ENGLISH` | `medium` | 🌍 Model for Hindi, Marathi, Gujarati, etc. (`large-v3-turbo` for best accuracy) |
| `LONG_AUDIO_MINUTES` / `LONG_AUDIO_MODEL_SIZE` | `20` / `base` | ⏱️ Lighter model for long recordings |
| `WHISPER_DEVICE` / `WHISPER_COMPUTE_TYPE` | `auto` | ⚡ GPU/CPU selection |
| `SUMMARY_LANGUAGE` | `auto` | 🌐 Same as meeting, or a code like `en` / `hi` / `mr` |
| `DIARIZATION_FALLBACK` | `true` | 👤 Keep a single-speaker transcript if diarization fails |
| `PARALLEL_STEPS` | `auto` | 🔀 Set `false` if you hit CUDA out-of-memory |
| `AUDIO_NORMALIZE` | `true` | 🔊 Even out loud and quiet speakers |
| `UNCLEAR_LOGPROB` | `-1.0` | ❓ Threshold for flagging *Unclear* speech |
| `OTP_TTL_SECONDS` | `30` | ⏳ How long each OTP is valid |
| `OTP_MAX_ATTEMPTS` | `5` | 🚫 Wrong tries allowed per code |
| `SESSION_TTL_HOURS` | `168` | 🔐 Login session length (7 days) |
| `WELCOME_EMAIL_EVERY_LOGIN` | `true` | 👋 `false` = only the first login |
| `AUTH_DEV_LOG_OTP` | `false` | 🧪 Dev only — print OTPs to the console |

📋 See [`backend/.env.example`](backend/.env.example) for every option.

---

## 🖥️ Using the App

1. 🔐 **Sign up** and verify your email with the OTP code, then log in.
2. 🎤 **Upload** a recording or **record** directly in the browser.
3. ⏳ Watch the **live progress** (you can cancel anytime).
4. 📝 Open the results:
   - ⏱️ Play audio on the **synchronized timeline**
   - ✏️ **Rename speakers** and fix transcript segments
   - 📊 Review **speaker analytics**
   - 🧠 Read the **AI summary** — regenerate or translate it
   - 💬 **Chat** with the meeting
   - 📧 **Draft & send** a follow-up email
5. 💾 **Export** to `.txt` or `.json`.

---

## 🔌 API Overview

> 📖 Full interactive docs at **`/docs`** once the backend is running.

### 🔐 Auth
| Method | Endpoint | Description |
|---|---|---|
| `POST` | `/auth/signup` | Create an account |
| `POST` | `/auth/login` | Log in |
| `POST` | `/auth/otp/verify` · `/auth/otp/resend` | Verify / resend OTP |
| `POST` | `/auth/password/forgot` · `/auth/password/reset` | Password recovery |
| `GET` | `/auth/me` · `/auth/password-rules` | Current user / rules |
| `POST` | `/auth/logout` | Log out |

### 🎙️ Conversations
| Method | Endpoint | Description |
|---|---|---|
| `POST` | `/conversations` | Create (upload audio) |
| `POST` | `/conversations/{id}/process` | Start the pipeline |
| `POST` | `/conversations/{id}/cancel` | Cancel processing |
| `GET` | `/conversations/{id}/progress` | Live progress |
| `GET` | `/conversations` · `/conversations/{id}` | List / get details |
| `DELETE` | `/conversations/{id}` | Delete |
| `PATCH` | `/conversations/{id}/speakers/{speaker_id}` | Rename a speaker |
| `PATCH` | `/conversations/{id}/segments/{segment_id}` | Edit a segment |
| `POST` | `/conversations/{id}/redetect-speakers` | Re-run diarization |
| `POST` | `/conversations/{id}/summary/regenerate` · `/summary/translate` | Summary tools |
| `GET` | `/conversations/{id}/export` | Export `.txt` / `.json` |
| `GET` | `/conversations/{id}/audio` | Stream audio (Range supported) |

### 🤖 Assistant
| Method | Endpoint | Description |
|---|---|---|
| `GET` / `POST` | `/conversations/{id}/email` | Get / draft & send email |
| `GET` / `POST` / `DELETE` | `/conversations/{id}/chat` | Chat history / ask / clear |

### 🧭 Meta
| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/languages` | Supported languages |
| `GET` | `/health` | Service health |

---

## 🗄️ Database

MySQL tables (auto-created on startup):

| Table | Purpose |
|---|---|
| 👤 `users`, `otp_challenges`, `auth_sessions` | Accounts, OTP codes and sessions |
| 🎙️ `conversations`, `audio_files` | Recordings and their metadata |
| 👥 `speakers`, `segments` | Speaker identities and transcript segments |
| 📊 `analytics`, `speaker_metrics` | Talk-time, turns and interruptions |
| 🧠 `summaries`, `summary_translations` | AI summaries and translations |
| 📧 `meeting_emails` | Drafted / sent emails |
| 💬 `chat_messages` | Chat history per meeting |

---

## 🗂️ Project Structure

```text
Meeting-intelligence-platform/
├── 🧠 backend/
│   ├── app/
│   │   ├── lib/              # Core logic: analytics, merger, validation, languages, mailer, security
│   │   ├── routers/          # auth, conversations, assistant, audio, meta
│   │   ├── services/         # Whisper, Pyannote and Gemini adapters
│   │   ├── config.py         # Application settings
│   │   ├── database.py       # MySQL connection & schema init
│   │   ├── models.py         # Data models
│   │   ├── pipeline.py       # Orchestration pipeline
│   │   └── main.py           # FastAPI entrypoint
│   ├── tests/                # Unit + integration suites
│   ├── requirements.txt
│   └── .env.example
├── 🎨 frontend/
│   ├── app/                  # Next.js App Router (UI, auth screens, styles)
│   ├── lib/                  # API client, browser recorder, audio sync
│   └── package.json
├── 📐 specs/                 # Specifications & API contracts
├── 📚 docs/                  # Spec Kit step-by-step guide
└── README.md
```

---

## 🧪 Running Tests

```bash
# 🧠 Backend
cd backend
pytest

# 🎨 Frontend
cd frontend
npm test
npm run typecheck
```

> ⚠️ MySQL integration tests need a running MySQL server configured in `backend/.env`.

---

## 🔐 Security & Privacy

- 🔑 Secrets live only in `backend/.env` (git-ignored) — never commit it.
- 📧 Accounts require **email OTP verification**; OTPs expire quickly and are attempt- and send-limited.
- 🧂 OTPs are signed with `AUTH_SECRET_KEY`.
- 👤 Each user can only access **their own** conversations and audio.
- 📤 Uploads are validated (type and size) before processing.
- 🏠 Transcription and diarization run locally; only text for AI features goes to Gemini.
- 🧪 Never enable `AUTH_DEV_LOG_OTP` in production.
- 🎙️ Always get **consent from participants** before recording or analyzing a meeting.

---

## 🩹 Troubleshooting

| 😵 Problem | 💡 Fix |
|---|---|
| "Cannot use MySQL" on startup | Make sure MySQL is running and `MYSQL_*` values in `backend/.env` are correct |
| Everything is one speaker | Use a **Read** Hugging Face token and accept **both** pyannote model terms |
| Slow on CPU | Set `WHISPER_MODEL_SIZE=base` (or `tiny`) |
| Weak Hindi / Marathi / Gujarati accuracy | Set `WHISPER_MODEL_SIZE_NON_ENGLISH=large-v3-turbo` |
| No OTP email | Use a Gmail App Password, or `AUTH_DEV_LOG_OTP=true` for local dev |
| CUDA out-of-memory | Set `PARALLEL_STEPS=false` |
| GPU not used on Windows | Install the CUDA build of PyTorch (see Quickstart) |
| Frontend can't reach API | Check `NEXT_PUBLIC_API_URL` and `ALLOWED_ORIGINS` |
| First run is slow | Models are downloading — wait a few minutes |

---

## 🤝 Contributing

Contributions are welcome! 🙌

1. 🍴 Fork the repo
2. 🌿 Create a branch: `git checkout -b feature/amazing-feature`
3. ✅ Run the tests (`pytest` · `npm test`)
4. 💾 Commit: `git commit -m "Add amazing feature"`
5. 🚀 Push and open a Pull Request

---

## 📄 License

Released under the **MIT License** 📜.

---

<div align="center">

### ⭐ If this project helps you, please give it a star! ⭐

Made with ❤️, ☕ and a lot of 🎧

</div>
