"use client";

import { useEffect, useRef, useState } from "react";
import { findActiveSegment, timelinePosition } from "../lib/audio-sync";
import { API_URL, AUTH_EXPIRED_EVENT, apiFetch, clearToken, getToken, withAccessToken } from "../lib/api";
import AuthScreens from "./auth/AuthScreens";
import { AuthUser, fetchMe, logout as apiLogout } from "./auth/authApi";
import {
  chooseRecordingMimeType,
  createRecordingFile,
} from "../lib/browser-recorder";

type Speaker = {
  id: string;
  system_label: string;
  display_name: string;
  color_index: number;
};

type Segment = {
  id: string;
  speaker_id: string;
  start_time: number;
  end_time: number;
  text: string;
  speaker_display_name: string;
  speaker_color_index: number;
  is_low_confidence: boolean;
  language_code?: string | null;
  clarity_percent?: number | null;
  unclear_reasons?: string[];
  is_unclear?: boolean;
};

type ActionItem = {
  text: string;
  owner?: string | null;
};

type DebateClaim = {
  speaker: string;
  claim: string;
};

type Summary = {
  overview: string;
  key_points: string[];
  decisions?: string[];
  action_items?: ActionItem[];
  debate_claims?: DebateClaim[] | null;
  transcript_hash?: string;
};

type SpeakerMetric = {
  speaker_display_name: string;
  speaker_color_index?: number;
  talk_time_seconds: number;
  talk_time_pct: number;
  turn_count: number;
  avg_turn_length_seconds: number;
  interruption_count: number;
};

type Analytics = {
  total_duration_seconds: number;
  interruption_count: number;
  speaker_metrics: SpeakerMetric[];
};

type Conversation = {
  id: string;
  title: string;
  created_at?: string;
  processing_status: string;
  error_message?: string | null;
  is_debate?: boolean;
  speakers?: Speaker[];
  segments?: Segment[];
  summary?: Summary | null;
  analytics?: Analytics | null;
  progress?: JobProgress | null;
  speaker_count_hint?: number | null;
  language?: string | null;
  multilingual?: boolean;
  detected_language?: string | null;
  detected_language_name?: string | null;
  summary_language?: string | null;
  summary_language_name?: string | null;
  notes?: string | null;
  quality?: Quality | null;
  summary_translations?: TranslatedSummary[];
};

type Quality = {
  segment_count: number;
  unclear_segment_count: number;
  unclear_seconds: number;
  unclear_percent: number;
  reasons: { code: string; label: string; count: number }[];
  single_speaker_warning: boolean;
};

type TranslatedSummary = Summary & { language: string; language_name: string };

type ChatCitation = {
  index: number;
  segment_id: string;
  start_time: number;
  end_time: number;
  speaker: string;
  text: string;
};

type ChatMessage = {
  id: number;
  role: "user" | "assistant";
  content: string;
  citations: ChatCitation[];
  created_at: string;
};

type MeetingEmail = {
  subject: string;
  body: string;
  tone: string;
  length: string;
  language: string | null;
  language_name?: string | null;
  generated_at: string;
};

const EMAIL_TONES = [
  { value: "professional", label: "Professional" },
  { value: "friendly", label: "Friendly" },
  { value: "concise", label: "Concise" },
  { value: "formal", label: "Formal" },
];
const EMAIL_LENGTHS = [
  { value: "short", label: "Short" },
  { value: "standard", label: "Standard" },
  { value: "detailed", label: "Detailed" },
];

function formatClock(seconds: number): string {
  const s = Math.max(0, Math.floor(seconds));
  const h = Math.floor(s / 3600);
  const m = Math.floor((s % 3600) / 60);
  const sec = s % 60;
  return h ? `${h}:${String(m).padStart(2, "0")}:${String(sec).padStart(2, "0")}` : `${m}:${String(sec).padStart(2, "0")}`;
}

type LanguageOption = { code: string; name: string; native: string };

const FALLBACK_LANGUAGES: LanguageOption[] = [
  { code: "en", name: "English", native: "" },
  { code: "hi", name: "Hindi", native: "हिन्दी" },
  { code: "mr", name: "Marathi", native: "मराठी" },
  { code: "gu", name: "Gujarati", native: "ગુજરાતી" },
];

const languageLabel = (l: LanguageOption) => (l.native ? `${l.name} (${l.native})` : l.name);

type JobProgress = {
  phase: string;
  elapsed_seconds: number;
  remaining_seconds: number | null; // null = still estimating
  estimated_total_seconds: number | null;
  percent: number | null;
  audio_seconds: number | null;
  cancel_requested: boolean;
  confident: boolean;
  overrun?: boolean;
};

type HistoryItem = {
  id: string;
  title: string;
  created_at: string;
  duration_seconds: number | null;
  processing_status: string;
  is_debate?: boolean;
  speaker_display_names: string[];
};

const apiUrl = API_URL;
const allowedTypes = ".wav,.mp3,.m4a,.webm,.ogg,.mp4";
const MAX_UPLOAD_MB = 100;
const MAX_UPLOAD_BYTES = MAX_UPLOAD_MB * 1024 * 1024;

const UPLOAD_ABORTED = "UPLOAD_ABORTED";

function formatDuration(totalSeconds: number): string {
  const s = Math.max(0, Math.round(totalSeconds));
  const m = Math.floor(s / 60);
  const sec = s % 60;
  if (m === 0) return `${sec}s`;
  return `${m}m ${sec.toString().padStart(2, "0")}s`;
}

const isFinished = (status: string) => ["complete", "failed", "cancelled"].includes(status);

// apiFetch() cannot report upload progress, so use XHR for the (large) file upload.
function uploadWithProgress(
  url: string,
  form: FormData,
  onProgress: (pct: number) => void,
  xhrRef?: { current: XMLHttpRequest | null },
): Promise<{ ok: boolean; status: number; body: string }> {
  return new Promise((resolve, reject) => {
    const xhr = new XMLHttpRequest();
    if (xhrRef) xhrRef.current = xhr;
    xhr.onabort = () => reject(new Error(UPLOAD_ABORTED));
    xhr.open("POST", url);
    const token = getToken();
    if (token) xhr.setRequestHeader("Authorization", `Bearer ${token}`);
    xhr.upload.onprogress = (e) => {
      if (e.lengthComputable) onProgress(Math.round((e.loaded / e.total) * 100));
    };
    xhr.onload = () =>
      resolve({ ok: xhr.status >= 200 && xhr.status < 300, status: xhr.status, body: xhr.responseText });
    xhr.onerror = () => reject(new Error("Network error during upload. Is the backend running?"));
    xhr.send(form);
  });
}
const PIPELINE_STEPS = ["uploading", "transcribing", "diarizing", "analyzing", "summarizing", "complete"];

function extractErrorMessage(caught: unknown, fallback: string): string {
  if (caught instanceof Error) return caught.message;
  if (typeof caught === "string") return caught;
  return fallback;
}

async function parseApiError(response: Response, fallback: string): Promise<string> {
  try {
    const data = await response.json();
    if (typeof data.detail === "string") return data.detail;
    if (data.detail?.message) return data.detail.message;
    if (Array.isArray(data.detail)) {
      return data.detail.map((e: { msg?: string }) => e.msg || "Invalid input").join(", ");
    }
    if (data.message) return data.message;
    if (data.error) return String(data.error);
  } catch {
    // If not JSON
  }
  return `${fallback} (HTTP ${response.status})`;
}

export default function Home() {
  const [file, setFile] = useState<File | null>(null);
  const [recordedAudioUrl, setRecordedAudioUrl] = useState<string | null>(null);
  const [speakerCount, setSpeakerCount] = useState("");
  const [languages, setLanguages] = useState<LanguageOption[]>(FALLBACK_LANGUAGES);
  const [language, setLanguage] = useState("auto");
  const [multilingual, setMultilingual] = useState(false);
  const [redetectCount, setRedetectCount] = useState("2");
  const [translateLang, setTranslateLang] = useState("");
  const [translating, setTranslating] = useState(false);
  const [activeTranslation, setActiveTranslation] = useState<string | null>(null);
  const [onlyUnclear, setOnlyUnclear] = useState(false);

  // Meeting-to-Email
  const [emailTone, setEmailTone] = useState("professional");
  const [emailLength, setEmailLength] = useState("standard");
  const [emailLanguage, setEmailLanguage] = useState("");
  const [emailRecipients, setEmailRecipients] = useState("");
  const [emailSender, setEmailSender] = useState("");
  const [emailExtra, setEmailExtra] = useState("");
  const [emailKeyPoints, setEmailKeyPoints] = useState(true);
  const [emailDecisions, setEmailDecisions] = useState(true);
  const [emailActions, setEmailActions] = useState(true);
  const [emailSubject, setEmailSubject] = useState("");
  const [emailBody, setEmailBody] = useState("");
  const [emailBusy, setEmailBusy] = useState(false);
  const [emailLoadedFor, setEmailLoadedFor] = useState<string | null>(null);
  const [copied, setCopied] = useState("");

  // Chat with your meeting
  const [chatMessages, setChatMessages] = useState<ChatMessage[]>([]);
  const [chatSuggestions, setChatSuggestions] = useState<string[]>([]);
  const [chatInput, setChatInput] = useState("");
  const [chatBusy, setChatBusy] = useState(false);
  const [chatLanguage, setChatLanguage] = useState("");
  const [chatLoadedFor, setChatLoadedFor] = useState<string | null>(null);
  const chatEndRef = useRef<HTMLDivElement | null>(null);
  const [customTitle, setCustomTitle] = useState("");
  const [isDebate, setIsDebate] = useState(false);
  const [conversation, setConversation] = useState<Conversation | null>(null);
  const [error, setError] = useState("");
  const [busy, setBusy] = useState(false);
  const [uploadPct, setUploadPct] = useState<number | null>(null);
  const [uploadEta, setUploadEta] = useState<number | null>(null);
  const [stopping, setStopping] = useState(false);
  const [notice, setNotice] = useState("");
  const uploadXhrRef = useRef<XMLHttpRequest | null>(null);
  const [activeTab, setActiveTab] = useState<"transcript" | "analytics" | "summary" | "email" | "chat" | "export">("transcript");
  const [activeSegmentId, setActiveSegmentId] = useState<string | null>(null);
  const [audioDuration, setAudioDuration] = useState(0);
  const [editingSegmentId, setEditingSegmentId] = useState<string | null>(null);
  const [segmentDraft, setSegmentDraft] = useState("");
  const [segmentSpeakerDraft, setSegmentSpeakerDraft] = useState("");
  const [speakerDrafts, setSpeakerDrafts] = useState<Record<string, string>>({});
  const [summaryDirty, setSummaryDirty] = useState(false);
  const [view, setView] = useState<"landing" | "history">("landing");

  // Who is logged in. `authChecked` stays false until we have asked the server about the saved login.
  const [user, setUser] = useState<AuthUser | null>(null);
  const [authChecked, setAuthChecked] = useState(false);
  const [history, setHistory] = useState<HistoryItem[]>([]);
  const [consentOpen, setConsentOpen] = useState(false);
  const [consentAction, setConsentAction] = useState<"upload" | "record">("upload");
  const [consentGranted, setConsentGranted] = useState(false);
  const [recording, setRecording] = useState(false);
  const [recordSeconds, setRecordSeconds] = useState(0);

  const mediaRecorderRef = useRef<MediaRecorder | null>(null);
  const recordingStreamRef = useRef<MediaStream | null>(null);
  const recordingChunksRef = useRef<Blob[]>([]);
  const timerRef = useRef<ReturnType<typeof setInterval> | null>(null);
  const audioRef = useRef<HTMLAudioElement | null>(null);
  const pollRef = useRef<ReturnType<typeof setInterval> | null>(null);

  function clearPolling() {
    if (pollRef.current) {
      clearInterval(pollRef.current);
      pollRef.current = null;
    }
  }

  function clearRecordingTimer() {
    if (timerRef.current) {
      clearInterval(timerRef.current);
      timerRef.current = null;
    }
  }

  useEffect(() => {
    return () => {
      clearPolling();
      clearRecordingTimer();
      mediaRecorderRef.current?.stop();
      recordingStreamRef.current?.getTracks().forEach((track) => track.stop());
      if (recordedAudioUrl) URL.revokeObjectURL(recordedAudioUrl);
    };
  }, [recordedAudioUrl]);

  useEffect(() => {
    apiFetch(`${apiUrl}/languages`)
      .then((r) => (r.ok ? r.json() : null))
      .then((d) => {
        if (d?.languages?.length) setLanguages(d.languages);
      })
      .catch(() => {
        /* keep the built-in short list */
      });
  }, []);

  const openConversationId = conversation?.id ?? null;

  useEffect(() => {
    if (!openConversationId) return;
    if (activeTab === "email" && emailLoadedFor !== openConversationId) {
      setEmailLoadedFor(openConversationId);
      setEmailSubject("");
      setEmailBody("");
      apiFetch(`${apiUrl}/conversations/${openConversationId}/email`)
        .then((r) => (r.ok ? r.json() : null))
        .then((d) => {
          const saved: MeetingEmail | null = d?.email ?? null;
          if (saved) {
            setEmailSubject(saved.subject);
            setEmailBody(saved.body);
            setEmailTone(saved.tone);
            setEmailLength(saved.length);
          }
        })
        .catch(() => undefined);
    }
    if (activeTab === "chat" && chatLoadedFor !== openConversationId) {
      setChatLoadedFor(openConversationId);
      setChatMessages([]);
      apiFetch(`${apiUrl}/conversations/${openConversationId}/chat`)
        .then((r) => (r.ok ? r.json() : null))
        .then((d) => {
          if (d) {
            setChatMessages(d.messages ?? []);
            setChatSuggestions(d.suggestions ?? []);
          }
        })
        .catch(() => undefined);
    }
  }, [activeTab, openConversationId, emailLoadedFor, chatLoadedFor]);

  useEffect(() => {
    if (activeTab === "chat") chatEndRef.current?.scrollIntoView({ behavior: "smooth", block: "end" });
  }, [chatMessages.length, chatBusy, activeTab]);

  useEffect(() => {
    // 1) restore the saved login (if any)
    if (!getToken()) {
      setAuthChecked(true);
    } else {
      fetchMe()
        .then((me) => setUser(me))
        .catch(() => clearToken())
        .finally(() => setAuthChecked(true));
    }
    // 2) when any request finds the login expired, start over on the login screen
    const onExpired = () => {
      sessionStorage.setItem("mi_notice", "Your session ended. Please log in again.");
      window.location.reload();
    };
    window.addEventListener(AUTH_EXPIRED_EVENT, onExpired);
    return () => window.removeEventListener(AUTH_EXPIRED_EVENT, onExpired);
  }, []);

  async function handleLogout() {
    try {
      await apiLogout();
    } catch {
      /* even if the server cannot be reached, forget the login here */
    }
    clearToken();
    window.location.reload();   // a clean slate: nothing of this account stays in memory
  }

  function startPolling(conversationId: string) {
    clearPolling();
    pollRef.current = setInterval(async () => {
      try {
        const res = await apiFetch(`${apiUrl}/conversations/${conversationId}`);
        if (!res.ok) {
          throw new Error("Could not check processing status.");
        }
        const data: Conversation = await res.json();
        setConversation(data);
        if (isFinished(data.processing_status)) {
          clearPolling();
          setBusy(false);
          setStopping(false);
          if (data.processing_status === "failed") {
            setError(data.error_message || "Processing encountered an issue.");
          } else if (data.processing_status === "cancelled") {
            setNotice("Processing stopped. You can resume it with Retry from History.");
          }
        }
      } catch (caught) {
        clearPolling();
        setBusy(false);
        setError(extractErrorMessage(caught, "Status polling failed."));
      }
    }, 1000);
  }

  async function startProcessing() {
    if (!file) {
      setError("Please choose or record an audio file first.");
      return;
    }
    if (!consentGranted) {
      setConsentAction("upload");
      setConsentOpen(true);
      return;
    }
    await uploadAndProcess(file);
  }

  async function uploadAndProcess(selectedFile: File) {
    clearPolling();
    setError("");
    if (selectedFile.size > MAX_UPLOAD_BYTES) {
      setError(`File is ${(selectedFile.size / (1024 * 1024)).toFixed(1)} MB. The limit is ${MAX_UPLOAD_MB} MB.`);
      return;
    }
    setBusy(true);
    setNotice("");
    setStopping(false);
    setUploadPct(0);
    setUploadEta(null);
    const uploadStart = Date.now();

    try {
      const form = new FormData();
      form.append("audio_file", selectedFile);
      if (speakerCount) form.append("speaker_count_hint", speakerCount);
      form.append("language", language);
      form.append("multilingual", multilingual ? "true" : "false");
      if (customTitle.trim()) form.append("title", customTitle.trim());
      form.append("is_debate", isDebate ? "true" : "false");

      const uploadRes = await uploadWithProgress(
        `${apiUrl}/conversations`,
        form,
        (pct) => {
          setUploadPct(pct);
          const elapsed = (Date.now() - uploadStart) / 1000;
          setUploadEta(pct >= 3 ? (elapsed * (100 - pct)) / pct : null);
        },
        uploadXhrRef,
      );
      uploadXhrRef.current = null;
      setUploadPct(null);
      if (!uploadRes.ok) {
        let msg = "Upload failed";
        try {
          const parsed = JSON.parse(uploadRes.body);
          msg = parsed?.detail?.message || parsed?.message || msg;
        } catch {
          /* keep default */
        }
        throw new Error(msg);
      }
      const uploadData = JSON.parse(uploadRes.body);
      setConversation(uploadData);

      const processRes = await apiFetch(`${apiUrl}/conversations/${uploadData.id}/process`, { method: "POST" });
      if (!processRes.ok) {
        const msg = await parseApiError(processRes, "Could not start AI pipeline");
        throw new Error(msg);
      }

      startPolling(uploadData.id);
    } catch (caught) {
      clearPolling();
      setUploadPct(null);
      setBusy(false);
      if (caught instanceof Error && caught.message === UPLOAD_ABORTED) {
        setNotice("Upload cancelled.");
        return;
      }
      setError(extractErrorMessage(caught, "Processing failed."));
    }
  }

  // Stop button: cancels the upload, or asks the backend to stop the running conversion.
  async function stopProcessing() {
    if (uploadPct !== null) {
      uploadXhrRef.current?.abort();
      return;
    }
    if (!conversation) return;
    setStopping(true);
    try {
      const res = await apiFetch(`${apiUrl}/conversations/${conversation.id}/cancel`, { method: "POST" });
      if (!res.ok && res.status !== 409) {
        const msg = await parseApiError(res, "Could not stop processing");
        throw new Error(msg);
      }
      // Apply the result immediately (do not wait for the next poll)
      const refetch = await apiFetch(`${apiUrl}/conversations/${conversation.id}`);
      if (refetch.ok) {
        const data = await refetch.json();
        setConversation(data);
        if (isFinished(data.processing_status)) {
          clearPolling();
          setBusy(false);
          setStopping(false);
          if (data.processing_status === "cancelled") {
            setNotice("Processing stopped. You can resume it with Retry from History.");
          }
        }
      }
    } catch (caught) {
      setStopping(false);
      setError(extractErrorMessage(caught, "Could not stop processing."));
    }
  }

  async function beginRecording() {
    if (!navigator.mediaDevices?.getUserMedia || !window.MediaRecorder) {
      setError("In-browser recording is not supported in this environment. Please upload an audio file instead.");
      return;
    }
    try {
      const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
      const mimeType = chooseRecordingMimeType(
        typeof MediaRecorder.isTypeSupported === "function"
          ? MediaRecorder.isTypeSupported.bind(MediaRecorder)
          : undefined,
      );
      const recorder = new MediaRecorder(stream, { mimeType });
      recordingChunksRef.current = [];
      recorder.ondataavailable = (event) => {
        if (event.data.size > 0) recordingChunksRef.current.push(event.data);
      };
      recorder.onstop = () => {
        const createdFile = createRecordingFile(recordingChunksRef.current, recorder.mimeType);
        setFile(createdFile);
        const url = URL.createObjectURL(createdFile);
        setRecordedAudioUrl(url);
        setRecording(false);
        clearRecordingTimer();
        stream.getTracks().forEach((track) => track.stop());
        recordingStreamRef.current = null;
      };
      mediaRecorderRef.current = recorder;
      recordingStreamRef.current = stream;
      recorder.start(500);
      setRecording(true);
      setRecordSeconds(0);
      setError("");

      timerRef.current = setInterval(() => {
        setRecordSeconds((prev) => prev + 1);
      }, 1000);
    } catch {
      setError("Microphone permission was denied or no recording device was found.");
    }
  }

  function stopRecording() {
    mediaRecorderRef.current?.stop();
    mediaRecorderRef.current = null;
  }

  function discardRecording() {
    setFile(null);
    if (recordedAudioUrl) {
      URL.revokeObjectURL(recordedAudioUrl);
      setRecordedAudioUrl(null);
    }
    setRecordSeconds(0);
  }

  function confirmConsent() {
    setConsentGranted(true);
    setConsentOpen(false);
    if (consentAction === "record") {
      void beginRecording();
    } else if (file) {
      void uploadAndProcess(file);
    }
  }

  async function updateSpeaker(speakerId: string) {
    const displayName = speakerDrafts[speakerId]?.trim();
    if (!displayName || !conversation) return;
    try {
      const response = await apiFetch(
        `${apiUrl}/conversations/${conversation.id}/speakers/${speakerId}`,
        {
          method: "PATCH",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ display_name: displayName }),
        },
      );
      if (!response.ok) {
        const msg = await parseApiError(response, "Could not rename speaker");
        throw new Error(msg);
      }
      const refetch = await apiFetch(`${apiUrl}/conversations/${conversation.id}`);
      if (refetch.ok) setConversation(await refetch.json());
    } catch (caught) {
      setError(extractErrorMessage(caught, "Speaker rename failed."));
    }
  }

  async function saveSegment(segmentId: string) {
    if (!conversation) return;
    try {
      const response = await apiFetch(
        `${apiUrl}/conversations/${conversation.id}/segments/${segmentId}`,
        {
          method: "PATCH",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ text: segmentDraft, speaker_id: segmentSpeakerDraft }),
        },
      );
      if (!response.ok) {
        const msg = await parseApiError(response, "Could not save transcript correction");
        throw new Error(msg);
      }
      const refetch = await apiFetch(`${apiUrl}/conversations/${conversation.id}`);
      if (refetch.ok) setConversation(await refetch.json());
      setEditingSegmentId(null);
      setSummaryDirty(true);
    } catch (caught) {
      setError(extractErrorMessage(caught, "Segment update failed."));
    }
  }

  async function generateEmail() {
    if (!conversation) return;
    setEmailBusy(true);
    setError("");
    try {
      const res = await apiFetch(`${apiUrl}/conversations/${conversation.id}/email`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          tone: emailTone,
          length: emailLength,
          language: emailLanguage || null,
          recipients: emailRecipients || null,
          sender_name: emailSender || null,
          extra_instructions: emailExtra || null,
          include_key_points: emailKeyPoints,
          include_decisions: emailDecisions,
          include_action_items: emailActions,
        }),
      });
      if (!res.ok) throw new Error(await parseApiError(res, "Could not generate the email"));
      const data = await res.json();
      setEmailSubject(data.email.subject);
      setEmailBody(data.email.body);
    } catch (caught) {
      setError(extractErrorMessage(caught, "Could not generate the email."));
    } finally {
      setEmailBusy(false);
    }
  }

  async function copyText(label: string, text: string) {
    try {
      await navigator.clipboard.writeText(text);
    } catch {
      const area = document.createElement("textarea");
      area.value = text;
      document.body.appendChild(area);
      area.select();
      document.execCommand("copy");
      document.body.removeChild(area);
    }
    setCopied(label);
    setTimeout(() => setCopied(""), 2000);
  }

  function openInMailApp() {
    const url = `mailto:?subject=${encodeURIComponent(emailSubject)}&body=${encodeURIComponent(emailBody)}`;
    if (url.length > 1900) {
      setNotice("This email is long. If your mail app opens empty, use Copy email and paste it instead.");
    }
    window.location.href = url;
  }

  async function sendChat(text?: string) {
    const message = (text ?? chatInput).trim();
    if (!conversation || !message || chatBusy) return;
    setChatBusy(true);
    setError("");
    const optimistic: ChatMessage = { id: -Date.now(), role: "user", content: message, citations: [], created_at: "" };
    setChatMessages((prev) => [...prev, optimistic]);
    setChatInput("");
    try {
      const res = await apiFetch(`${apiUrl}/conversations/${conversation.id}/chat`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ message, answer_language: chatLanguage || null }),
      });
      if (!res.ok) throw new Error(await parseApiError(res, "Could not get an answer"));
      const data = await res.json();
      setChatMessages((prev) => [...prev.filter((m) => m.id !== optimistic.id), data.user, data.assistant]);
    } catch (caught) {
      setChatMessages((prev) => prev.filter((m) => m.id !== optimistic.id));
      setChatInput(message);   // let the person try again without retyping
      setError(extractErrorMessage(caught, "Could not get an answer."));
    } finally {
      setChatBusy(false);
    }
  }

  async function clearChat() {
    if (!conversation) return;
    const res = await apiFetch(`${apiUrl}/conversations/${conversation.id}/chat`, { method: "DELETE" });
    if (res.ok || res.status === 204) setChatMessages([]);
  }

  async function translateSummary() {
    if (!conversation || !translateLang) return;
    setTranslating(true);
    setError("");
    try {
      const res = await apiFetch(`${apiUrl}/conversations/${conversation.id}/summary/translate`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ language: translateLang }),
      });
      if (!res.ok) {
        throw new Error(await parseApiError(res, "Could not translate the summary"));
      }
      const refreshed = await apiFetch(`${apiUrl}/conversations/${conversation.id}`);
      if (refreshed.ok) setConversation(await refreshed.json());
      setActiveTranslation(translateLang);
    } catch (caught) {
      setError(extractErrorMessage(caught, "Could not translate the summary."));
    } finally {
      setTranslating(false);
    }
  }

  async function redetectSpeakers() {
    if (!conversation) return;
    setError("");
    setNotice("");
    try {
      const res = await apiFetch(
        `${apiUrl}/conversations/${conversation.id}/redetect-speakers?speaker_count=${encodeURIComponent(redetectCount)}`,
        { method: "POST" },
      );
      if (!res.ok) {
        throw new Error(await parseApiError(res, "Could not re-detect speakers"));
      }
      setBusy(true);
      setActiveTranslation(null);
      startPolling(conversation.id);
    } catch (caught) {
      setBusy(false);
      setError(extractErrorMessage(caught, "Could not re-detect speakers."));
    }
  }

  async function regenerateSummary() {
    if (!conversation) return;
    setBusy(true);
    setError("");
    try {
      const response = await apiFetch(`${apiUrl}/conversations/${conversation.id}/summary/regenerate`, {
        method: "POST",
      });
      if (!response.ok) {
        const msg = await parseApiError(response, "Could not regenerate summary");
        throw new Error(msg);
      }
      const refetch = await apiFetch(`${apiUrl}/conversations/${conversation.id}`);
      if (refetch.ok) setConversation(await refetch.json());
      setSummaryDirty(false);
    } catch (caught) {
      setError(extractErrorMessage(caught, "Summary regeneration failed."));
    } finally {
      setBusy(false);
    }
  }

  async function retryProcessing(conversationId: string) {
    setError("");
    setNotice("");
    setBusy(true);
    try {
      const processRes = await apiFetch(`${apiUrl}/conversations/${conversationId}/process`, { method: "POST" });
      if (!processRes.ok) {
        const msg = await parseApiError(processRes, "Could not restart AI pipeline");
        throw new Error(msg);
      }
      startPolling(conversationId);
    } catch (caught) {
      setBusy(false);
      setError(extractErrorMessage(caught, "Retry failed."));
    }
  }

  async function showHistory() {
    setView("history");
    setError("");
    try {
      const response = await apiFetch(`${apiUrl}/conversations`);
      if (response.ok) {
        const data = await response.json();
        setHistory(data.items || []);
      } else {
        const msg = await parseApiError(response, "Could not load history");
        setError(msg);
      }
    } catch (caught) {
      setError(extractErrorMessage(caught, "Could not connect to backend server."));
    }
  }

  async function openConversation(id: string) {
    setError("");
    try {
      const response = await apiFetch(`${apiUrl}/conversations/${id}`);
      if (!response.ok) {
        const msg = await parseApiError(response, "Could not open conversation");
        throw new Error(msg);
      }
      const item: Conversation = await response.json();
      setConversation(item);
      setView("landing");
      if (!isFinished(item.processing_status)) {
        setBusy(true);
        startPolling(item.id);
      }
    } catch (caught) {
      setError(extractErrorMessage(caught, "Could not open conversation."));
    }
  }

  async function deleteConversation(id: string) {
    if (!window.confirm("Permanently delete this conversation, its audio, and AI analytics?")) return;
    try {
      const response = await apiFetch(`${apiUrl}/conversations/${id}`, { method: "DELETE" });
      if (response.ok) {
        setHistory(history.filter((item) => item.id !== id));
      } else {
        const msg = await parseApiError(response, "Delete failed");
        setError(msg);
      }
    } catch (caught) {
      setError(extractErrorMessage(caught, "Delete operation failed."));
    }
  }

  function downloadExport(format: "text" | "json") {
    if (!conversation) return;
    const id = conversation.id;
    void (async () => {
      try {
        const res = await apiFetch(`${apiUrl}/conversations/${id}/export?format=${format}`);
        if (!res.ok) throw new Error(await parseApiError(res, "Could not export the conversation"));
        const url = URL.createObjectURL(await res.blob());
        const link = document.createElement("a");
        link.href = url;
        link.download = `conversation-${id.slice(0, 8)}.${format === "json" ? "json" : "txt"}`;
        document.body.appendChild(link);
        link.click();
        document.body.removeChild(link);
        URL.revokeObjectURL(url);
      } catch (caught) {
        setError(extractErrorMessage(caught, "Could not export the conversation."));
      }
    })();
  }

  const currentStepIndex = conversation ? PIPELINE_STEPS.indexOf(conversation.processing_status) : -1;

  // Render Completed Conversation Results (or partial if segments exist)
  if (!authChecked) {
    return (
      <main className="auth-shell">
        <p style={{ color: "var(--text-secondary)" }}>Loading…</p>
      </main>
    );
  }
  if (!user) {
    return <AuthScreens onAuthenticated={setUser} />;
  }

  const userChip = (
    <div className="user-chip" title={user.email}>
      <span>👋 {user.username}</span>
      <button className="btn-secondary btn-sm" onClick={handleLogout}>Log out</button>
    </div>
  );

  if (view !== "history" && (conversation?.processing_status === "complete" || (conversation?.segments && conversation.segments.length > 0))) {
    const segments = conversation.segments ?? [];
    const activeTr = (conversation.summary_translations ?? []).find((t) => t.language === activeTranslation);
    const shownSummary = (activeTr ?? conversation.summary) as Summary;
    const speakerMap = new Map((conversation.speakers ?? []).map((s) => [s.id, s]));

    const seekTo = (time: number, segmentId: string) => {
      if (!audioRef.current) return;
      audioRef.current.currentTime = time;
      void audioRef.current.play();
      setActiveSegmentId(segmentId);
    };

    return (
      <main className="shell">
        <header className="top-header">
          <div className="brand-group">
            <div className="logo-badge">🎙️</div>
            <div className="brand-text">
              <h1>Meeting & Debate Intelligence</h1>
              <span className="brand-sub">Speaker Diarization & Insights</span>
            </div>
          </div>
          <nav className="nav">
            <button className="nav-button" onClick={() => { setConversation(null); setFile(null); setView("landing"); }}>
              + New Conversation
            </button>
            <button className="nav-button" onClick={showHistory}>
              History
            </button>
            {userChip}
          </nav>
        </header>

        <div className="results-header">
          <div>
            <h1 style={{ fontSize: "2rem", marginBottom: "8px" }}>{conversation.title}</h1>
            <div className="results-meta">
              <span className="mode-badge">{conversation.is_debate ? "Debate Mode" : "Meeting Mode"}</span>
              <span>•</span>
              <span>{segments.length} segments</span>
              <span>•</span>
              <span>{conversation.speakers?.length || 0} speakers</span>
              {conversation.analytics && (
                <>
                  <span>•</span>
                  <span>{conversation.analytics.total_duration_seconds.toFixed(1)}s duration</span>
                </>
              )}
            </div>
          </div>
          <div style={{ display: "flex", gap: "10px" }}>
            <button className="btn-secondary btn-sm" onClick={() => downloadExport("text")}>Export Text</button>
            <button className="btn-secondary btn-sm" onClick={() => downloadExport("json")}>Export JSON</button>
          </div>
        </div>

        {error && <div className="alert-error"><span>⚠️</span> {error}</div>}

        {/* Audio Player */}
        <section className="card player-card">
          <audio
            ref={audioRef}
            controls
            preload="metadata"
            src={withAccessToken(`${apiUrl}/conversations/${conversation.id}/audio`)}
            onLoadedMetadata={(event) => setAudioDuration(event.currentTarget.duration)}
            onTimeUpdate={(event) => {
              setActiveSegmentId(findActiveSegment(segments, event.currentTarget.currentTime));
            }}
          />
        </section>

        {/* Tabs Bar */}
        <div className="tabs-bar">
          <button
            className={`tab-btn ${activeTab === "transcript" ? "active" : ""}`}
            onClick={() => setActiveTab("transcript")}
          >
            🎙️ Transcript & Timeline
          </button>
          <button
            className={`tab-btn ${activeTab === "analytics" ? "active" : ""}`}
            onClick={() => setActiveTab("analytics")}
          >
            📊 Analytics & Talk Time
          </button>
          <button
            className={`tab-btn ${activeTab === "summary" ? "active" : ""}`}
            onClick={() => setActiveTab("summary")}
          >
            🧠 AI Intelligence & Summary
          </button>
          <button
            className={`tab-btn ${activeTab === "email" ? "active" : ""}`}
            onClick={() => setActiveTab("email")}
          >
            ✉️ Email
          </button>
          <button
            className={`tab-btn ${activeTab === "chat" ? "active" : ""}`}
            onClick={() => setActiveTab("chat")}
          >
            💬 Chat
          </button>
          <button
            className={`tab-btn ${activeTab === "export" ? "active" : ""}`}
            onClick={() => setActiveTab("export")}
          >
            💾 Export
          </button>
        </div>

        {/* Tab 1: Transcript & Timeline */}
        {activeTab === "transcript" && (
          <>
            {/* Timeline */}
            <section className="card timeline-card">
              <h2><span>⏱️</span> Speaker Timeline</h2>
              <div className="timeline">
                {(conversation.speakers ?? []).map((speaker) => (
                  <div className="timeline-lane" key={speaker.id}>
                    <div className="lane-speaker-tag">
                      <span className="speaker-color-dot" style={{ backgroundColor: `var(--speaker-${speaker.color_index})` }} />
                      <span>{speaker.display_name}</span>
                    </div>
                    <div className="lane-track">
                      {segments
                        .filter((s) => s.speaker_id === speaker.id)
                        .map((seg) => (
                          <button
                            key={seg.id}
                            className="timeline-block"
                            title={`${speaker.display_name} (${seg.start_time.toFixed(1)}s - ${seg.end_time.toFixed(1)}s)`}
                            style={{
                              left: `${timelinePosition(seg.start_time, audioDuration)}%`,
                              width: `${Math.max(0.6, timelinePosition(seg.end_time, audioDuration) - timelinePosition(seg.start_time, audioDuration))}%`,
                              backgroundColor: `var(--speaker-${speaker.color_index})`,
                            }}
                            onClick={() => seekTo(seg.start_time, seg.id)}
                          />
                        ))}
                    </div>
                  </div>
                ))}
              </div>
            </section>

            {/* Speaker Renaming */}
            <section className="card">
              <h2><span>👥</span> Identified Speakers</h2>
              <p style={{ color: "var(--text-secondary)", fontSize: "0.88rem", marginBottom: "16px" }}>
                Edit speaker names below to update timestamps, analytics, and summaries across the platform:
              </p>
              <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fill, minmax(280px, 1fr))", gap: "12px" }}>
                {(conversation.speakers ?? []).map((speaker) => (
                  <div key={speaker.id} style={{ display: "flex", gap: "8px", alignItems: "center" }}>
                    <span className="speaker-color-dot" style={{ backgroundColor: `var(--speaker-${speaker.color_index})` }} />
                    <input
                      style={{
                        background: "var(--bg-input)",
                        border: "1px solid var(--border-subtle)",
                        color: "var(--text-primary)",
                        padding: "8px 12px",
                        borderRadius: "8px",
                        flex: 1,
                        fontSize: "0.88rem",
                      }}
                      value={speakerDrafts[speaker.id] ?? speaker.display_name}
                      onChange={(e) => setSpeakerDrafts({ ...speakerDrafts, [speaker.id]: e.target.value })}
                    />
                    <button className="btn-secondary btn-sm" onClick={() => updateSpeaker(speaker.id)}>
                      Save
                    </button>
                  </div>
                ))}
              </div>
              <div className="redetect-row">
                <span>Wrong number of speakers?</span>
                <select value={redetectCount} onChange={(e) => setRedetectCount(e.target.value)} disabled={busy}>
                  {[1, 2, 3, 4, 5, 6, 7, 8].map((n) => (
                    <option key={n} value={n}>
                      {n} {n === 1 ? "speaker" : "speakers"}
                    </option>
                  ))}
                </select>
                <button className="btn-secondary btn-sm" onClick={redetectSpeakers} disabled={busy}>
                  Re-detect speakers
                </button>
                <small>Re-uses the transcript, so it is much faster than processing again.</small>
              </div>
            </section>

            {/* Transcript */}
            <section className="card">
              <h2><span>📝</span> Diarized Transcript</h2>
              {conversation.detected_language_name && (
                <p style={{ color: "var(--text-secondary)", fontSize: "0.85rem", margin: "0 0 12px" }}>
                  🌐 Language: <strong>{conversation.detected_language_name}</strong>
                  {conversation.multilingual && " (mixed languages)"}
                </p>
              )}
              {busy && (
                <div className="alert-info" style={{ padding: "12px 16px", borderRadius: 12, background: "rgba(56,189,248,0.12)" }}>
                  ⏳ Re-detecting speakers…
                  {conversation.progress?.remaining_seconds != null &&
                    ` about ${formatDuration(conversation.progress.remaining_seconds)} remaining`}
                </div>
              )}
              {conversation.notes && (
                <div className="alert-warning">
                  <span>ℹ️</span> {conversation.notes}
                </div>
              )}
              {conversation.quality?.single_speaker_warning && !busy && (
                <div className="alert-warning">
                  <span>👥</span> Only one speaker was detected. If more people spoke (common with a single laptop
                  microphone), use <strong>Re-detect speakers</strong> in the Identified Speakers section and enter the number of people.
                </div>
              )}
              {!!conversation.quality && conversation.quality.unclear_segment_count > 0 && (
                <div className="alert-warning">
                  <span>🎙️</span> {conversation.quality.unclear_segment_count} of {conversation.quality.segment_count} parts
                  (~{formatDuration(conversation.quality.unclear_seconds)}, {conversation.quality.unclear_percent}% of speech) may be
                  unclear:{" "}
                  {conversation.quality.reasons.map((r) => `${r.label} (${r.count})`).join(", ")}. Please check them.
                  <label style={{ display: "flex", gap: 8, alignItems: "center", marginTop: 8 }}>
                    <input type="checkbox" checked={onlyUnclear} onChange={(e) => setOnlyUnclear(e.target.checked)} style={{ width: "auto" }} />
                    Show only unclear parts
                  </label>
                </div>
              )}
              {segments.some((s) => s.is_low_confidence) && (
                <div className="alert-warning">
                  <span>ℹ️</span> Some segments have lower speaker-attribution confidence. Check the highlighted entries below.
                </div>
              )}
              <div className="transcript-card">
                {(onlyUnclear ? segments.filter((s) => s.is_unclear) : segments).map((seg, idx) => {
                  const speaker = speakerMap.get(seg.speaker_id);
                  const colorIdx = speaker?.color_index ?? seg.speaker_color_index ?? 0;
                  const isEditing = editingSegmentId === seg.id;

                  return (
                    <article
                      key={`${seg.id}-${idx}`}
                      className={`segment-item ${activeSegmentId === seg.id ? "active-segment" : ""}`}
                      onClick={() => seekTo(seg.start_time, seg.id)}
                    >
                      <div className="segment-header">
                        <div>
                          <span
                            className="speaker-badge"
                            style={{
                              borderLeftColor: `var(--speaker-${colorIdx})`,
                              color: `var(--speaker-${colorIdx})`,
                            }}
                          >
                            {seg.speaker_display_name}
                          </span>
                          {seg.is_low_confidence && <span className="low-confidence-tag">Review attribution</span>}
                          {seg.is_unclear && (
                            <span
                              className="unclear-tag"
                              title={(seg.unclear_reasons ?? []).join(", ").replace(/_/g, " ")}
                            >
                              🎙️ Unclear
                              {seg.clarity_percent != null ? ` · ${seg.clarity_percent}% sure` : ""}
                            </span>
                          )}
                          {conversation.multilingual && seg.language_code && (
                            <span className="lang-tag">{seg.language_code.toUpperCase()}</span>
                          )}
                        </div>
                        <span className="segment-time">
                          {seg.start_time.toFixed(1)}s - {seg.end_time.toFixed(1)}s
                        </span>
                      </div>

                      {isEditing ? (
                        <div className="segment-edit-box" onClick={(e) => e.stopPropagation()}>
                          <textarea
                            value={segmentDraft}
                            onChange={(e) => setSegmentDraft(e.target.value)}
                            placeholder="Transcript correction..."
                          />
                          <select
                            value={segmentSpeakerDraft}
                            onChange={(e) => setSegmentSpeakerDraft(e.target.value)}
                          >
                            {(conversation.speakers ?? []).map((spk) => (
                              <option key={spk.id} value={spk.id}>
                                {spk.display_name}
                              </option>
                            ))}
                          </select>
                          <div className="segment-actions">
                            <button className="btn-secondary btn-sm" onClick={() => setEditingSegmentId(null)}>
                              Cancel
                            </button>
                            <button className="btn-primary btn-sm" style={{ width: "auto" }} onClick={() => saveSegment(seg.id)}>
                              Save correction
                            </button>
                          </div>
                        </div>
                      ) : (
                        <div style={{ display: "flex", justifyContent: "space-between", alignItems: "flex-start", gap: "12px" }}>
                          <p className="segment-text">{seg.text}</p>
                          <button
                            className="btn-secondary btn-sm"
                            style={{ flexShrink: 0, opacity: 0.7 }}
                            onClick={(e) => {
                              e.stopPropagation();
                              setEditingSegmentId(seg.id);
                              setSegmentDraft(seg.text);
                              setSegmentSpeakerDraft(seg.speaker_id);
                            }}
                          >
                            Edit
                          </button>
                        </div>
                      )}
                    </article>
                  );
                })}
              </div>
            </section>
          </>
        )}

        {/* Tab 2: Analytics */}
        {activeTab === "analytics" && (
          <section className="card">
            <h2><span>📊</span> Conversation Dynamics & Metrics</h2>
            {conversation.analytics ? (
              <>
                <div className="analytics-summary-cards">
                  <div className="stat-card">
                    <div className="stat-label">Total Duration</div>
                    <div className="stat-value">{conversation.analytics.total_duration_seconds.toFixed(1)}s</div>
                  </div>
                  <div className="stat-card">
                    <div className="stat-label">Interruption Count</div>
                    <div className="stat-value">{conversation.analytics.interruption_count}</div>
                  </div>
                  <div className="stat-card">
                    <div className="stat-label">Active Speakers</div>
                    <div className="stat-value">{conversation.analytics.speaker_metrics.length}</div>
                  </div>
                </div>

                <h3 style={{ fontSize: "1.1rem", marginBottom: "14px" }}>Speaker Talk-Time Distribution</h3>
                <div className="speakers-metrics-list">
                  {conversation.analytics.speaker_metrics.map((metric, idx) => {
                    const colorIndex = idx % 10;
                    return (
                      <div className="speaker-metric-row" key={metric.speaker_display_name}>
                        <div className="metric-row-header">
                          <div>
                            <strong style={{ fontSize: "1rem", color: `var(--speaker-${colorIndex})` }}>
                              {metric.speaker_display_name}
                            </strong>
                            <span style={{ color: "var(--text-muted)", fontSize: "0.85rem", marginLeft: "12px" }}>
                              {metric.turn_count} turns • {metric.avg_turn_length_seconds.toFixed(1)}s avg • {metric.interruption_count} interruptions
                            </span>
                          </div>
                          <span style={{ fontWeight: 700, fontFamily: "var(--font-mono)" }}>
                            {metric.talk_time_pct.toFixed(1)}% ({metric.talk_time_seconds.toFixed(1)}s)
                          </span>
                        </div>
                        <div className="metric-progress-track">
                          <div
                            className="metric-progress-fill"
                            style={{
                              width: `${metric.talk_time_pct}%`,
                              backgroundColor: `var(--speaker-${colorIndex})`,
                            }}
                          />
                        </div>
                      </div>
                    );
                  })}
                </div>
              </>
            ) : (
              <p style={{ color: "var(--text-muted)" }}>No analytics computed for this conversation.</p>
            )}
          </section>
        )}

        {/* Tab 3: AI Intelligence Summary */}
        {activeTab === "summary" && (
          <section className="card">
            <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: "16px" }}>
              <h2><span>🧠</span> Executive AI Intelligence</h2>
              {summaryDirty && (
                <button className="btn-primary btn-sm" style={{ width: "auto" }} onClick={regenerateSummary} disabled={busy}>
                  {busy ? "Regenerating..." : "Regenerate Summary"}
                </button>
              )}
            </div>

            {summaryDirty && (
              <div className="alert-warning">
                <span>⚠️</span> The transcript has been edited since this summary was created. Click "Regenerate Summary" to update.
              </div>
            )}

            {conversation.summary && (
              <div className="translate-bar">
                <div className="chip-row">
                  <button
                    className={`chip ${activeTranslation === null ? "active" : ""}`}
                    onClick={() => setActiveTranslation(null)}
                  >
                    Original{conversation.summary_language_name ? ` (${conversation.summary_language_name})` : ""}
                  </button>
                  {(conversation.summary_translations ?? []).map((t) => (
                    <button
                      key={t.language}
                      className={`chip ${activeTranslation === t.language ? "active" : ""}`}
                      onClick={() => setActiveTranslation(t.language)}
                    >
                      {t.language_name}
                    </button>
                  ))}
                </div>
                <div className="redetect-row">
                  <span>Translate summary to</span>
                  <select value={translateLang} onChange={(e) => setTranslateLang(e.target.value)} disabled={translating}>
                    <option value="">Choose language…</option>
                    {languages
                      .filter((l) => l.code !== conversation.summary_language)
                      .map((l) => (
                        <option key={l.code} value={l.code}>
                          {languageLabel(l)}
                        </option>
                      ))}
                  </select>
                  <button className="btn-secondary btn-sm" onClick={translateSummary} disabled={!translateLang || translating}>
                    {translating ? "Translating…" : "Translate"}
                  </button>
                </div>
              </div>
            )}

            {conversation.summary ? (
              <>
                <div className="summary-block">
                  <h3>Overview</h3>
                  <div className="summary-overview-box">{shownSummary.overview}</div>
                </div>

                <div className="summary-block">
                  <h3>Key Discussion Points</h3>
                  <ul className="bullet-list">
                    {shownSummary.key_points.map((pt, i) => (
                      <li key={i}>{pt}</li>
                    ))}
                  </ul>
                </div>

                {shownSummary.decisions && shownSummary.decisions.length > 0 && (
                  <div className="summary-block">
                    <h3>Decisions & Agreements</h3>
                    <ul className="bullet-list">
                      {shownSummary.decisions.map((dec, i) => (
                        <li key={i}>{dec}</li>
                      ))}
                    </ul>
                  </div>
                )}

                {shownSummary.action_items && shownSummary.action_items.length > 0 && (
                  <div className="summary-block">
                    <h3>Action Items</h3>
                    <div className="items-grid">
                      {shownSummary.action_items.map((action, i) => (
                        <div className="item-badge-card" key={i}>
                          <span className="item-owner">{action.owner ? `👤 ${action.owner}` : "Unassigned"}</span>
                          <p style={{ fontSize: "0.92rem", color: "#e2e8f0" }}>{action.text}</p>
                        </div>
                      ))}
                    </div>
                  </div>
                )}

                {shownSummary.debate_claims && shownSummary.debate_claims.length > 0 && (
                  <div className="summary-block">
                    <h3>Debate Arguments & Claims</h3>
                    <div className="items-grid">
                      {shownSummary.debate_claims.map((claim, i) => (
                        <div className="item-badge-card" key={i}>
                          <span className="item-owner">🗣️ {claim.speaker}</span>
                          <p style={{ fontSize: "0.92rem", color: "#e2e8f0" }}>{claim.claim}</p>
                        </div>
                      ))}
                    </div>
                  </div>
                )}
              </>
            ) : (
              <div style={{ padding: "28px 20px", background: "rgba(99, 102, 241, 0.08)", border: "1px solid rgba(99, 102, 241, 0.2)", borderRadius: "12px", textAlign: "center" }}>
                <p style={{ color: "var(--text-secondary)", marginBottom: "16px", fontSize: "0.95rem" }}>
                  {conversation.error_message || "The summary is still being generated (usually 10–40 seconds). If it does not appear, click the button to try again."}
                </p>
                <button
                  className="btn-primary"
                  style={{ width: "auto", display: "inline-flex", margin: "0 auto", padding: "10px 24px" }}
                  onClick={regenerateSummary}
                  disabled={busy}
                >
                  {busy ? "Generating AI Summary..." : "⚡ Generate AI Summary Now"}
                </button>
              </div>
            )}
          </section>
        )}

        {/* Tab 4: Export */}
        {/* Tab: Meeting-to-Email */}
        {activeTab === "email" && (
          <section className="glass-card">
            <div className="card-header">
              <h2><span>✉️</span> Meeting-to-Email</h2>
            </div>
            <p style={{ color: "var(--text-secondary)", marginTop: 0 }}>
              Turn this meeting into a ready-to-send follow-up email. You can edit the result before copying it.
            </p>

            <div className="email-grid">
              <div className="field-group">
                <label>Tone</label>
                <select value={emailTone} onChange={(e) => setEmailTone(e.target.value)} disabled={emailBusy}>
                  {EMAIL_TONES.map((t) => (
                    <option key={t.value} value={t.value}>{t.label}</option>
                  ))}
                </select>
              </div>
              <div className="field-group">
                <label>Length</label>
                <select value={emailLength} onChange={(e) => setEmailLength(e.target.value)} disabled={emailBusy}>
                  {EMAIL_LENGTHS.map((t) => (
                    <option key={t.value} value={t.value}>{t.label}</option>
                  ))}
                </select>
              </div>
              <div className="field-group">
                <label>Email language</label>
                <select value={emailLanguage} onChange={(e) => setEmailLanguage(e.target.value)} disabled={emailBusy}>
                  <option value="">Same as the meeting</option>
                  {languages.map((l) => (
                    <option key={l.code} value={l.code}>{languageLabel(l)}</option>
                  ))}
                </select>
              </div>
              <div className="field-group">
                <label>To (optional)</label>
                <input
                  type="text"
                  placeholder="e.g. Team, Priya, Client"
                  maxLength={300}
                  value={emailRecipients}
                  onChange={(e) => setEmailRecipients(e.target.value)}
                />
              </div>
              <div className="field-group">
                <label>Your name (optional)</label>
                <input type="text" maxLength={100} value={emailSender} onChange={(e) => setEmailSender(e.target.value)} />
              </div>
            </div>

            <div className="field-group" style={{ marginTop: 12 }}>
              <label>Extra instructions (optional)</label>
              <input
                type="text"
                placeholder="e.g. Ask everyone to confirm by Friday"
                maxLength={500}
                value={emailExtra}
                onChange={(e) => setEmailExtra(e.target.value)}
              />
            </div>

            <div className="redetect-row">
              <span>Include:</span>
              <label><input type="checkbox" checked={emailKeyPoints} onChange={(e) => setEmailKeyPoints(e.target.checked)} style={{ width: "auto" }} /> Key points</label>
              <label><input type="checkbox" checked={emailDecisions} onChange={(e) => setEmailDecisions(e.target.checked)} style={{ width: "auto" }} /> Decisions</label>
              <label><input type="checkbox" checked={emailActions} onChange={(e) => setEmailActions(e.target.checked)} style={{ width: "auto" }} /> Action items</label>
            </div>

            <button className="btn-primary" style={{ marginTop: 16 }} onClick={generateEmail} disabled={emailBusy}>
              {emailBusy ? "Writing email…" : emailBody ? "Regenerate email" : "Generate email"}
            </button>

            {emailBody && (
              <div className="email-output">
                <div className="field-group">
                  <label>Subject</label>
                  <input type="text" value={emailSubject} onChange={(e) => setEmailSubject(e.target.value)} />
                </div>
                <div className="field-group" style={{ marginTop: 12 }}>
                  <label>Email</label>
                  <textarea rows={16} value={emailBody} onChange={(e) => setEmailBody(e.target.value)} />
                </div>
                <div className="redetect-row">
                  <button className="btn-secondary btn-sm" onClick={() => copyText("subject", emailSubject)}>
                    {copied === "subject" ? "✓ Copied" : "Copy subject"}
                  </button>
                  <button className="btn-secondary btn-sm" onClick={() => copyText("email", emailBody)}>
                    {copied === "email" ? "✓ Copied" : "Copy email"}
                  </button>
                  <button className="btn-secondary btn-sm" onClick={() => copyText("all", `Subject: ${emailSubject}\n\n${emailBody}`)}>
                    {copied === "all" ? "✓ Copied" : "Copy subject + email"}
                  </button>
                  <button className="btn-primary btn-sm" onClick={openInMailApp}>
                    Open in email app
                  </button>
                </div>
                <small style={{ color: "var(--text-muted)" }}>
                  Check names, dates and action items before sending. The AI only uses what was said in the meeting.
                </small>
              </div>
            )}
          </section>
        )}

        {/* Tab: Chat with your meeting */}
        {activeTab === "chat" && (
          <section className="glass-card chat-card">
            <div className="card-header">
              <h2><span>💬</span> Chat with this meeting</h2>
            </div>
            <div className="redetect-row" style={{ marginTop: 0 }}>
              <span>Answer in</span>
              <select value={chatLanguage} onChange={(e) => setChatLanguage(e.target.value)} disabled={chatBusy}>
                <option value="">Same language as my question</option>
                {languages.map((l) => (
                  <option key={l.code} value={l.code}>{languageLabel(l)}</option>
                ))}
              </select>
              {chatMessages.length > 0 && (
                <button className="btn-secondary btn-sm" onClick={clearChat} disabled={chatBusy}>
                  Clear chat
                </button>
              )}
            </div>

            <div className="chat-log">
              {chatMessages.length === 0 && (
                <div className="chat-empty">
                  <p>Ask anything about the meeting. Answers come only from the transcript, with sources you can click.</p>
                  <div className="chip-row">
                    {chatSuggestions.map((q) => (
                      <button key={q} className="chip" onClick={() => sendChat(q)} disabled={chatBusy}>
                        {q}
                      </button>
                    ))}
                  </div>
                </div>
              )}

              {chatMessages.map((m) => (
                <div key={m.id} className={`chat-bubble ${m.role}`}>
                  <div className="chat-text">{m.content}</div>
                  {m.role === "assistant" && m.citations.length > 0 && (
                    <div className="chip-row chat-sources">
                      <span>Sources:</span>
                      {m.citations.map((c) => (
                        <button
                          key={c.index}
                          className="chip"
                          title={c.text}
                          onClick={() => {
                            setActiveTab("transcript");
                            seekTo(c.start_time, c.segment_id);
                          }}
                        >
                          {formatClock(c.start_time)} · {c.speaker}
                        </button>
                      ))}
                    </div>
                  )}
                </div>
              ))}

              {chatBusy && <div className="chat-bubble assistant chat-thinking">Thinking…</div>}
              <div ref={chatEndRef} />
            </div>

            <div className="chat-input-row">
              <textarea
                rows={2}
                placeholder="Ask a question… (Enter to send, Shift+Enter for a new line)"
                value={chatInput}
                maxLength={2000}
                onChange={(e) => setChatInput(e.target.value)}
                onKeyDown={(e) => {
                  if (e.key === "Enter" && !e.shiftKey) {
                    e.preventDefault();
                    void sendChat();
                  }
                }}
                disabled={chatBusy}
              />
              <button className="btn-primary" onClick={() => sendChat()} disabled={chatBusy || !chatInput.trim()}>
                Send
              </button>
            </div>
          </section>
        )}

        {activeTab === "export" && (
          <section className="card">
            <h2><span>💾</span> Export Conversation Data</h2>
            <p style={{ color: "var(--text-secondary)", marginBottom: "20px" }}>
              Download complete conversation records including speaker attribution, timestamps, analytics, and summaries:
            </p>
            <div style={{ display: "flex", gap: "16px", flexWrap: "wrap" }}>
              <button className="btn-primary" style={{ width: "auto" }} onClick={() => downloadExport("text")}>
                📄 Download Formatted Text (.txt)
              </button>
              <button className="btn-secondary" style={{ width: "auto" }} onClick={() => downloadExport("json")}>
                📦 Download Complete JSON (.json)
              </button>
            </div>
          </section>
        )}
      </main>
    );
  }

  // Render History View
  if (view === "history") {
    return (
      <main className="shell">
        <header className="top-header">
          <div className="brand-group">
            <div className="logo-badge">🎙️</div>
            <div className="brand-text">
              <h1>Meeting & Debate Intelligence</h1>
              <span className="brand-sub">Conversation Archive</span>
            </div>
          </div>
          <nav className="nav">
            <button
              className="nav-button"
              onClick={() => {
                if (!busy) {
                  setConversation(null);
                  setFile(null);
                }
                setView("landing");
              }}
            >
              + New Conversation
            </button>
            <button className="nav-button active-nav">History</button>
            {userChip}
          </nav>
        </header>

        <section className="card">
          <h2><span>📂</span> Conversation History</h2>
          {error && <div className="alert-error"><span>⚠️</span> {error}</div>}
          {history.length === 0 && !error && (
            <p style={{ color: "var(--text-muted)", padding: "20px 0" }}>No processed conversations found yet.</p>
          )}
          {history.map((item) => (
            <article className="history-item" key={item.id}>
              <div>
                <h3 className="history-title">{item.title}</h3>
                <div className="history-meta">
                  <span>{new Date(item.created_at).toLocaleString()}</span>
                  <span>•</span>
                  <span>{item.speaker_display_names?.join(", ") || "Speakers pending"}</span>
                  <span>•</span>
                  <span style={{ textTransform: "capitalize", color: item.processing_status === "complete" ? "var(--accent-emerald)" : "var(--accent-amber)" }}>
                    {item.processing_status}
                  </span>
                </div>
              </div>
              <div style={{ display: "flex", gap: "8px" }}>
                {(item.processing_status === "failed" || item.processing_status === "cancelled") && (
                  <button className="btn-secondary btn-sm" onClick={() => retryProcessing(item.id)}>
                    Retry
                  </button>
                )}
                <button className="btn-primary btn-sm" style={{ width: "auto" }} onClick={() => openConversation(item.id)}>
                  Open
                </button>
                <button className="btn-secondary btn-sm" onClick={() => deleteConversation(item.id)}>
                  Delete
                </button>
              </div>
            </article>
          ))}
        </section>
      </main>
    );
  }

  // Landing / Upload Page
  return (
    <main className="shell">
      <header className="top-header">
        <div className="brand-group">
          <div className="logo-badge">🎙️</div>
          <div className="brand-text">
            <h1>Meeting & Debate Intelligence</h1>
            <span className="brand-sub">Local First • AI Powered</span>
          </div>
        </div>
        <nav className="nav">
          <button className="nav-button active-nav">New Conversation</button>
          <button className="nav-button" onClick={showHistory}>
            History
          </button>
          {userChip}
        </nav>
      </header>

      <section className="welcome-banner">
        <h2>Welcome, {user.username} 👋</h2>
        <p>Upload a meeting or debate recording and get speakers, a summary, an email draft and a chat about it.</p>
      </section>

      <section className="hero">
        <div className="hero-pill">⚡ Faster-Whisper & Gemini 1.5 Intelligence</div>
        <h2>Turn voice recordings into structured clarity.</h2>
        <p className="hero-lede">
          Automatic speaker diarization, word-synchronized transcripts, meeting action items, and debate argument extraction.
        </p>
      </section>

      {/* Mode Switcher */}
      <div className="mode-toggle-group">
        <div
          className={`mode-option ${!isDebate ? "active" : ""}`}
          onClick={() => setIsDebate(false)}
        >
          <span className="mode-icon">💼</span>
          <div>
            <div className="mode-title">Meeting Mode</div>
            <div className="mode-desc">Optimized for action items, decisions, and participation distribution.</div>
          </div>
        </div>
        <div
          className={`mode-option ${isDebate ? "active" : ""}`}
          onClick={() => setIsDebate(true)}
        >
          <span className="mode-icon">⚖️</span>
          <div>
            <div className="mode-title">Debate Mode</div>
            <div className="mode-desc">Extracts key claims, arguments per speaker, and resolution agreements.</div>
          </div>
        </div>
      </div>

      <section className="card">
        {/* Browser Recording Option */}
        <div className="recording-panel">
          <div className="recording-info">
            <h3>Record In-Browser Audio</h3>
            <p>Direct microphone recording with zero file conversion required.</p>
          </div>
          <div className="recording-controls">
            {recording ? (
              <>
                <div className="recording-badge">
                  <span className="pulse-dot" />
                  <span>{String(Math.floor(recordSeconds / 60)).padStart(2, "0")}:{String(recordSeconds % 60).padStart(2, "0")}</span>
                </div>
                <button className="record-btn-stop" onClick={stopRecording}>
                  Stop Recording
                </button>
              </>
            ) : (
              <button
                className="record-btn-start"
                onClick={() => {
                  setConsentAction("record");
                  setConsentOpen(true);
                }}
              >
                <span>🔴</span> Start Recording
              </button>
            )}
          </div>
        </div>

        {/* Audio Preview if Recorded */}
        {recordedAudioUrl && (
          <div style={{ background: "rgba(99, 102, 241, 0.08)", border: "1px solid rgba(99, 102, 241, 0.2)", borderRadius: "12px", padding: "14px 18px", marginBottom: "20px", display: "flex", alignItems: "center", justifyContent: "space-between", gap: "16px" }}>
            <div style={{ display: "flex", alignItems: "center", gap: "10px" }}>
              <span style={{ fontSize: "1.2rem" }}>🎵</span>
              <div>
                <strong style={{ fontSize: "0.92rem", display: "block" }}>Recording Ready</strong>
                <span style={{ color: "var(--text-muted)", fontSize: "0.8rem" }}>{file?.name} ({(file ? file.size / 1024 : 0).toFixed(0)} KB)</span>
              </div>
            </div>
            <div style={{ display: "flex", gap: "8px", alignItems: "center" }}>
              <audio src={recordedAudioUrl} controls style={{ height: "36px" }} />
              <button className="btn-secondary btn-sm" onClick={discardRecording}>
                Discard
              </button>
            </div>
          </div>
        )}

        {/* File Upload Dropzone */}
        <label className="dropzone">
          <span className="dropzone-icon">📁</span>
          {file && !recordedAudioUrl ? (
            <div className="file-pill">
              <span>✓ Selected:</span>
              <strong>{file.name}</strong> ({(file.size / (1024 * 1024)).toFixed(2)} MB)
            </div>
          ) : (
            <>
              <strong>Choose an audio/video recording or drag & drop here</strong>
              <span>Audio: WAV, MP3, M4A, WEBM, OGG • Video: MP4 • up to 100 MB</span>
            </>
          )}
          <input
            type="file"
            accept={allowedTypes}
            onChange={(event) => {
              const selected = event.target.files?.[0];
              if (selected) {
                setFile(selected);
                setRecordedAudioUrl(null);
              }
            }}
          />
        </label>

        {/* Optional Form Inputs */}
        <div className="fields-grid">
          <div className="field-group">
            <label>Conversation Title (optional)</label>
            <input
              type="text"
              placeholder={isDebate ? "e.g. Oxford Union Debate on AI" : "e.g. Weekly Product Sync"}
              value={customTitle}
              onChange={(e) => setCustomTitle(e.target.value)}
            />
          </div>
          <div className="field-group">
            <label>Speaker Count Hint (optional)</label>
            <input
              type="number"
              min="1"
              max="10"
              placeholder="Auto-detect"
              value={speakerCount}
              onChange={(e) => setSpeakerCount(e.target.value)}
            />
            <small style={{ color: "var(--text-muted)" }}>
              Tip: for a laptop recording of two people, enter 2.
            </small>
          </div>
          <div className="field-group">
            <label>Meeting Language</label>
            <select value={language} onChange={(e) => setLanguage(e.target.value)}>
              <option value="auto">Auto-detect</option>
              {languages.map((l) => (
                <option key={l.code} value={l.code}>
                  {languageLabel(l)}
                </option>
              ))}
            </select>
            <label style={{ display: "flex", gap: 8, alignItems: "center", marginTop: 8, fontWeight: 400 }}>
              <input
                type="checkbox"
                checked={multilingual}
                onChange={(e) => setMultilingual(e.target.checked)}
                style={{ width: "auto" }}
              />
              Speakers mix languages (e.g. Hindi + English)
            </label>
          </div>
        </div>

        {error && <div className="alert-error"><span>⚠️</span> {error}</div>}

        <p style={{ color: "var(--text-muted)", fontSize: "0.82rem", margin: "14px 0" }}>
          By continuing, you consent to local audio storage and processing via speech-to-text and AI summarization.
        </p>

        <button className="btn-primary" onClick={startProcessing} disabled={busy || recording}>
          {busy ? "Processing conversation..." : "Upload & Analyze Audio"}
        </button>

        {notice && <div className="alert-info" style={{ padding: "12px 16px", borderRadius: 12, background: "rgba(56,189,248,0.12)" }}>ℹ️ {notice}</div>}

        {uploadPct !== null && (
          <div className="stepper-card">
            <p>
              Uploading… {uploadPct}%
              {uploadEta !== null && <> · about {formatDuration(uploadEta)} left</>}
            </p>
            <div className="metric-progress-track">
              <div className="metric-progress-fill" style={{ width: `${uploadPct}%` }} />
            </div>
            <button className="btn-secondary btn-sm" style={{ marginTop: 12 }} onClick={stopProcessing}>
              ■ Cancel upload
            </button>
          </div>
        )}

        {/* Processing Stepper */}
        {busy && uploadPct === null && (
          <div className="stepper-card">
            <div className="stepper">
              {PIPELINE_STEPS.slice(0, 5).map((step, idx) => {
                const isActive = conversation?.processing_status === step;
                const isCompleted = currentStepIndex > idx;
                return (
                  <div key={step} className={`step-item ${isActive ? "active" : ""} ${isCompleted ? "completed" : ""}`}>
                    <div className="step-indicator">
                      {isCompleted ? "✓" : idx + 1}
                    </div>
                    <span className="step-label">{step}</span>
                  </div>
                );
              })}
            </div>

            {/* Time estimate + Stop */}
            {(() => {
              const p = conversation?.progress;
              return (
                <div style={{ marginTop: 16 }}>
                  <div className="metric-progress-track">
                    <div className="metric-progress-fill" style={{ width: `${p?.percent ?? 5}%` }} />
                  </div>
                  <p style={{ marginTop: 8, fontSize: "0.9rem", opacity: 0.9 }}>
                    {stopping || p?.cancel_requested ? (
                      "Stopping…"
                    ) : p && p.remaining_seconds !== null && p.estimated_total_seconds !== null ? (
                      <>
                        ⏱ Elapsed {formatDuration(p.elapsed_seconds)} ·{" "}
                        {p.overrun ? "taking longer than expected, at least " : "about "}
                        <strong>{formatDuration(p.remaining_seconds)}</strong> remaining · total ≈{" "}
                        {formatDuration(p.estimated_total_seconds)}
                        {!p.confident && !p.overrun && " (rough estimate, improves after the first run)"}
                      </>
                    ) : (
                      <>⏱ Elapsed {formatDuration(p?.elapsed_seconds ?? 0)} · estimating time remaining…</>
                    )}
                  </p>
                  <button
                    className="btn-secondary btn-sm"
                    style={{ marginTop: 8 }}
                    onClick={stopProcessing}
                    disabled={stopping || !!p?.cancel_requested}
                  >
                    ■ Stop processing
                  </button>
                </div>
              );
            })()}
          </div>
        )}
      </section>

      {/* Consent Modal */}
      {consentOpen && (
        <div className="modal-backdrop" role="presentation">
          <section className="modal" role="dialog" aria-modal="true">
            <h2>User Consent Required</h2>
            <p>
              Your audio recording is stored securely in your local environment.
              During processing, audio is transcribed and the resulting transcript is analyzed
              by the configured AI service to generate summaries and speaker analytics.
            </p>
            <p>Do you consent to proceed with this operation?</p>
            <div className="modal-actions">
              <button className="btn-secondary" onClick={() => setConsentOpen(false)}>
                Cancel
              </button>
              <button className="btn-primary" style={{ width: "auto" }} onClick={confirmConsent}>
                I Consent & Continue
              </button>
            </div>
          </section>
        </div>
      )}
    </main>
  );
}
