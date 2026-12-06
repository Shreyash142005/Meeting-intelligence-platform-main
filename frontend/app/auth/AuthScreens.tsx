"use client";

import { FormEvent, useEffect, useState } from "react";
import { setToken } from "../../lib/api";
import * as authApi from "./authApi";
import { ApiError, AuthUser, Challenge, VerifyResult } from "./authApi";
import OtpInput from "./OtpInput";
import { formatCountdown, isComplete } from "./otp";
import PasswordField from "./PasswordField";
import { emailProblem, failedPasswordRules, isStrongPassword, usernameProblem } from "./passwordRules";

type Mode = "login" | "login-otp" | "signup" | "signup-otp" | "forgot" | "forgot-otp" | "forgot-new";

type ChallengeState = { challenge: Challenge; expiresAt: number; resendAt: number };

const toState = (challenge: Challenge): ChallengeState => ({
  challenge,
  expiresAt: Date.now() + challenge.expires_in * 1000,
  resendAt: Date.now() + challenge.resend_in * 1000,
});

// ---------------------------------------------------------------------------
// The six-box OTP step shared by signup, login and password reset
// ---------------------------------------------------------------------------
function OtpStep(props: {
  state: ChallengeState;
  title: string;
  verifyLabel: string;
  onVerified: (result: VerifyResult) => void;
  onResent: (challenge: Challenge) => void;
  onBack: () => void;
}) {
  const { state, title, verifyLabel, onVerified, onResent, onBack } = props;
  const [code, setCode] = useState("");
  const [now, setNow] = useState(Date.now());
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const [info, setInfo] = useState("");
  const [focusSignal, setFocusSignal] = useState(0);

  useEffect(() => {
    const timer = setInterval(() => setNow(Date.now()), 250);
    return () => clearInterval(timer);
  }, []);

  const secondsLeft = (state.expiresAt - now) / 1000;
  const expired = secondsLeft <= 0;
  const resendIn = Math.ceil((state.resendAt - now) / 1000);
  const percent = Math.max(0, Math.min(100, (secondsLeft / state.challenge.expires_in) * 100));

  async function verify(value: string) {
    if (busy || expired || !isComplete(value.split(""))) return;
    setBusy(true);
    setError("");
    try {
      onVerified(await authApi.verifyOtp(state.challenge.challenge_id, value));
    } catch (caught) {
      setError(caught instanceof ApiError ? caught.message : "Could not verify the code.");
      setCode("");
      setFocusSignal((n) => n + 1);
    } finally {
      setBusy(false);
    }
  }

  async function resend() {
    if (busy || resendIn > 0) return;
    setBusy(true);
    setError("");
    setInfo("");
    try {
      onResent(await authApi.resendOtp(state.challenge.challenge_id));
      setCode("");
      setInfo(`A new code was sent to ${state.challenge.email_masked}.`);
      setFocusSignal((n) => n + 1);
    } catch (caught) {
      setError(caught instanceof ApiError ? caught.message : "Could not send a new code.");
    } finally {
      setBusy(false);
    }
  }

  return (
    <div className="otp-step">
      <h2>{title}</h2>
      <p className="auth-sub">
        Enter the 6-digit code we sent to <strong>{state.challenge.email_masked}</strong>.
      </p>

      <OtpInput
        value={code}
        onChange={(v) => {
          setCode(v);
          setError("");
        }}
        onComplete={verify}
        disabled={busy}
        invalid={!!error}
        focusSignal={focusSignal}
      />

      <div className="otp-timer" aria-live="polite">
        {expired ? (
          <span className="timer-expired">Code expired. Press “Resend OTP” to get a new one.</span>
        ) : (
          <>
            Code expires in <strong>{formatCountdown(secondsLeft)}</strong>
          </>
        )}
      </div>
      <div className="timer-bar" aria-hidden="true">
        <div className={expired ? "timer-fill expired" : "timer-fill"} style={{ width: `${percent}%` }} />
      </div>

      {error && <div className="alert-error" role="alert">{error}</div>}
      {info && !error && <div className="alert-success">{info}</div>}

      <button
        className="btn-primary"
        onClick={() => verify(code)}
        disabled={busy || expired || !isComplete(code.split(""))}
      >
        {busy ? "Verifying…" : verifyLabel}
      </button>

      <div className="auth-links">
        <button className="link-btn" onClick={resend} disabled={busy || resendIn > 0}>
          {resendIn > 0 ? `Resend OTP in ${resendIn}s` : "Resend OTP"}
        </button>
        <button className="link-btn" onClick={onBack} disabled={busy}>
          ← Back
        </button>
      </div>
      <small className="auth-hint">Did not get the email? Check your spam folder, then use Resend OTP.</small>
    </div>
  );
}

// ---------------------------------------------------------------------------
// Login / Signup / Reset password
// ---------------------------------------------------------------------------
export default function AuthScreens({ onAuthenticated }: { onAuthenticated: (user: AuthUser) => void }) {
  const [mode, setMode] = useState<Mode>("login");
  const [busy, setBusy] = useState(false);
  const [notice, setNotice] = useState("");
  const [formError, setFormError] = useState("");
  const [errors, setErrors] = useState<Record<string, string>>({});
  const [ch, setCh] = useState<ChallengeState | null>(null);
  const [resetToken, setResetToken] = useState("");

  const [loginUser, setLoginUser] = useState("");
  const [loginPass, setLoginPass] = useState("");
  const [suName, setSuName] = useState("");
  const [suEmail, setSuEmail] = useState("");
  const [suPass, setSuPass] = useState("");
  const [suConfirm, setSuConfirm] = useState("");
  const [fgEmail, setFgEmail] = useState("");
  const [newPass, setNewPass] = useState("");
  const [newConfirm, setNewConfirm] = useState("");

  useEffect(() => {
    // set by the main page when a login expired ("Please log in again")
    const stored = sessionStorage.getItem("mi_notice");
    if (stored) {
      setNotice(stored);
      sessionStorage.removeItem("mi_notice");
    }
  }, []);

  /** Editing a field removes that field's old error straight away. */
  const edit = (field: string, set: (value: string) => void) => (value: string) => {
    set(value);
    setErrors((prev) => {
      if (!prev[field]) return prev;
      const { [field]: _removed, ...rest } = prev;
      return rest;
    });
    setFormError("");
  };

  function go(next: Mode, message = "") {
    setMode(next);
    setNotice(message);
    setFormError("");
    setErrors({});
  }

  function showApiError(caught: unknown) {
    if (caught instanceof ApiError) {
      const fe: Record<string, string> = {};
      for (const [key, value] of Object.entries(caught.fields ?? {})) {
        fe[key] = Array.isArray(value) ? value.join(" • ") : value;
      }
      setErrors(fe);
      setFormError(Object.keys(fe).length ? "" : caught.message);
    } else {
      setFormError("Something went wrong. Please try again.");
    }
  }

  // ---------------- login
  async function submitLogin(e: FormEvent) {
    e.preventDefault();
    if (!loginUser.trim() || !loginPass) {
      setFormError("Enter your username and password.");
      return;
    }
    setBusy(true);
    setFormError("");
    setNotice("");
    try {
      const challenge = await authApi.login(loginUser.trim(), loginPass);
      setCh(toState(challenge));
      if (challenge.next === "verify_email") {
        go("signup-otp", "Your email is not verified yet. We sent you a code to verify it first.");
      } else {
        go("login-otp");
      }
    } catch (caught) {
      showApiError(caught);
    } finally {
      setBusy(false);
    }
  }

  function loginVerified(result: VerifyResult) {
    if (result.purpose === "login") {
      setToken(result.token);
      onAuthenticated(result.user);
    }
  }

  // ---------------- signup
  async function submitSignup(e: FormEvent) {
    e.preventDefault();
    const fe: Record<string, string> = {};
    const u = usernameProblem(suName);
    if (u) fe.username = u;
    const m = emailProblem(suEmail);
    if (m) fe.email = m;
    if (!isStrongPassword(suPass, suName.trim())) {
      const missing = failedPasswordRules(suPass).map((r) => r.label);
      fe.password = missing.length ? `Still needed: ${missing.join(", ")}.` : "Choose a different password.";
    }
    if (suPass !== suConfirm) fe.confirm_password = "Passwords do not match.";
    setErrors(fe);
    if (Object.keys(fe).length) return;

    setBusy(true);
    setFormError("");
    try {
      const challenge = await authApi.signup({
        username: suName.trim(), email: suEmail.trim(), password: suPass, confirm_password: suConfirm,
      });
      setCh(toState(challenge));
      go("signup-otp");
    } catch (caught) {
      showApiError(caught);
    } finally {
      setBusy(false);
    }
  }

  function signupVerified(result: VerifyResult) {
    if (result.purpose !== "signup") return;
    setLoginUser(suName.trim() || loginUser);
    setLoginPass("");
    setSuPass("");
    setSuConfirm("");
    setCh(null);
    go("login", "✓ Email verified. Your account is ready: please log in.");
  }

  // ---------------- forgot / reset password
  async function submitForgot(e: FormEvent) {
    e.preventDefault();
    const problem = emailProblem(fgEmail);
    if (problem) {
      setErrors({ email: problem });
      return;
    }
    setBusy(true);
    setFormError("");
    setErrors({});
    try {
      const challenge = await authApi.forgotPassword(fgEmail.trim());
      setCh(toState(challenge));
      go("forgot-otp");
    } catch (caught) {
      showApiError(caught);
    } finally {
      setBusy(false);
    }
  }

  function forgotVerified(result: VerifyResult) {
    if (result.purpose === "reset") {
      setResetToken(result.reset_token);
      go("forgot-new");
    }
  }

  async function submitNewPassword(e: FormEvent) {
    e.preventDefault();
    const fe: Record<string, string> = {};
    if (!isStrongPassword(newPass)) {
      const missing = failedPasswordRules(newPass).map((r) => r.label);
      fe.password = missing.length ? `Still needed: ${missing.join(", ")}.` : "Choose a different password.";
    }
    if (newPass !== newConfirm) fe.confirm_password = "Passwords do not match.";
    setErrors(fe);
    if (Object.keys(fe).length) return;

    setBusy(true);
    setFormError("");
    try {
      await authApi.resetPassword(resetToken, newPass, newConfirm);
      setNewPass("");
      setNewConfirm("");
      setResetToken("");
      setCh(null);
      go("login", "✓ Password changed. Please log in with your new password.");
    } catch (caught) {
      if (caught instanceof ApiError && caught.code === "RESET_EXPIRED") {
        go("forgot", caught.message);
      } else {
        showApiError(caught);
      }
    } finally {
      setBusy(false);
    }
  }

  // ---------------- screens
  return (
    <main className="auth-shell">
      <div className="auth-brand">
        <div className="logo-badge">🎙️</div>
        <div>
          <h1>Meeting & Debate Intelligence</h1>
          <span className="brand-sub">Speaker Diarization & Insights</span>
        </div>
      </div>

      <section className="glass-card auth-card">
        {notice && <div className="alert-success" role="status">{notice}</div>}

        {mode === "login" && (
          <form onSubmit={submitLogin} noValidate>
            <h2>Log in</h2>
            <p className="auth-sub">Enter your username and password. We will email you a code to finish logging in.</p>
            <div className="field-group">
              <label htmlFor="login-username">Username</label>
              <input id="login-username" type="text" autoComplete="username" value={loginUser}
                onChange={(e) => setLoginUser(e.target.value)} disabled={busy} autoFocus />
            </div>
            <PasswordField id="login-password" label="Password" value={loginPass} onChange={setLoginPass}
              autoComplete="current-password" disabled={busy} />
            {formError && <div className="alert-error" role="alert">{formError}</div>}
            <button className="btn-primary" type="submit" disabled={busy}>{busy ? "Checking…" : "Log in"}</button>
            <div className="auth-links">
              <button type="button" className="link-btn" onClick={() => go("forgot")}>Forgot password?</button>
              <button type="button" className="link-btn" onClick={() => go("signup")}>Create an account</button>
            </div>
          </form>
        )}

        {mode === "login-otp" && ch && (
          <OtpStep state={ch} title="Verify it’s you" verifyLabel="Verify & log in"
            onVerified={loginVerified} onResent={(c) => setCh(toState(c))} onBack={() => go("login")} />
        )}

        {mode === "signup" && (
          <form onSubmit={submitSignup} noValidate>
            <h2>Create your account</h2>
            <p className="auth-sub">We will email a 6-digit code to confirm your email address.</p>
            <div className="field-group">
              <label htmlFor="su-username">Username</label>
              <input id="su-username" type="text" autoComplete="username" value={suName} maxLength={30}
                onChange={(e) => edit("username", setSuName)(e.target.value)} disabled={busy} autoFocus />
              {errors.username && <small className="field-error" role="alert">{errors.username}</small>}
            </div>
            <div className="field-group">
              <label htmlFor="su-email">Email</label>
              <input id="su-email" type="email" autoComplete="email" value={suEmail} maxLength={254}
                onChange={(e) => edit("email", setSuEmail)(e.target.value)} disabled={busy} />
              {errors.email && <small className="field-error" role="alert">{errors.email}</small>}
            </div>
            <PasswordField id="su-password" label="Password" value={suPass} onChange={edit("password", setSuPass)}
              autoComplete="new-password" disabled={busy} showRules error={errors.password} />
            <PasswordField id="su-confirm" label="Confirm password" value={suConfirm} onChange={edit("confirm_password", setSuConfirm)}
              autoComplete="new-password" disabled={busy} matchWith={suPass} error={errors.confirm_password} />
            {formError && <div className="alert-error" role="alert">{formError}</div>}
            <button className="btn-primary" type="submit" disabled={busy}>{busy ? "Sending code…" : "Sign up"}</button>
            <div className="auth-links">
              <button type="button" className="link-btn" onClick={() => go("login")}>Already have an account? Log in</button>
            </div>
          </form>
        )}

        {mode === "signup-otp" && ch && (
          <OtpStep state={ch} title="Verify your email" verifyLabel="Verify email"
            onVerified={signupVerified} onResent={(c) => setCh(toState(c))} onBack={() => go("signup")} />
        )}

        {mode === "forgot" && (
          <form onSubmit={submitForgot} noValidate>
            <h2>Reset your password</h2>
            <p className="auth-sub">Enter the email you signed up with. We will send you a code.</p>
            <div className="field-group">
              <label htmlFor="fg-email">Email</label>
              <input id="fg-email" type="email" autoComplete="email" value={fgEmail}
                onChange={(e) => edit("email", setFgEmail)(e.target.value)} disabled={busy} autoFocus />
              {errors.email && <small className="field-error" role="alert">{errors.email}</small>}
            </div>
            {formError && <div className="alert-error" role="alert">{formError}</div>}
            <button className="btn-primary" type="submit" disabled={busy}>{busy ? "Sending code…" : "Send OTP"}</button>
            <div className="auth-links">
              <button type="button" className="link-btn" onClick={() => go("login")}>← Back to log in</button>
            </div>
          </form>
        )}

        {mode === "forgot-otp" && ch && (
          <OtpStep state={ch} title="Enter the code" verifyLabel="Verify code"
            onVerified={forgotVerified} onResent={(c) => setCh(toState(c))} onBack={() => go("forgot")} />
        )}

        {mode === "forgot-new" && (
          <form onSubmit={submitNewPassword} noValidate>
            <h2>Choose a new password</h2>
            <p className="auth-sub">Email verified. Set your new password below.</p>
            <PasswordField id="np-password" label="New password" value={newPass} onChange={edit("password", setNewPass)}
              autoComplete="new-password" disabled={busy} showRules error={errors.password} />
            <PasswordField id="np-confirm" label="Confirm new password" value={newConfirm} onChange={edit("confirm_password", setNewConfirm)}
              autoComplete="new-password" disabled={busy} matchWith={newPass} error={errors.confirm_password} />
            {formError && <div className="alert-error" role="alert">{formError}</div>}
            <button className="btn-primary" type="submit" disabled={busy}>{busy ? "Saving…" : "Change password"}</button>
          </form>
        )}
      </section>
    </main>
  );
}
