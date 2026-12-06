// Typed calls to the /auth endpoints.
import { API_URL, apiFetch } from "../../lib/api";

export type AuthUser = { id: string; username: string; email: string };

export type Challenge = {
  next: "otp" | "verify_email";
  challenge_id: string;
  purpose: "signup" | "login" | "reset";
  email_masked: string;
  expires_in: number;
  resend_in: number;
};

export type VerifyResult =
  | { purpose: "signup"; status: "verified"; message: string }
  | { purpose: "login"; status: "ok"; token: string; expires_at: string; user: AuthUser }
  | { purpose: "reset"; status: "verified"; reset_token: string; expires_in: number };

export class ApiError extends Error {
  constructor(
    message: string,
    public status: number,
    public code: string,
    public fields?: Record<string, string | string[]>,
    public retryAfter?: number,
    public attemptsLeft?: number,
  ) {
    super(message);
  }
}

async function request<T>(path: string, body?: unknown, method = "POST"): Promise<T> {
  let res: Response;
  try {
    res = await apiFetch(`${API_URL}${path}`, {
      method,
      headers: body === undefined ? undefined : { "Content-Type": "application/json" },
      body: body === undefined ? undefined : JSON.stringify(body),
    });
  } catch {
    throw new ApiError("Cannot reach the server. Is the backend running?", 0, "NETWORK");
  }
  if (res.status === 204) return undefined as T;
  const data = await res.json().catch(() => ({}));
  if (!res.ok) {
    const d = Array.isArray(data?.detail) ? { message: "Please check what you entered." } : (data?.detail ?? data);
    throw new ApiError(
      d?.message || "Something went wrong. Please try again.",
      res.status,
      d?.error || "ERROR",
      d?.fields,
      d?.retry_after_seconds,
      d?.attempts_left,
    );
  }
  return data as T;
}

export const signup = (p: { username: string; email: string; password: string; confirm_password: string }) =>
  request<Challenge>("/auth/signup", p);

export const login = (username: string, password: string) => request<Challenge>("/auth/login", { username, password });

export const verifyOtp = (challengeId: string, otp: string) =>
  request<VerifyResult>("/auth/otp/verify", { challenge_id: challengeId, otp });

export const resendOtp = (challengeId: string) => request<Challenge>("/auth/otp/resend", { challenge_id: challengeId });

export const forgotPassword = (email: string) => request<Challenge>("/auth/password/forgot", { email });

export const resetPassword = (resetToken: string, newPassword: string, confirmPassword: string) =>
  request<{ status: string; message: string }>("/auth/password/reset", {
    reset_token: resetToken,
    new_password: newPassword,
    confirm_password: confirmPassword,
  });

export const fetchMe = () => request<AuthUser>("/auth/me", undefined, "GET");

export const logout = () => request<void>("/auth/logout");
