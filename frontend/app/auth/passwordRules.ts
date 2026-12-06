// Password rules. They mirror the server (backend/app/lib/security.py): the server has the last word.

export type PasswordRule = { id: string; label: string; test: (password: string) => boolean };

export const PASSWORD_RULES: PasswordRule[] = [
  { id: "length", label: "At least 8 characters", test: (p) => p.length >= 8 },
  { id: "upper", label: "One uppercase letter (A-Z)", test: (p) => /[A-Z]/.test(p) },
  { id: "lower", label: "One lowercase letter (a-z)", test: (p) => /[a-z]/.test(p) },
  { id: "number", label: "One number (0-9)", test: (p) => /[0-9]/.test(p) },
  { id: "symbol", label: "One symbol (for example ! @ # $ %)", test: (p) => /[^A-Za-z0-9\s]/.test(p) },
];

export const MAX_PASSWORD_LENGTH = 128;

export function failedPasswordRules(password: string): PasswordRule[] {
  return PASSWORD_RULES.filter((rule) => !rule.test(password));
}

export function isStrongPassword(password: string, username = ""): boolean {
  if (password.length > MAX_PASSWORD_LENGTH) return false;
  if (username.length >= 3 && password.toLowerCase().includes(username.toLowerCase())) return false;
  return failedPasswordRules(password).length === 0;
}

const USERNAME_RE = /^[A-Za-z0-9._-]{3,30}$/;
const EMAIL_RE = /^[^\s@]+@[^\s@]+\.[^\s@]{2,}$/;

export function usernameProblem(username: string): string | null {
  return USERNAME_RE.test(username.trim())
    ? null
    : "Username must be 3-30 characters: letters, numbers, dot, underscore or hyphen.";
}

export function emailProblem(email: string): string | null {
  return EMAIL_RE.test(email.trim()) ? null : "Enter a valid email address.";
}
