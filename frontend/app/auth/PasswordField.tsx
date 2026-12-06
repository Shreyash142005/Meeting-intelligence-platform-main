"use client";

import { useState } from "react";
import { PASSWORD_RULES } from "./passwordRules";

type Props = {
  id: string;
  label: string;
  value: string;
  onChange: (value: string) => void;
  autoComplete: "current-password" | "new-password";
  error?: string | null;
  disabled?: boolean;
  showRules?: boolean;          // live checklist of the password rules
  matchWith?: string;           // shows a "passwords match" hint (for the confirm field)
  placeholder?: string;
};

function EyeIcon({ open }: { open: boolean }) {
  return open ? (
    <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
      <path d="M17.94 17.94A10.07 10.07 0 0 1 12 20c-7 0-11-8-11-8a18.45 18.45 0 0 1 5.06-5.94" />
      <path d="M9.9 4.24A9.12 9.12 0 0 1 12 4c7 0 11 8 11 8a18.5 18.5 0 0 1-2.16 3.19" />
      <path d="M14.12 14.12a3 3 0 1 1-4.24-4.24" />
      <line x1="1" y1="1" x2="23" y2="23" />
    </svg>
  ) : (
    <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
      <path d="M1 12s4-8 11-8 11 8 11 8-4 8-11 8-11-8-11-8z" />
      <circle cx="12" cy="12" r="3" />
    </svg>
  );
}

/** Password input with a show/hide (eye) button. */
export default function PasswordField({
  id, label, value, onChange, autoComplete, error, disabled, showRules, matchWith, placeholder,
}: Props) {
  const [visible, setVisible] = useState(false);

  return (
    <div className="field-group">
      <label htmlFor={id}>{label}</label>
      <div className="password-wrap">
        <input
          id={id}
          type={visible ? "text" : "password"}
          value={value}
          onChange={(e) => onChange(e.target.value)}
          autoComplete={autoComplete}
          placeholder={placeholder}
          disabled={disabled}
          maxLength={128}
          aria-invalid={!!error}
        />
        <button
          type="button"
          className="eye-btn"
          onClick={() => setVisible((v) => !v)}
          aria-label={visible ? "Hide password" : "Show password"}
          aria-pressed={visible}
          title={visible ? "Hide password" : "Show password"}
          tabIndex={0}
        >
          <EyeIcon open={visible} />
        </button>
      </div>

      {showRules && (
        <ul className="rules-list" aria-label="Password rules">
          {PASSWORD_RULES.map((rule) => {
            const ok = rule.test(value);
            return (
              <li key={rule.id} className={ok ? "rule-ok" : "rule-todo"}>
                <span aria-hidden="true">{ok ? "✓" : "○"}</span> {rule.label}
              </li>
            );
          })}
        </ul>
      )}

      {matchWith !== undefined && value.length > 0 && (
        <small className={value === matchWith ? "hint-ok" : "hint-bad"}>
          {value === matchWith ? "✓ Passwords match" : "Passwords do not match yet"}
        </small>
      )}
      {error && <small className="field-error" role="alert">{error}</small>}
    </div>
  );
}
