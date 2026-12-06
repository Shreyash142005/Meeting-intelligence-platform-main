"use client";

import { useEffect, useRef } from "react";
import { OTP_LENGTH, backspace, isComplete, joinDigits, pasteDigits, setDigit, toDigits } from "./otp";

type Props = {
  value: string;                       // the digits entered so far, e.g. "658"
  onChange: (value: string) => void;
  onComplete?: (code: string) => void; // called when the 6th digit is entered
  disabled?: boolean;
  invalid?: boolean;
  focusSignal?: number;                // change this number to move focus to the first box
};

/** Six boxes, one digit each (like 6 5 8 9 0 7). Supports typing, backspace, arrow keys and paste. */
export default function OtpInput({ value, onChange, onComplete, disabled, invalid, focusSignal }: Props) {
  const refs = useRef<Array<HTMLInputElement | null>>([]);
  const digits = toDigits(value);

  useEffect(() => {
    refs.current[0]?.focus();
  }, [focusSignal]);

  function update(next: string[], focus: number) {
    onChange(joinDigits(next));
    refs.current[focus]?.focus();
    refs.current[focus]?.select();
    if (isComplete(next)) onComplete?.(joinDigits(next));
  }

  return (
    <div className="otp-row" role="group" aria-label="6-digit verification code">
      {digits.map((digit, i) => (
        <input
          key={i}
          ref={(el) => {
            refs.current[i] = el;
          }}
          className={`otp-box${digit ? " filled" : ""}${invalid ? " error" : ""}`}
          type="text"
          inputMode="numeric"
          pattern="[0-9]*"
          maxLength={1}
          autoComplete={i === 0 ? "one-time-code" : "off"}
          aria-label={`Digit ${i + 1} of ${OTP_LENGTH}`}
          value={digit}
          disabled={disabled}
          onFocus={(e) => e.target.select()}
          onChange={(e) => {
            const r = setDigit(digits, i, e.target.value);
            update(r.digits, r.focus);
          }}
          onKeyDown={(e) => {
            if (e.key === "Backspace") {
              e.preventDefault();
              const r = backspace(digits, i);
              update(r.digits, r.focus);
            } else if (e.key === "ArrowLeft" && i > 0) {
              e.preventDefault();
              refs.current[i - 1]?.focus();
            } else if (e.key === "ArrowRight" && i < OTP_LENGTH - 1) {
              e.preventDefault();
              refs.current[i + 1]?.focus();
            }
          }}
          onPaste={(e) => {
            e.preventDefault();
            const r = pasteDigits(digits, i, e.clipboardData.getData("text"));
            update(r.digits, r.focus);
          }}
        />
      ))}
    </div>
  );
}
