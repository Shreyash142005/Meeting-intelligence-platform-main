// Pure helpers behind the six-box OTP input (kept separate so they are easy to test).

export const OTP_LENGTH = 6;

/** "658" -> ["6","5","8","","",""] */
export function toDigits(value: string): string[] {
  const digits = value.replace(/\D/g, "").slice(0, OTP_LENGTH).split("");
  while (digits.length < OTP_LENGTH) digits.push("");
  return digits;
}

export function joinDigits(digits: string[]): string {
  return digits.join("");
}

/** Typing into one box: keeps only the last digit typed ("" if it was not a digit). */
export function setDigit(digits: string[], index: number, typed: string): { digits: string[]; focus: number } {
  const next = [...digits];
  const digit = typed.replace(/\D/g, "").slice(-1);
  next[index] = digit;
  const focus = digit ? Math.min(index + 1, OTP_LENGTH - 1) : index;
  return { digits: next, focus };
}

/** Backspace: clear this box, or step back and clear the previous one when it is already empty. */
export function backspace(digits: string[], index: number): { digits: string[]; focus: number } {
  const next = [...digits];
  if (next[index]) {
    next[index] = "";
    return { digits: next, focus: index };
  }
  const previous = Math.max(0, index - 1);
  next[previous] = "";
  return { digits: next, focus: previous };
}

/** Pasting "658907" (even with spaces or dashes) fills the boxes from `start`. */
export function pasteDigits(digits: string[], start: number, text: string): { digits: string[]; focus: number } {
  const pasted = text.replace(/\D/g, "");
  if (!pasted) return { digits, focus: start };
  const next = [...digits];
  let i = start;
  for (const ch of pasted) {
    if (i >= OTP_LENGTH) break;
    next[i++] = ch;
  }
  return { digits: next, focus: Math.min(i, OTP_LENGTH - 1) };
}

export function isComplete(digits: string[]): boolean {
  return digits.length === OTP_LENGTH && digits.every((d) => /^\d$/.test(d));
}

/** 27 -> "0:27" */
export function formatCountdown(seconds: number): string {
  const s = Math.max(0, Math.ceil(seconds));
  return `${Math.floor(s / 60)}:${String(s % 60).padStart(2, "0")}`;
}
