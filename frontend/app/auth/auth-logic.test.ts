import { describe, expect, it } from "vitest";
import {
  backspace, formatCountdown, isComplete, joinDigits, pasteDigits, setDigit, toDigits,
} from "./otp";
import { emailProblem, failedPasswordRules, isStrongPassword, usernameProblem } from "./passwordRules";

describe("password rules", () => {
  it("accepts a password that has everything", () => {
    expect(isStrongPassword("Abcdef1!")).toBe(true);
    expect(isStrongPassword("Meeting#2026")).toBe(true);
  });

  it("reports exactly which rules are missing", () => {
    expect(failedPasswordRules("abc").map((r) => r.id)).toEqual(["length", "upper", "number", "symbol"]);
    expect(failedPasswordRules("Abcdef1!")).toEqual([]);
  });

  it.each([
    ["Abcde1!", "too short"],
    ["abcdefg1!", "no uppercase"],
    ["ABCDEFG1!", "no lowercase"],
    ["Abcdefgh!", "no number"],
    ["Abcdefg12", "no symbol"],
    ["Abc def1 2", "a space is not a symbol"],
  ])("rejects %s (%s)", (password) => {
    expect(isStrongPassword(password)).toBe(false);
  });

  it("rejects passwords containing the username, and very long ones", () => {
    expect(isStrongPassword("Priya#2026x", "priya")).toBe(false);
    expect(isStrongPassword("Secret#2026x", "priya")).toBe(true);
    expect(isStrongPassword("A1!" + "a".repeat(126))).toBe(false);
  });

  it("validates usernames and emails", () => {
    expect(usernameProblem("amit_k.7")).toBeNull();
    expect(usernameProblem("ab")).not.toBeNull();
    expect(usernameProblem("has space")).not.toBeNull();
    expect(emailProblem("amit@example.com")).toBeNull();
    expect(emailProblem("amit@")).not.toBeNull();
  });
});

describe("six-box OTP input", () => {
  it("starts empty and pads to six boxes", () => {
    expect(toDigits("")).toEqual(["", "", "", "", "", ""]);
    expect(toDigits("65")).toEqual(["6", "5", "", "", "", ""]);
    expect(toDigits("65x89 07999")).toEqual(["6", "5", "8", "9", "0", "7"]);
  });

  it("each box holds one digit and typing moves to the next box", () => {
    let state = { digits: toDigits(""), focus: 0 };
    for (const ch of "658907") {
      state = setDigit(state.digits, state.focus, ch);
    }
    expect(joinDigits(state.digits)).toBe("658907");
    expect(state.focus).toBe(5);                      // stays on the last box
    expect(isComplete(state.digits)).toBe(true);
  });

  it("ignores letters and keeps only the last character typed into a filled box", () => {
    expect(setDigit(toDigits(""), 0, "a")).toEqual({ digits: toDigits(""), focus: 0 });
    expect(setDigit(toDigits("6"), 0, "67").digits[0]).toBe("7");
  });

  it("backspace clears the box, or goes back when the box is already empty", () => {
    expect(backspace(toDigits("65"), 1)).toEqual({ digits: toDigits("6"), focus: 1 });
    expect(backspace(toDigits("65"), 2)).toEqual({ digits: toDigits("6"), focus: 1 });
    expect(backspace(toDigits(""), 0)).toEqual({ digits: toDigits(""), focus: 0 });
  });

  it("pasting a code fills all boxes, ignoring spaces and dashes", () => {
    const result = pasteDigits(toDigits(""), 0, " 658-907 ");
    expect(joinDigits(result.digits)).toBe("658907");
    expect(result.focus).toBe(5);
    expect(pasteDigits(toDigits(""), 0, "abc").digits).toEqual(toDigits(""));
    expect(joinDigits(pasteDigits(toDigits("12"), 2, "3456").digits)).toBe("123456");
  });

  it("is complete only with six digits", () => {
    expect(isComplete(toDigits("65890"))).toBe(false);
    expect(isComplete(toDigits("658907"))).toBe(true);
  });

  it("formats the countdown", () => {
    expect(formatCountdown(30)).toBe("0:30");
    expect(formatCountdown(27.2)).toBe("0:28");
    expect(formatCountdown(0)).toBe("0:00");
    expect(formatCountdown(-5)).toBe("0:00");
    expect(formatCountdown(75)).toBe("1:15");
  });
});
