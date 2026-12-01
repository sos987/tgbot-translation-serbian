import os
import re
import html
import time
import asyncio
from collections import defaultdict, deque

import httpx
from telegram import (Update, ReplyKeyboardMarkup,
                      InlineKeyboardMarkup, InlineKeyboardButton)
from telegram.ext import (ApplicationBuilder, CommandHandler, MessageHandler,
                          filters, ContextTypes)

try:   # needs python-telegram-bot >= 21.7
    from telegram import CopyTextButton
except ImportError:
    CopyTextButton = None

# ---------- Config (from .env via systemd) ----------
TOKEN = os.environ["TG_TOKEN"]
GEMINI_KEY = os.environ["GEMINI_KEY"]
ALLOWED = {int(x) for x in os.environ.get("ALLOWED_IDS", "").split(",") if x.strip()}
OPEN_ACCESS = os.environ.get("OPEN_ACCESS", "0") == "1"   # 1 = anyone can use the bot

# Use names from your own model list (curl .../v1beta/models)
MODELS = ["gemini-flash-lite-latest", "gemini-flash-latest"]
RETRY_CODES = {429, 500, 502, 503, 504}

RATE_LIMIT, RATE_WINDOW = 10, 60   # requests per user per seconds
COPY_BUTTON_MAX = 256              # Telegram limit for copy buttons

PROMPTS = {
    "sr":  "Translate the user's text into Serbian (Latin script). Output only the translation.",
    "en":  "Translate the user's text into English. Output only the translation.",
    "ru":  "Translate the user's text into Russian. Output only the translation.",
    "fix": ("Correct the grammar, spelling and punctuation of the user's text, keeping its language "
            "(Serbian stays in Latin script). Do not translate. "
            "Reply in exactly this format: the corrected text only, then a line containing only ---, "
            "then a short bullet list of the changes made, written in the language of the user's text. "
            "If nothing needs fixing, repeat the text, then ---, then 'No changes needed.'"),
    "auto": ("Translate the user's text: if it is Serbian, translate to English; if it is English "
             "or Russian, translate to Serbian (Latin script). Output only the translation."),
}

# Button label -> mode
MODE_BUTTONS = {
    "🔄 Auto": "auto",
    "🇷🇸 Serbian": "sr",
    "🇬🇧 English": "en",
    "🇷🇺 Russian": "ru",
    "✏️ Fix grammar": "fix",
}
MODE_NAMES = {
    "auto": "Auto (Serbian → English, English/Russian → Serbian)",
    "sr": "Translate to Serbian",
    "en": "Translate to English",
    "ru": "Translate to Russian",
    "fix": "Grammar check",
}
KEYBOARD = ReplyKeyboardMarkup(
    [["🔄 Auto", "✏️ Fix grammar"],
     ["🇷🇸 Serbian", "🇬🇧 English", "🇷🇺 Russian"]],
    resize_keyboard=True,
    is_persistent=True,
)

client = httpx.AsyncClient(timeout=60)
hits = defaultdict(deque)


# ---------- Access control ----------
def allowed(update: Update) -> bool:
    user = update.effective_user
    if user is None:
        return False
    if user.id in ALLOWED:          # whitelisted users are never rate-limited
        return True
    if not OPEN_ACCESS:
        return False
    now = time.time()
    q = hits[user.id]
    while q and now - q[0] > RATE_WINDOW:
        q.popleft()
    if len(q) >= RATE_LIMIT:
        return False
    q.append(now)
    return True


# ---------- Gemini ----------
def make_body(mode: str, text: str) -> dict:
    return {
        "systemInstruction": {"parts": [{"text": PROMPTS[mode]}]},
        "contents": [{"parts": [{"text": text}]}],
        "generationConfig": {
            "temperature": 0.2,
            "maxOutputTokens": 2048,
            "thinkingConfig": {"thinkingBudget": 0},   # no internal reasoning = faster
        },
    }


async def ask(mode: str, text: str) -> str:
    last = "Something went wrong, try again."
    for model in MODELS:
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
        body = make_body(mode, text)   # fresh body per model
        for attempt in range(3):
            try:
                t0 = time.time()
                r = await client.post(url, headers={"x-goog-api-key": GEMINI_KEY}, json=body)
                print(f"Gemini {model} {mode} {r.status_code} {time.time() - t0:.1f}s", flush=True)

                if r.status_code == 400:
                    print(f"Gemini 400: mode={mode} text_len={len(text)} body={r.text[:300]!r}", flush=True)
                    # retry once without thinkingConfig in case this model rejects it
                    if "thinkingConfig" in body["generationConfig"]:
                        del body["generationConfig"]["thinkingConfig"]
                        continue
                    return "Couldn't process this text, try rephrasing it."

                if r.status_code in RETRY_CODES:
                    print("Gemini error body:", r.text[:200], flush=True)
                    last = ("Rate limit reached, try again in a minute."
                            if r.status_code == 429 else "Service busy, try again shortly.")
                    await asyncio.sleep(0.5 * (attempt + 1))   # 0.5s, 1s, 1.5s
                    continue

                r.raise_for_status()
                return r.json()["candidates"][0]["content"]["parts"][0]["text"].strip()

            except (httpx.TimeoutException, httpx.TransportError) as e:
                print("Gemini network error:", model, repr(e), flush=True)
                await asyncio.sleep(0.5 * (attempt + 1))
            except Exception as e:
                print("Gemini error:", model, repr(e), flush=True)
                last = "Something went wrong, try again."
                break   # not retryable, try next model
    return last


# ---------- Output ----------
async def reply(update: Update, text: str):
    for i in range(0, len(text), 4000):   # Telegram limit is 4096 chars
        await update.message.reply_text(text[i:i + 4000], reply_markup=KEYBOARD)


async def reply_fix(update: Update, result: str):
    """Corrected text in tap-to-copy monospace (+ copy button if short), changes below."""
    parts = re.split(r"\n\s*-{3,}\s*\n", result, maxsplit=1)
    if len(parts) == 2:
        corrected, changes = parts[0].strip(), parts[1].strip()
        msg = f"<code>{html.escape(corrected)}</code>"
        if changes:
            msg += "\n\n" + html.escape(changes)
        if corrected and len(msg) <= 4000:
            markup = None
            if CopyTextButton and len(corrected) <= COPY_BUTTON_MAX:
                markup = InlineKeyboardMarkup([[InlineKeyboardButton(
                    "📋 Copy corrected text", copy_text=CopyTextButton(text=corrected))]])
            try:
                await update.message.reply_text(msg, parse_mode="HTML", reply_markup=markup)
                return
            except Exception as e:
                print("reply_fix error:", repr(e), flush=True)
                try:   # retry without the button
                    await update.message.reply_text(msg, parse_mode="HTML")
                    return
                except Exception as e2:
                    print("reply_fix retry error:", repr(e2), flush=True)
    await reply(update, result)   # fallback: plain text (errors, unexpected format, too long)


async def send_result(update: Update, mode: str, result: str):
    if mode == "fix":
        await reply_fix(update, result)
    else:
        await reply(update, result)


# ---------- Telegram handlers ----------
async def announce_mode(update: Update, ctx: ContextTypes.DEFAULT_TYPE, mode: str):
    ctx.user_data["mode"] = mode
    await update.message.reply_text(
        f"Mode: {MODE_NAMES[mode]}\nNow send your text.", reply_markup=KEYBOARD)


def make_cmd(mode):
    async def cmd(update: Update, ctx: ContextTypes.DEFAULT_TYPE):
        if not allowed(update):
            return
        # take everything after the command, keeping line breaks
        parts = (update.message.text or "").split(None, 1)
        text = parts[1].strip() if len(parts) > 1 else ""
        # allow replying to a message with just /en, /sr, ...
        if not text and update.message.reply_to_message:
            text = update.message.reply_to_message.text or ""
        if not text:
            await announce_mode(update, ctx, mode)   # bare command = switch mode
            return
        await update.message.chat.send_action("typing")
        await send_result(update, mode, await ask(mode, text))
    return cmd


async def set_mode(update: Update, ctx: ContextTypes.DEFAULT_TYPE):
    if not allowed(update):
        return
    await announce_mode(update, ctx, MODE_BUTTONS[update.message.text])


async def plain(update: Update, ctx: ContextTypes.DEFAULT_TYPE):
    if not allowed(update) or not update.message.text:
        return
    mode = ctx.user_data.get("mode", "auto")
    await update.message.chat.send_action("typing")
    await send_result(update, mode, await ask(mode, update.message.text))


async def start(update: Update, ctx: ContextTypes.DEFAULT_TYPE):
    if not allowed(update):
        return
    ctx.user_data["mode"] = "auto"
    await update.message.reply_text(
        "Pick a mode with the buttons below, then send text.\n\n"
        "Auto: Serbian → English, English/Russian → Serbian.\n"
        "Commands also work: /sr /en /ru /fix <text>. "
        "A command without text switches the mode. "
        "You can also reply to a message with a command.",
        reply_markup=KEYBOARD,
    )


def main():
    app = ApplicationBuilder().token(TOKEN).build()
    app.add_handler(CommandHandler(["start", "help"], start))
    for m in ("sr", "en", "ru", "fix"):
        app.add_handler(CommandHandler(m, make_cmd(m)))
    # button handler must come before the plain-text handler
    app.add_handler(MessageHandler(filters.Text(list(MODE_BUTTONS)), set_mode))
    app.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, plain))
    app.run_polling()


if __name__ == "__main__":
    main()
