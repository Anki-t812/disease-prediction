"""Browser-native Voice Assistant component (Web Speech API STT & TTS).

Supports English (en-IN / en-US) and Hindi (hi-IN) with graceful fallbacks
when a browser does not support SpeechRecognition or SpeechSynthesis.
"""
from __future__ import annotations

import html
import json

import streamlit as st


def render_voice_input_widget(language: str = "en"):
    """Render a microphone speech-to-text widget that sends transcripts to chat input."""
    speech_lang = "hi-IN" if str(language).startswith("hi") else "en-IN"
    label_idle = "Tap Mic to Speak (EN/HI)" if speech_lang.startswith("en") else "बोलने के लिए माइक दबाएं"

    widget_html = f"""
    <div id="voice-box" style="
        font-family: Inter, system-ui, sans-serif;
        display: flex; align-items: center; gap: 10px; flex-wrap: wrap;
        padding: 10px 14px; border-radius: 12px;
        background: rgba(99, 102, 241, 0.08);
        border: 1px solid rgba(99, 102, 241, 0.25);
        color: inherit;
    ">
        <button id="mic-btn" type="button" style="
            cursor: pointer; border: none; border-radius: 999px;
            padding: 8px 16px; font-weight: 600; font-size: 13px;
            background: #4f46e5; color: #ffffff;
            display: inline-flex; align-items: center; gap: 6px;
        ">🎤 <span id="mic-label">{html.escape(label_idle)}</span></button>
        <span id="voice-status" style="font-size: 12px; opacity: 0.8;">Ready ({speech_lang})</span>
        <input id="voice-preview" type="text" readonly placeholder="Recognized speech appears here..."
            style="flex: 1; min-width: 190px; padding: 6px 10px; border-radius: 8px;
                   border: 1px solid rgba(148,163,184,0.35); background: rgba(255,255,255,0.06);
                   color: inherit; font-size: 13px;" />
        <button id="copy-btn" type="button" style="
            cursor: pointer; border: 1px solid rgba(148,163,184,0.4); border-radius: 8px;
            padding: 6px 10px; font-size: 12px; background: transparent; color: inherit;
        ">Copy</button>
    </div>
    <script>
    (function() {{
        const btn = document.getElementById("mic-btn");
        const label = document.getElementById("mic-label");
        const status = document.getElementById("voice-status");
        const preview = document.getElementById("voice-preview");
        const copyBtn = document.getElementById("copy-btn");

        const SpeechRecognition = window.SpeechRecognition || window.webkitSpeechRecognition;
        if (!SpeechRecognition) {{
            btn.disabled = true;
            btn.style.opacity = "0.5";
            status.textContent = "SpeechRecognition unsupported in this browser (use Chrome/Edge or type below).";
            return;
        }}

        const rec = new SpeechRecognition();
        rec.lang = {json.dumps(speech_lang)};
        rec.interimResults = true;
        rec.continuous = false;
        let listening = false;

        function pushToStreamlitChat(text) {{
            try {{
                const parentDoc = window.parent.document;
                const box = parentDoc.querySelector('textarea[data-testid="stChatInputTextArea"]');
                if (!box) return false;
                const setter = Object.getOwnPropertyDescriptor(window.HTMLTextAreaElement.prototype, "value").set;
                setter.call(box, text);
                box.dispatchEvent(new Event("input", {{ bubbles: true }}));
                return true;
            }} catch (err) {{
                return false;
            }}
        }}

        btn.addEventListener("click", () => {{
            if (listening) {{
                rec.stop();
                return;
            }}
            listening = true;
            btn.style.background = "#dc2626";
            label.textContent = "Listening...";
            status.textContent = "Speak clearly...";
            rec.start();
        }});

        rec.onresult = (event) => {{
            let transcript = "";
            let isFinal = false;
            for (let i = event.resultIndex; i < event.results.length; i++) {{
                transcript += event.results[i][0].transcript;
                if (event.results[i].isFinal) isFinal = true;
            }}
            preview.value = transcript;
            if (isFinal && transcript.trim()) {{
                const pushed = pushToStreamlitChat(transcript.trim());
                status.textContent = pushed
                    ? "Sent to chat box — press Enter to submit!"
                    : "Captured! Copy and paste into chat.";
            }}
        }};

        rec.onerror = (ev) => {{
            status.textContent = "Mic error: " + ev.error;
        }};

        rec.onend = () => {{
            listening = false;
            btn.style.background = "#4f46e5";
            label.textContent = {json.dumps(label_idle)};
        }};

        copyBtn.addEventListener("click", async () => {{
            if (!preview.value) return;
            try {{
                await navigator.clipboard.writeText(preview.value);
                status.textContent = "Copied transcript!";
            }} catch (e) {{
                preview.select();
                document.execCommand("copy");
                status.textContent = "Copied!";
            }}
        }});
    }})();
    </script>
    """
    st.iframe(widget_html, height=74)


def render_voice_tts(text: str, language: str = "en", enabled: bool = False):
    """Speak the latest assistant reply aloud via Web SpeechSynthesis when enabled."""
    if not enabled or not text:
        return

    speech_lang = "hi-IN" if str(language).startswith("hi") else "en-IN"
    clean_text = (
        text.replace("**", "")
        .replace("*", "")
        .replace("⚠️", "Warning: ")
        .replace("\n", ". ")
    )
    tts_html = f"""
    <script>
    (function() {{
        try {{
            if (!("speechSynthesis" in window)) return;
            window.speechSynthesis.cancel();
            const utter = new SpeechSynthesisUtterance({json.dumps(clean_text[:700])});
            utter.lang = {json.dumps(speech_lang)};
            utter.rate = 1.0;
            window.speechSynthesis.speak(utter);
        }} catch (e) {{}}
    }})();
    </script>
    """
    st.iframe(tts_html, height=1)
