import os
import re
import time
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv
from google import genai
from google.genai import types
from google.genai.errors import APIError

# =========================
# الإعدادات الأساسية للتطبيق
# =========================
# يمكن تغيير النموذج من ملف .env عبر MODEL_NAME دون تعديل الكود
load_dotenv(Path(__file__).resolve().parent / ".env")
MODEL_NAME = os.getenv("MODEL_NAME", "gemini-3.5-flash-lite")

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
PROMPT_FILE = BASE_DIR / "prompt.txt"

ALL_COURSE_OPTION = "كل المقرر (تحديد تلقائي)"
MAX_HISTORY = 12  # عدد الرسائل الأخيرة المرسلة للنموذج (أقل = أسرع وأرخص)
MAX_RETRIES = 2  # إعادة المحاولة عند ضغط الخدمة (429/503) قبل بدء الرد

WORK_MODES = {
    "شرح": {
        "icon": "📖",
        "auto_prompt": "ابدأ بشرح أهم مفاهيم وموضوعات النطاق المختار حاليًا خطوة بخطوة بطريقة منظمة ومبسطة.",
    },
    "مراجعة سريعة": {
        "icon": "⚡",
        "auto_prompt": "قدّم لي مراجعة سريعة ومركّزة لأهم النقاط والتعريفات والقوانين والملاحظات الامتحانية في النطاق المختار حاليًا.",
    },
    "حل مسائل": {
        "icon": "🧮",
        "auto_prompt": "اعرض لي مسألة تطبيقية أو مثالًا نموذجيًا من النطاق المختار حاليًا واشرح خطوات حله بالتفصيل. وإذا كان هذا الجزء نظريًا بلا قوانين، فاعرض سؤالًا تطبيقيًا على مفاهيمه واشرح طريقة حله.",
    },
    "اختبار": {
        "icon": "📝",
        "auto_prompt": "ابدأ اختباري الآن؛ اطرح عليّ سؤالًا واحدًا فقط من النطاق المختار حاليًا وانتظر إجابتي قبل عرض الحل.",
    },
}

RTL_CSS = """
<style>
    @import url('https://fonts.googleapis.com/css2?family=Cairo:wght@400;600;700&display=swap');

    html, body, [class*="css"], .stApp, .stMarkdown, .stTextInput,
    .stSelectbox, .stRadio, .stButton {
        font-family: 'Cairo', 'Segoe UI', Tahoma, sans-serif !important;
    }
    .stApp,
    section[data-testid="stSidebar"],
    div[data-testid="stChatMessage"],
    div[data-testid="stChatInput"] {
        direction: rtl;
        text-align: right;
    }
    div[data-testid="stChatMessage"] p,
    div[data-testid="stChatMessage"] li,
    div[data-testid="stChatMessage"] h1,
    div[data-testid="stChatMessage"] h2,
    div[data-testid="stChatMessage"] h3 {
        direction: rtl;
        text-align: right;
        line-height: 1.85;
    }
    .katex, .katex-display, code, pre {
        direction: ltr !important;
        unicode-bidi: isolate !important;
    }
    .katex-display {
        text-align: center !important;
        overflow-x: auto;
        padding: 0.4rem 0;
    }
    div[data-testid="stChatInput"] textarea {
        direction: rtl;
        text-align: right;
    }
</style>
"""


# =========================
# تحميل البيانات (مع كاش)
# =========================
def natural_sort_key(path: Path) -> list:
    """ترتيب رقمي طبيعي (section_2 قبل section_10)."""
    return [
        int(part) if part.isdigit() else part
        for part in re.split(r"(\d+)", path.name.lower())
    ]


def extract_section_title(content: str, fallback_name: str) -> str:
    """أول عنوان Markdown، أو أول سطر غير فارغ، أو اسم الملف."""
    first_text_line = ""
    for line in content.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        if stripped.startswith("#"):
            title = stripped.lstrip("#").strip()
            if title:
                return title
        elif not first_text_line:
            first_text_line = stripped[:80]
    return first_text_line or fallback_name


def data_signature(data_dir: Path) -> tuple:
    """بصمة الملفات (الاسم + وقت التعديل) لتحديث الكاش تلقائيًا عند تعديل أي سكشن."""
    if not data_dir.is_dir():
        return ()
    return tuple(
        (p.name, p.stat().st_mtime_ns) for p in sorted(data_dir.glob("*.md"))
    )


@st.cache_data(show_spinner=False)
def load_course(data_dir_str: str, signature: tuple) -> tuple[list[dict], str]:
    """يقرأ السكشنز مرة واحدة ويجهّز نص "كل المقرر" جاهزًا (لا يُعاد بناؤه مع كل رسالة)."""
    data_path = Path(data_dir_str)
    if not data_path.is_dir():
        return [], ""

    sections = []
    for index, file_path in enumerate(
        sorted(data_path.glob("*.md"), key=natural_sort_key), start=1
    ):
        content = file_path.read_text(encoding="utf-8").strip()
        title = extract_section_title(content, file_path.stem)
        label = (
            title
            if title.startswith(("سكشن", "السكشن"))
            else f"سكشن {index}: {title}"
        )
        sections.append(
            {
                "number": index,
                "filename": file_path.name,
                "title": title,
                "label": label,
                "content": content,
            }
        )

    all_text = "\n\n---\n\n".join(
        f"=== سكشن {s['number']} ({s['title']}) ===\n{s['content']}"
        for s in sections
    )
    return sections, all_text


@st.cache_data(show_spinner=False)
def load_system_prompt(prompt_path_str: str, mtime: float) -> str:
    path = Path(prompt_path_str)
    return path.read_text(encoding="utf-8").strip() if path.exists() else ""


@st.cache_resource(show_spinner=False)
def get_client(api_key: str) -> genai.Client:
    """عميل واحد يُعاد استخدامه (بدل إنشائه مع كل رسالة)."""
    return genai.Client(api_key=api_key)


def get_api_key() -> str:
    """المفتاح من .env أو من st.secrets (للنشر على Streamlit Cloud)."""
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not api_key:
        try:
            api_key = str(st.secrets.get("GEMINI_API_KEY", "")).strip()
        except Exception:
            api_key = ""
    if not api_key or "ضع_مفتاح" in api_key or "YOUR_API_KEY" in api_key.upper():
        return ""
    return api_key


# =========================
# منطق النموذج
# =========================
def build_system_instruction(
    base_prompt: str,
    sections: list[dict],
    all_text: str,
    selected_scope: str,
    selected_mode: str,
) -> str:
    """
    الجزء الثابت (التعليمات + المرجع) أولًا، وإعدادات الجلسة المتغيرة في آخر النص.
    هذا الترتيب يسمح لـ Gemini بإعادة استخدام الـ implicit cache عند تغيير الوضع،
    فتقل مدة الاستجابة والتكلفة.
    """
    if selected_scope == ALL_COURSE_OPTION:
        reference_text = all_text
        scope_note = (
            "نطاق المرجع الحالي: كل المقرر (تحديد تلقائي).\n"
            "مطلوب منك تحديد السكشن الأنسب لسؤال الطالب وذكر رقمه وعنوانه بوضوح في بداية الإجابة."
        )
    else:
        chosen = next((s for s in sections if s["label"] == selected_scope), None)
        reference_text = chosen["content"] if chosen else ""
        scope_note = f"نطاق المرجع الحالي: {selected_scope} فقط."

    return (
        f"{base_prompt}\n\n"
        f"المرجع النصي المُعتمد:\n{reference_text}\n\n"
        f"==============================\n"
        f"إعدادات الجلسة الحالية:\n"
        f"- {scope_note}\n"
        f"- وضع العمل المختار: {selected_mode}\n"
        f"=============================="
    )


def build_gemini_contents(messages: list[dict]) -> list[types.Content]:
    """آخر MAX_HISTORY رسالة فقط، مع ضمان أن أول رسالة من المستخدم."""
    recent = messages[-MAX_HISTORY:]
    while recent and recent[0]["role"] != "user":
        recent = recent[1:]
    return [
        types.Content(
            role="user" if m["role"] == "user" else "model",
            parts=[types.Part.from_text(text=m["content"])],
        )
        for m in recent
    ]


def stream_gemini_response(api_key: str, system_instruction: str, messages: list[dict]):
    """Streaming مع إعادة محاولة قصيرة عند 429/503 إذا لم يبدأ الرد بعد."""
    client = get_client(api_key)
    contents = build_gemini_contents(messages)
    config = types.GenerateContentConfig(
        system_instruction=system_instruction,
        temperature=0.3,
    )

    for attempt in range(MAX_RETRIES + 1):
        started = False
        try:
            for chunk in client.models.generate_content_stream(
                model=MODEL_NAME, contents=contents, config=config
            ):
                if chunk.text:
                    started = True
                    yield chunk.text
            return
        except APIError as exc:
            retryable = getattr(exc, "code", None) in (429, 503)
            if started or not retryable or attempt == MAX_RETRIES:
                raise
            time.sleep(2**attempt)


def format_api_error(error: Exception) -> str:
    """رسائل خطأ عربية واضحة، اعتمادًا على كود الخطأ أولًا ثم النص."""
    code = getattr(error, "code", None)
    text = str(error).lower()

    if code == 429 or "quota" in text or "resource_exhausted" in text:
        return (
            "تم تجاوز الحد المسموح للاستخدام حاليًا (Quota Exceeded). "
            "انتظر دقيقة ثم أعد المحاولة، أو راجع حدود حسابك في Google AI Studio."
        )
    if code == 404 or "not_found" in text:
        return (
            f"النموذج المحدد (`{MODEL_NAME}`) غير متاح (Model Not Found). "
            "حدّث `MODEL_NAME` في ملف `.env` بالاسم الصحيح من Google AI Studio."
        )
    if code in (401, 403) or "api key" in text or "api_key" in text:
        return (
            "مفتاح `GEMINI_API_KEY` غير صحيح أو غير مفعّل. "
            "تأكد من نسخه بالكامل داخل `.env` دون مسافات أو علامات تنصيص."
        )
    if code == 503:
        return "الخدمة مزدحمة حاليًا. أعد المحاولة بعد لحظات."
    if any(w in text for w in ("connection", "timeout", "network", "dns", "urlopen")):
        return "تعذر الاتصال بخدمة Gemini. تأكد من الإنترنت وأعد المحاولة."
    return f"حدث خطأ غير متوقع أثناء الاتصال بالنموذج:\n\n`{error}`"


# =========================
# الواجهة
# =========================
def render_sidebar(sections: list[dict]) -> tuple[str, str]:
    with st.sidebar:
        st.header("إعدادات المذاكرة")

        selected_scope = st.selectbox(
            "اختر نطاق المذاكرة:",
            options=[ALL_COURSE_OPTION] + [s["label"] for s in sections],
            index=0,
        )

        st.markdown("**اختر وضع العمل (يبدأ تلقائيًا عند الضغط):**")
        for mode_name, cfg in WORK_MODES.items():
            is_active = st.session_state.selected_mode == mode_name
            if st.button(
                f"{cfg['icon']}  {mode_name}",
                key=f"mode_btn_{mode_name}",
                use_container_width=True,
                type="primary" if is_active else "secondary",
            ):
                st.session_state.selected_mode = mode_name
                st.session_state.pending_prompt = cfg["auto_prompt"]
                st.rerun()

        st.divider()

        if st.button("🔄  محادثة جديدة", use_container_width=True):
            st.session_state.messages = []
            st.session_state.pending_prompt = None
            st.rerun()

        st.caption(f"النموذج المستخدم: `{MODEL_NAME}`")
        st.caption(f"عدد السكشنز المحمّلة: {len(sections)}")

    return selected_scope, st.session_state.selected_mode


def main() -> None:
    st.set_page_config(page_title="مساعد مادة الإحصاء", page_icon="📊", layout="wide")
    st.markdown(RTL_CSS, unsafe_allow_html=True)
    st.title("📊 المساعد الذكي لمادة الإحصاء")

    api_key = get_api_key()
    if not api_key:
        st.error(
            "مفتاح `GEMINI_API_KEY` غير موجود أو ما زال بالقيمة الافتراضية.\n\n"
            "افتح ملف `.env` وضع مفتاحك بالشكل التالي:\n"
            "`GEMINI_API_KEY=AIza...` ثم أعد تشغيل التطبيق."
        )
        st.stop()

    prompt_mtime = PROMPT_FILE.stat().st_mtime if PROMPT_FILE.exists() else 0.0
    base_prompt = load_system_prompt(str(PROMPT_FILE), prompt_mtime)
    if not base_prompt:
        st.error(
            "ملف `prompt.txt` غير موجود أو فارغ. "
            "تأكد من وجوده بجوار `app.py` وحفظ التعليمات بداخله."
        )
        st.stop()

    sections, all_text = load_course(str(DATA_DIR), data_signature(DATA_DIR))
    if not sections:
        st.error(
            "لم يتم العثور على ملفات السكشنز (`.md`) داخل مجلد `data/`.\n\n"
            "ضع ملفات المقرر داخل مجلد `data` ثم أعد تحميل الصفحة."
        )
        st.stop()

    st.session_state.setdefault("messages", [])
    st.session_state.setdefault("selected_mode", "شرح")
    st.session_state.setdefault("pending_prompt", None)

    selected_scope, selected_mode = render_sidebar(sections)
    st.caption(f"**النطاق الحالي:** {selected_scope}  |  **الوضع:** {selected_mode}")

    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    user_input = st.chat_input("اكتب سؤالك أو المسألة في الإحصاء هنا...")
    auto_prompt = st.session_state.pop("pending_prompt", None)
    active_prompt = auto_prompt or user_input
    if not active_prompt:
        return

    st.session_state.messages.append({"role": "user", "content": active_prompt})
    with st.chat_message("user"):
        st.markdown(active_prompt)

    system_instruction = build_system_instruction(
        base_prompt, sections, all_text, selected_scope, selected_mode
    )

    with st.chat_message("assistant"):
        try:
            full_response = st.write_stream(
                stream_gemini_response(
                    api_key, system_instruction, st.session_state.messages
                )
            )
            st.session_state.messages.append(
                {"role": "assistant", "content": str(full_response)}
            )
        except Exception as exc:
            # نحذف آخر رسالة مستخدم حتى لا يختل ترتيب الأدوار في المحاولة التالية
            st.session_state.messages.pop()
            st.error(format_api_error(exc))


if __name__ == "__main__":
    main()
