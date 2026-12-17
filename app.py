import os
import re
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv
from google import genai
from google.genai import types
from google.genai.errors import APIError

# =========================
# الإعدادات الأساسية للتطبيق
# =========================
# اسم النموذج المستخدم (يمكن تغييره بسهولة من هنا)
MODEL_NAME = "gemini-3.5-flash-lite"

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
PROMPT_FILE = BASE_DIR / "prompt.txt"

ALL_COURSE_OPTION = "كل المقرر (تحديد تلقائي)"

# أوضاع العمل: الأيقونة + الرسالة التلقائية عند الضغط على كل زر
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

# تحميل متغيرات البيئة من ملف .env
load_dotenv(BASE_DIR / ".env")


def natural_sort_key(path: Path) -> list:
    """ترتيب الملفات ترتيباً رقمياً طبيعياً (مثل section_2 قبل section_10)."""
    parts = re.split(r"(\d+)", path.name.lower())
    return [int(part) if part.isdigit() else part for part in parts]


def extract_section_title(content: str, fallback_name: str) -> str:
    """استخراج عنوان السكشن من أول سطر عنوان يبدأ بعلامة (#)."""
    for line in content.splitlines():
        stripped = line.strip()
        if stripped.startswith("#"):
            title = stripped.lstrip("#").strip()
            if title:
                return title

    # في حال عدم وجود عنوان Markdown، نأخذ أول سطر غير فارغ
    for line in content.splitlines():
        stripped = line.strip()
        if stripped:
            return stripped[:80]

    return fallback_name


@st.cache_data
def load_sections(data_dir_str: str) -> list[dict]:
    """قراءة جميع ملفات السكشنز من مجلد data وتخزينها مؤقتاً."""
    data_path = Path(data_dir_str)
    if not data_path.exists() or not data_path.is_dir():
        return []

    md_files = sorted(data_path.glob("*.md"), key=natural_sort_key)
    sections = []

    for index, file_path in enumerate(md_files, start=1):
        content = file_path.read_text(encoding="utf-8").strip()
        title = extract_section_title(content, file_path.stem)

        # تنسيق اسم العرض في القائمة الجانبية دون تكرار كلمة سكشن
        if title.startswith(("سكشن", "السكشن")):
            display_label = title
        else:
            display_label = f"سكشن {index}: {title}"

        sections.append(
            {
                "number": index,
                "filename": file_path.name,
                "title": title,
                "label": display_label,
                "content": content,
            }
        )

    return sections


@st.cache_data
def load_system_prompt(prompt_path_str: str) -> str:
    """قراءة تعليمات النظام من ملف prompt.txt وتخزينها مؤقتاً."""
    prompt_path = Path(prompt_path_str)
    if not prompt_path.exists():
        return ""
    return prompt_path.read_text(encoding="utf-8").strip()


def inject_rtl_css() -> None:
    """حقن CSS لدعم اللغة العربية (RTL) دون كسر القائمة الجانبية على الموبايل."""
    st.markdown(
        """
        <style>
            @import url('https://fonts.googleapis.com/css2?family=Cairo:wght@400;600;700&display=swap');

            html, body, [class*="css"], .stApp, .stMarkdown, .stTextInput, .stSelectbox, .stRadio, .stButton {
                font-family: 'Cairo', 'Segoe UI', Tahoma, sans-serif !important;
            }

            /* تطبيق RTL على المحتوى الداخلي فقط حتى تعمل القائمة الجانبية بسلاسة على الموبايل */
            div[data-testid="stMainBlockContainer"],
            section[data-testid="stMain"] .block-container,
            div[data-testid="stSidebarUserContent"],
            section[data-testid="stSidebar"] [data-testid="stVerticalBlock"],
            div[data-testid="stChatMessage"],
            div[data-testid="stChatInput"],
            div[data-baseweb="popover"] {
                direction: rtl;
                text-align: right;
            }

            /* تنسيق القوائم والنصوص داخل المحتوى ورسائل الدردشة */
            div[data-testid="stMainBlockContainer"] p,
            div[data-testid="stMainBlockContainer"] li,
            div[data-testid="stMainBlockContainer"] h1,
            div[data-testid="stMainBlockContainer"] h2,
            div[data-testid="stMainBlockContainer"] h3,
            div[data-testid="stChatMessage"] p,
            div[data-testid="stChatMessage"] li,
            div[data-testid="stChatMessage"] h1,
            div[data-testid="stChatMessage"] h2,
            div[data-testid="stChatMessage"] h3 {
                direction: rtl;
                text-align: right;
                line-height: 1.85;
            }

            /* إبقاء المعادلات الرياضية والأكواد من اليسار لليمين حتى لا تتشوه */
            .katex,
            .katex-display,
            code,
            pre {
                direction: ltr !important;
                unicode-bidi: isolate !important;
            }

            .katex-display {
                text-align: center !important;
                overflow-x: auto;
                padding: 0.4rem 0;
            }

            /* تحسين مظهر مربع إدخال الرسالة */
            div[data-testid="stChatInput"] textarea {
                direction: rtl;
                text-align: right;
            }

            /* ضبط حجم العنوان ليناسب شاشة الموبايل */
            @media (max-width: 768px) {
                div[data-testid="stMainBlockContainer"] h1 {
                    font-size: 1.65rem !important;
                }
            }
        </style>
        """,
        unsafe_allow_html=True,
    )


def get_api_key() -> str:
    """قراءة مفتاح API من متغيرات البيئة أو Streamlit Secrets."""
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not api_key:
        try:
            api_key = str(st.secrets.get("GEMINI_API_KEY", "")).strip()
        except Exception:
            api_key = ""

    if not api_key or "ضع_مفتاح" in api_key or "YOUR_API_KEY" in api_key.upper():
        return ""
    return api_key


def build_system_instruction(
    base_prompt: str,
    sections: list[dict],
    selected_scope: str,
    selected_mode: str,
) -> str:
    """تجميع تعليمات النظام مع المرجع المختار ووضع العمل."""
    if selected_scope == ALL_COURSE_OPTION:
        reference_parts = [
            f"=== سكشن {sec['number']} ({sec['title']}) ===\n{sec['content']}"
            for sec in sections
        ]
        reference_text = "\n\n---\n\n".join(reference_parts)
        scope_note = (
            "نطاق المرجع الحالي: كل المقرر (تحديد تلقائي).\n"
            "مطلوب منك تحديد السكشن الأنسب لسؤال الطالب وذكر رقمه وعنوانه بوضوح في بداية الإجابة."
        )
    else:
        chosen = next((sec for sec in sections if sec["label"] == selected_scope), None)
        reference_text = chosen["content"] if chosen else ""
        scope_note = f"نطاق المرجع الحالي: {selected_scope} فقط."

    return (
        f"{base_prompt}\n\n"
        f"==============================\n"
        f"إعدادات الجلسة الحالية:\n"
        f"- {scope_note}\n"
        f"- وضع العمل المختار: {selected_mode}\n"
        f"==============================\n\n"
        f"المرجع النصي المُعتمد:\n"
        f"{reference_text}"
    )


def build_gemini_contents(messages: list[dict]) -> list[types.Content]:
    """تحويل سجل المحادثة إلى الصيغة المطلوبة لمكتبة google-genai."""
    contents = []
    for msg in messages:
        role = "user" if msg["role"] == "user" else "model"
        contents.append(
            types.Content(
                role=role,
                parts=[types.Part.from_text(text=msg["content"])],
            )
        )
    return contents


def format_api_error(error: Exception) -> str:
    """تحويل أخطاء الاتصال وGemini API إلى رسائل عربية واضحة."""
    err_text = str(error).lower()

    if "429" in err_text or "quota" in err_text or "resource_exhausted" in err_text:
        return (
            "تم تجاوز الحد المسموح للاستخدام حاليًا (Quota Exceeded). "
            "انتظر دقيقة واحدة ثم أعد المحاولة، أو راجع حدود حسابك في Google AI Studio."
        )

    if "404" in err_text or "not_found" in err_text or "not found" in err_text:
        return (
            f"النموذج المحدد (`{MODEL_NAME}`) غير متاح حاليًا (Model Not Found). "
            "راجع الاسم الصحيح للنموذج من Google AI Studio ثم حدّث المتغير `MODEL_NAME` في أعلى ملف `app.py`."
        )

    if "401" in err_text or "403" in err_text or "api_key" in err_text or "invalid" in err_text:
        return (
            "مفتاح `GEMINI_API_KEY` غير صحيح أو غير مفعّل. "
            "تأكد من نسخ المفتاح بالكامل داخل إعدادات Secrets دون مسافات."
        )

    if any(word in err_text for word in ["connection", "timeout", "network", "dns", "urlopen"]):
        return (
            "تعذر الاتصال بخدمة Gemini. "
            "تأكد من اتصالك بالإنترنت وأعد المحاولة."
        )

    return f"حدث خطأ غير متوقع أثناء الاتصال بالنموذج:\n\n`{error}`"


def stream_gemini_response(
    api_key: str,
    system_instruction: str,
    messages: list[dict],
):
    """إرسال السجل كاملًا إلى Gemini وإرجاع الرد تدريجيًا (Streaming)."""
    client = genai.Client(api_key=api_key)
    contents = build_gemini_contents(messages)

    response_stream = client.models.generate_content_stream(
        model=MODEL_NAME,
        contents=contents,
        config=types.GenerateContentConfig(
            system_instruction=system_instruction,
            temperature=0.3,
        ),
    )

    for chunk in response_stream:
        if chunk.text:
            yield chunk.text


def render_sidebar(sections: list[dict]) -> tuple[str, str]:
    """رسم الشريط الجانبي بأزرار تفاعلية تبدأ التشغيل فور الضغط عليها."""
    with st.sidebar:
        st.header("إعدادات المذاكرة")

        section_options = [ALL_COURSE_OPTION] + [sec["label"] for sec in sections]
        selected_scope = st.selectbox(
            "اختر نطاق المذاكرة:",
            options=section_options,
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
    """نقطة الدخول الرئيسية لتشغيل التطبيق."""
    st.set_page_config(
        page_title="مساعد مادة الإحصاء",
        page_icon="📊",
        layout="wide",
    )
    inject_rtl_css()

    st.title("📊 المساعد الذكي لمادة الإحصاء")

    # التحقق من وجود مفتاح API
    api_key = get_api_key()
    if not api_key:
        st.error(
            "مفتاح `GEMINI_API_KEY` غير موجود أو ما زال بالقيمة الافتراضية.\n\n"
            "افتح ملف `.env` أو إعدادات Secrets وضع مفتاحك بالشكل التالي:\n"
            "`GEMINI_API_KEY=AIza...` ثم أعد تشغيل التطبيق."
        )
        st.stop()

    # التحقق من وجود ملف تعليمات النظام
    base_prompt = load_system_prompt(str(PROMPT_FILE))
    if not base_prompt:
        st.error(
            "ملف `prompt.txt` غير موجود أو فارغ. "
            "تأكد من وجوده بجوار `app.py` وحفظ التعليمات بداخله."
        )
        st.stop()

    # قراءة ملفات السكشنز والتحقق من وجودها
    sections = load_sections(str(DATA_DIR))
    if not sections:
        st.error(
            "لم يتم العثور على ملفات السكشنز (`.md`) داخل مجلد `data/`.\n\n"
            "ضع ملفات المقرر (`section_01.md` إلى `section_12.md`) داخل مجلد `data` ثم أعد تحميل الصفحة."
        )
        st.stop()

    # تهيئة متغيرات الجلسة قبل رسم الشريط الجانبي
    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "selected_mode" not in st.session_state:
        st.session_state.selected_mode = "شرح"
    if "pending_prompt" not in st.session_state:
        st.session_state.pending_prompt = None

    # رسم الشريط الجانبي
    selected_scope, selected_mode = render_sidebar(sections)
    st.caption(f"**النطاق الحالي:** {selected_scope}  |  **الوضع:** {selected_mode}")

    # عرض سجل المحادثة السابق
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    # استقبال رسالة يدوية أو رسالة تلقائية من أزرار الأوضاع
    user_input = st.chat_input("اكتب سؤالك أو المسألة في الإحصاء هنا...")
    auto_prompt = st.session_state.pop("pending_prompt", None)
    active_prompt = auto_prompt or user_input

    if not active_prompt:
        return

    # عرض وحفظ الرسالة
    st.session_state.messages.append({"role": "user", "content": active_prompt})
    with st.chat_message("user"):
        st.markdown(active_prompt)

    # تجهيز التعليمات والمرجع ثم عرض رد البوت تدريجيًا
    system_instruction = build_system_instruction(
        base_prompt=base_prompt,
        sections=sections,
        selected_scope=selected_scope,
        selected_mode=selected_mode,
    )

    with st.chat_message("assistant"):
        try:
            full_response = st.write_stream(
                stream_gemini_response(
                    api_key=api_key,
                    system_instruction=system_instruction,
                    messages=st.session_state.messages,
                )
            )
            st.session_state.messages.append(
                {"role": "assistant", "content": str(full_response)}
            )
        except (APIError, Exception) as exc:
            # إزالة آخر رسالة مستخدم عند الفشل حتى لا يتعطل ترتيب الأدوار في المحاولة التالية
            st.session_state.messages.pop()
            st.error(format_api_error(exc))


if __name__ == "__main__":
    main()
