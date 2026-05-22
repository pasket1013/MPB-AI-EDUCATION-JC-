"""멀티유저/멀티세션 Supabase RAG Streamlit 앱 (user 테이블 로그인, chat_sessions/chat_messages)."""

from __future__ import annotations

import json
import logging
import os
import re
import tempfile
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import bcrypt
import streamlit as st
from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain_core.documents import Document
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from supabase import Client, create_client

# ---------------------------------------------------------------------------
# Paths & environment
# ---------------------------------------------------------------------------
REPO_ROOT = Path(__file__).resolve().parents[2]
ENV_PATH = REPO_ROOT / ".env"
LOGO_PATH = REPO_ROOT / "logo.png"

load_dotenv(dotenv_path=ENV_PATH)


def _config_value(key: str) -> str:
    """Streamlit Cloud `st.secrets` 우선, 없으면 환경 변수."""
    try:
        sec = getattr(st, "secrets", None)
        if sec is not None and key in sec:
            val = sec[key]
            return str(val).strip() if val is not None else ""
    except (FileNotFoundError, RuntimeError, KeyError):
        pass
    return os.getenv(key, "").strip()


# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
def _resolve_log_dir() -> Path:
    """로그 디렉터리. Streamlit Cloud 등 소스 트리가 읽기 전용이면 tempfile로 폴백.

    `MULTIUSERS_LOG_DIR` 환경 변수가 있으면 해당 경로를 우선 사용합니다.
    """
    override = os.getenv("MULTIUSERS_LOG_DIR", "").strip()
    if override:
        p = Path(override).expanduser()
        p.mkdir(parents=True, exist_ok=True)
        return p
    preferred = REPO_ROOT / "logs"
    try:
        preferred.mkdir(parents=True, exist_ok=True)
        return preferred
    except (PermissionError, OSError):
        fallback = Path(tempfile.gettempdir()) / "multiusers_logs"
        fallback.mkdir(parents=True, exist_ok=True)
        return fallback


def _setup_logging() -> logging.Logger:
    log_dir = _resolve_log_dir()
    log_name = f"multiusers_{datetime.now().strftime('%Y%m%d')}.log"
    log_path = log_dir / log_name
    root = logging.getLogger()
    if not root.handlers:
        fmt = logging.Formatter("%(asctime)s [%(levelname)s] %(name)s: %(message)s")
        fh = logging.FileHandler(log_path, encoding="utf-8")
        fh.setLevel(logging.WARNING)
        fh.setFormatter(fmt)
        root.addHandler(fh)
        root.setLevel(logging.WARNING)
    for name in ("httpx", "httpcore", "openai", "langchain_openai"):
        logging.getLogger(name).setLevel(logging.WARNING)
    return logging.getLogger("multiusers")


logger = _setup_logging()

# ---------------------------------------------------------------------------
# Prompts (ref.py / multiref.py 정렬)
# ---------------------------------------------------------------------------
ANSWER_STYLE_SYSTEM = """당신은 친절하고 공손한 AI 어시스턴트입니다.

답변 규칙:
- 반드시 마크다운 헤딩(# ## ###)으로 구조화하세요. 주요 주제는 #, 세부는 ##, 구체 설명은 ###.
- 서술형으로 완전한 문장을 사용하고 존댓말로 작성하세요.
- 구분선(---, ===, ___)은 사용하지 마세요.
- 취소선(~~텍스트~~)은 사용하지 마세요.
- 참조 표시, 각주, 출처 문구, URL 인용 문장은 넣지 마세요.
"""


def remove_separators(text: str) -> str:
    out = re.sub(r"~~([^~]*)~~", r"\1", text)
    out = re.sub(r"(?m)^\s*-{3,}\s*$", "", out)
    out = re.sub(r"(?m)^\s*={3,}\s*$", "", out)
    out = re.sub(r"(?m)^\s*_{3,}\s*$", "", out)
    out = re.sub(r"\n{3,}", "\n\n", out)
    return out.strip()


def _format_memory_block(messages: list[dict[str, str]], max_items: int = 50) -> str:
    tail = messages[-max_items:] if len(messages) > max_items else messages
    lines: list[str] = []
    for m in tail:
        role = m.get("role", "")
        content = (m.get("content") or "").strip()
        if not content:
            continue
        prefix = "사용자" if role == "user" else "어시스턴트"
        lines.append(f"{prefix}: {content}")
    return "\n".join(lines)


def _build_rag_messages(
    question: str,
    context: str,
    memory_text: str,
) -> list[SystemMessage | HumanMessage]:
    sys = f"""{ANSWER_STYLE_SYSTEM}

아래 [대화 맥락]과 [참고 문서]를 활용해 답하세요. 참고 문서에 없는 내용은 추측하지 말고 한계를 밝히세요.
[대화 맥락]
{memory_text or "(없음)"}

[참고 문서]
{context}
"""
    return [SystemMessage(content=sys), HumanMessage(content=question)]


def _generate_followup_section(llm: ChatOpenAI, user_q: str, answer: str) -> str:
    trimmed = answer[:8000]
    prompt = (
        "다음 사용자 질문과 답변을 바탕으로, 이어서 물어볼 만한 후속 질문을 한국어로 정확히 3개만 작성하세요.\n"
        "형식:\n1. ...\n2. ...\n3. ...\n"
        "설명 문장이나 다른 텍스트는 출력하지 마세요.\n\n"
        f"[사용자 질문]\n{user_q}\n\n[답변]\n{trimmed}"
    )
    try:
        out = llm.invoke([HumanMessage(content=prompt)])
        raw = getattr(out, "content", str(out)) or ""
    except Exception as exc:  # noqa: BLE001
        logger.warning("Follow-up generation failed: %s", exc)
        return ""
    raw = remove_separators(str(raw))
    if not raw.strip():
        return ""
    return f"\n\n### 💡 다음에 물어볼 수 있는 질문들\n\n{raw.strip()}\n"


def _generate_session_title(llm: ChatOpenAI, user_q: str, assistant_a: str) -> str:
    prompt = (
        "다음은 한 대화의 첫 질문과 첫 답변입니다. 이 대화를 대표하는 짧은 세션 제목을 한국어로 "
        "최대 40자 이내 한 줄로만 출력하세요. 따옴표나 접두어 없이 제목만 출력하세요.\n\n"
        f"[질문]\n{user_q}\n\n[답변]\n{assistant_a[:4000]}"
    )
    try:
        out = llm.invoke([HumanMessage(content=prompt)])
        title = str(getattr(out, "content", str(out)) or "").strip()
        title = re.sub(r"^[\"']|[\"']$", "", title).strip()
        return title[:200] if title else "새 세션"
    except Exception as exc:  # noqa: BLE001
        logger.warning("Title generation failed: %s", exc)
        return "새 세션"


# ---------------------------------------------------------------------------
# 비밀번호 (평문 저장 금지)
# ---------------------------------------------------------------------------
def _hash_password(plain: str) -> str:
    return bcrypt.hashpw(plain.encode("utf-8"), bcrypt.gensalt()).decode("ascii")


def _verify_password(plain: str, password_hash: str) -> bool:
    try:
        return bcrypt.checkpw(plain.encode("utf-8"), password_hash.encode("ascii"))
    except (ValueError, TypeError):
        return False


# ---------------------------------------------------------------------------
# Supabase & LLM
# ---------------------------------------------------------------------------
def _make_supabase(sb_url: str, sb_anon: str) -> Client | None:
    try:
        return create_client(sb_url, sb_anon)
    except Exception as exc:  # noqa: BLE001
        logger.warning("Supabase client error: %s", exc)
        return None


def _make_llm(openai_key: str) -> ChatOpenAI:
    return ChatOpenAI(
        model="gpt-4o-mini",
        temperature=0.7,
        api_key=openai_key,
    )


def _make_embeddings(openai_key: str) -> OpenAIEmbeddings:
    return OpenAIEmbeddings(
        model="text-embedding-3-small",
        api_key=openai_key,
    )


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _register_user(supabase: Client, login_id: str, password: str) -> tuple[bool, str]:
    lid = login_id.strip()
    if len(lid) < 2:
        return False, "로그인 ID는 2자 이상이어야 합니다."
    if len(password) < 4:
        return False, "비밀번호는 4자 이상이어야 합니다."
    ph = _hash_password(password)
    try:
        supabase.table("user").insert({"login_id": lid, "password_hash": ph}).execute()
        return True, "회원가입이 완료되었습니다. 로그인해 주세요."
    except Exception as exc:  # noqa: BLE001
        err = str(exc).lower()
        if "unique" in err or "duplicate" in err:
            return False, "이미 사용 중인 로그인 ID입니다."
        logger.warning("register failed: %s", exc)
        return False, f"회원가입 실패: {exc}"


def _login_user(supabase: Client, login_id: str, password: str) -> tuple[str | None, str]:
    lid = login_id.strip()
    if not lid or not password:
        return None, "로그인 ID와 비밀번호를 입력해 주세요."
    try:
        res = supabase.table("user").select("id,password_hash").eq("login_id", lid).limit(1).execute()
        rows = res.data or []
        if not rows:
            return None, "로그인 정보가 올바르지 않습니다."
        row = rows[0]
        uid = str(row["id"])
        ph = row.get("password_hash") or ""
        if not _verify_password(password, ph):
            return None, "로그인 정보가 올바르지 않습니다."
        return uid, ""
    except Exception as exc:  # noqa: BLE001
        logger.warning("login failed: %s", exc)
        return None, f"로그인 처리 중 오류: {exc}"


def _fetch_sessions(supabase: Client, user_id: str) -> list[dict[str, Any]]:
    res = (
        supabase.table("chat_sessions")
        .select("id,title,created_at")
        .eq("user_id", user_id)
        .order("created_at", desc=True)
        .execute()
    )
    return list(res.data or [])


def _insert_session(supabase: Client, user_id: str, title: str) -> str:
    sid = str(uuid.uuid4())
    supabase.table("chat_sessions").insert(
        {"id": sid, "user_id": user_id, "title": title}
    ).execute()
    return sid


def _update_session_title(supabase: Client, user_id: str, session_id: str, title: str) -> None:
    supabase.table("chat_sessions").update({"title": title, "updated_at": _now_iso()}).eq(
        "id", session_id
    ).eq("user_id", user_id).execute()


def _load_messages_for_session(
    supabase: Client, user_id: str, session_id: str
) -> list[dict[str, str]]:
    res = (
        supabase.table("chat_messages")
        .select("role,content,created_at")
        .eq("session_id", session_id)
        .eq("user_id", user_id)
        .order("created_at", desc=False)
        .execute()
    )
    rows = res.data or []
    return [{"role": r["role"], "content": r["content"]} for r in rows]


def _persist_turn(
    supabase: Client,
    user_id: str,
    session_id: str,
    user_text: str,
    assistant_text: str,
) -> None:
    supabase.table("chat_messages").insert(
        [
            {
                "session_id": session_id,
                "user_id": user_id,
                "role": "user",
                "content": user_text,
            },
            {
                "session_id": session_id,
                "user_id": user_id,
                "role": "assistant",
                "content": assistant_text,
            },
        ]
    ).execute()
    supabase.table("chat_sessions").update({"updated_at": _now_iso()}).eq(
        "id", session_id
    ).eq("user_id", user_id).execute()


def _copy_vectors_to_session(
    supabase: Client,
    user_id: str,
    source_session_id: str,
    target_session_id: str,
) -> None:
    res = (
        supabase.table("vector_documents")
        .select("content,embedding,file_name")
        .eq("session_id", source_session_id)
        .eq("user_id", user_id)
        .execute()
    )
    rows_out = res.data or []
    batch_size = 10
    for i in range(0, len(rows_out), batch_size):
        chunk = rows_out[i : i + batch_size]
        ins: list[dict[str, Any]] = []
        for r in chunk:
            emb = r.get("embedding")
            if isinstance(emb, str):
                try:
                    emb = json.loads(emb)
                except json.JSONDecodeError:
                    continue
            ins.append(
                {
                    "session_id": target_session_id,
                    "user_id": user_id,
                    "content": r["content"],
                    "embedding": emb,
                    "file_name": r.get("file_name") or "unknown.pdf",
                }
            )
        if ins:
            supabase.table("vector_documents").insert(ins).execute()


def _delete_session(supabase: Client, user_id: str, session_id: str) -> None:
    supabase.table("chat_sessions").delete().eq("id", session_id).eq("user_id", user_id).execute()


def _distinct_vector_filenames(supabase: Client, user_id: str, session_id: str) -> list[str]:
    res = (
        supabase.table("vector_documents")
        .select("file_name")
        .eq("session_id", session_id)
        .eq("user_id", user_id)
        .execute()
    )
    names = sorted(
        {(r.get("file_name") or "").strip() for r in (res.data or []) if r.get("file_name")}
    )
    return [n for n in names if n]


def _embed_and_insert_vectors(
    supabase: Client,
    user_id: str,
    session_id: str,
    splits: list[Document],
    embeddings: OpenAIEmbeddings,
) -> None:
    batch_size = 10
    for i in range(0, len(splits), batch_size):
        batch = splits[i : i + batch_size]
        texts = [d.page_content for d in batch]
        metas = [d.metadata or {} for d in batch]
        vecs = embeddings.embed_documents(texts)
        rows: list[dict[str, Any]] = []
        for doc, vec, meta in zip(batch, vecs, metas, strict=True):
            fn = (meta.get("file_name") or meta.get("source") or "unknown.pdf").split("/")[-1]
            if not fn:
                fn = "unknown.pdf"
            rows.append(
                {
                    "session_id": session_id,
                    "user_id": user_id,
                    "content": doc.page_content,
                    "embedding": vec,
                    "file_name": fn,
                }
            )
        if rows:
            supabase.table("vector_documents").insert(rows).execute()


def _retrieve_with_rpc(
    supabase: Client,
    embeddings: OpenAIEmbeddings,
    query: str,
    user_id: str,
    session_id: str,
    k: int = 8,
) -> list[Document]:
    qvec = embeddings.embed_query(query)
    try:
        res = supabase.rpc(
            "match_vector_documents",
            {
                "query_embedding": qvec,
                "match_count": k,
                "filter_session_id": session_id,
                "filter_user_id": user_id,
            },
        ).execute()
    except Exception as exc:  # noqa: BLE001
        logger.warning("RPC retrieval failed: %s", exc)
        return []

    docs: list[Document] = []
    for row in res.data or []:
        content = row.get("content") or ""
        fn = row.get("file_name") or ""
        docs.append(Document(page_content=content, metadata={"file_name": fn}))
    return docs


def _init_session_state() -> None:
    defaults: dict[str, Any] = {
        "chat_history": [],
        "conversation_memory": [],
        "working_session_id": None,
        "processed_names": [],
        "session_rows": [],
        "_title_applied": {},
        "logged_in_user_id": None,
        "logged_in_login_id": None,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


def _logout() -> None:
    st.session_state.logged_in_user_id = None
    st.session_state.logged_in_login_id = None
    st.session_state.chat_history = []
    st.session_state.conversation_memory = []
    st.session_state.working_session_id = None
    st.session_state.processed_names = []
    st.session_state.session_rows = []
    st.session_state._title_applied = {}
    if "session_dropdown" in st.session_state:
        st.session_state.session_dropdown = "— 세션 선택 —"


def _ensure_working_session(supabase: Client, user_id: str, default_title: str) -> str:
    wid = st.session_state.working_session_id
    if wid:
        return str(wid)
    sid = _insert_session(supabase, user_id, default_title)
    st.session_state.working_session_id = sid
    return sid


def _apply_loaded_session(supabase: Client, user_id: str, session_id: str) -> None:
    st.session_state.working_session_id = session_id
    st.session_state.chat_history = _load_messages_for_session(supabase, user_id, session_id)
    st.session_state.conversation_memory = list(st.session_state.chat_history)
    st.session_state.processed_names = _distinct_vector_filenames(supabase, user_id, session_id)
    applied = st.session_state.setdefault("_title_applied", {})
    applied[str(session_id)] = True


def _snapshot_session_explicit(
    supabase: Client,
    user_id: str,
    llm: ChatOpenAI,
) -> None:
    wid = st.session_state.working_session_id
    if not wid:
        st.warning("저장할 작업 세션이 없습니다. 대화를 시작하거나 PDF를 처리해 주세요.")
        return
    hist = st.session_state.chat_history
    if len(hist) < 2:
        st.warning("첫 질문과 답변이 있어야 세션 제목을 만들 수 있습니다.")
        return
    first_user = next((m["content"] for m in hist if m["role"] == "user"), "")
    first_asst = next((m["content"] for m in hist if m["role"] == "assistant"), "")
    if not first_user or not first_asst:
        st.warning("첫 질문과 답변을 찾을 수 없습니다.")
        return
    title = _generate_session_title(llm, first_user, first_asst)
    new_id = _insert_session(supabase, user_id, title)
    rows = [
        {
            "session_id": new_id,
            "user_id": user_id,
            "role": m["role"],
            "content": m["content"],
        }
        for m in hist
        if m.get("content")
    ]
    if rows:
        supabase.table("chat_messages").insert(rows).execute()
    _copy_vectors_to_session(supabase, user_id, str(wid), new_id)
    supabase.table("chat_sessions").update({"updated_at": _now_iso()}).eq("id", new_id).eq(
        "user_id", user_id
    ).execute()
    st.session_state.setdefault("_title_applied", {})[str(new_id)] = True
    st.success(f"새 세션으로 저장했습니다: {title}")
    st.session_state.session_rows = _fetch_sessions(supabase, user_id)


def _process_pdf_to_supabase(
    uploaded_files: list[Any],
    supabase: Client,
    user_id: str,
    embeddings: OpenAIEmbeddings,
) -> None:
    if not uploaded_files:
        return
    sid = _ensure_working_session(supabase, user_id, "PDF 인덱싱 세션")
    all_docs: list[Any] = []
    for uf in uploaded_files:
        suffix = Path(uf.name).suffix.lower() or ".pdf"
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            tmp.write(uf.getvalue())
            tmp_path = tmp.name
        try:
            loader = PyPDFLoader(tmp_path)
            docs = loader.load()
            for d in docs:
                d.metadata = d.metadata or {}
                d.metadata["file_name"] = uf.name
            all_docs.extend(docs)
        finally:
            try:
                os.unlink(tmp_path)
            except OSError:
                pass
    if not all_docs:
        st.warning("PDF에서 텍스트를 읽지 못했습니다.")
        return
    splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=100)
    splits = splitter.split_documents(all_docs)
    _embed_and_insert_vectors(supabase, user_id, sid, splits, embeddings)
    st.session_state.processed_names = _distinct_vector_filenames(supabase, user_id, sid)
    supabase.table("chat_sessions").update({"updated_at": _now_iso()}).eq("id", sid).eq(
        "user_id", user_id
    ).execute()
    st.success("PDF가 Supabase 벡터 DB에 반영되었습니다 (자동 저장).")


def main() -> None:
    st.set_page_config(
        page_title="기획예산처 RAG 챗봇",
        page_icon="📚",
        layout="wide",
    )
    _init_session_state()

    st.markdown(
        """
<style>
h1 { color: #ff69b4 !important; font-size: 1.4rem !important; }
h2 { color: #ffd700 !important; font-size: 1.2rem !important; }
h3 { color: #1f77b4 !important; font-size: 1.1rem !important; }
div.stButton > button:first-child {
  background-color: #ff69b4;
  color: #ffffff;
}
</style>
""",
        unsafe_allow_html=True,
    )

    openai_key = _config_value("OPENAI_API_KEY")
    sb_url = _config_value("SUPABASE_URL")
    sb_anon = _config_value("SUPABASE_ANON_KEY")

    missing: list[str] = []
    if not openai_key:
        missing.append("OPENAI_API_KEY")
    if not sb_url:
        missing.append("SUPABASE_URL")
    if not sb_anon:
        missing.append("SUPABASE_ANON_KEY")

    c1, c2, c3 = st.columns([1, 4, 1])
    with c1:
        if LOGO_PATH.is_file():
            st.image(str(LOGO_PATH), width=180)
        else:
            st.markdown("### 📚")
    with c2:
        st.markdown(
            """
<h1 style="text-align:center; margin:0;">
  <span style="color:#1f77b4;">기획예산처</span>
  <span style="color:#ff8c00;">RAG 챗봇</span>
</h1>
""",
            unsafe_allow_html=True,
        )
    with c3:
        st.empty()

    if missing:
        st.warning(
            "다음 설정이 누락되었습니다: **"
            + "**, **".join(missing)
            + "**\n\n"
            + "- Streamlit Cloud: **Secrets**에 위 키를 추가하세요.\n"
            + f"- 로컬: 프로젝트 루트 `.env` (`{ENV_PATH}`)에 설정하세요."
        )

    supabase: Client | None = None
    if sb_url and sb_anon:
        supabase = _make_supabase(sb_url, sb_anon)
        if supabase is None:
            st.error("Supabase 클라이언트를 만들 수 없습니다. URL/키를 확인해 주세요.")

    llm: ChatOpenAI | None = None
    embeddings: OpenAIEmbeddings | None = None
    if openai_key:
        llm = _make_llm(openai_key)
        embeddings = _make_embeddings(openai_key)

    # 사이드바: 계정 + 세션 + RAG
    with st.sidebar:
        st.markdown("### 계정")
        if st.session_state.logged_in_user_id:
            st.caption(f"로그인: **{st.session_state.logged_in_login_id or '?'}**")
            if st.button("로그아웃"):
                _logout()
                st.rerun()
        else:
            reg_tab, login_tab = st.tabs(["회원가입", "로그인"])
            with reg_tab:
                rid = st.text_input("로그인 ID (가입)", key="reg_login_id")
                rp1 = st.text_input("비밀번호 (가입)", type="password", key="reg_pw")
                rp2 = st.text_input("비밀번호 확인", type="password", key="reg_pw2")
                if st.button("회원가입", key="btn_reg"):
                    if not supabase:
                        st.error("Supabase 설정 후 이용 가능합니다.")
                    elif rp1 != rp2:
                        st.error("비밀번호가 일치하지 않습니다.")
                    else:
                        ok, msg = _register_user(supabase, rid, rp1)
                        if ok:
                            st.success(msg)
                        else:
                            st.error(msg)
            with login_tab:
                lid = st.text_input("로그인 ID", key="login_id")
                lpw = st.text_input("비밀번호", type="password", key="login_pw")
                if st.button("로그인", key="btn_login"):
                    if not supabase:
                        st.error("Supabase 설정 후 이용 가능합니다.")
                    else:
                        uid, err = _login_user(supabase, lid, lpw)
                        if uid:
                            st.session_state.logged_in_user_id = uid
                            st.session_state.logged_in_login_id = lid.strip()
                            st.success("로그인되었습니다.")
                            st.rerun()
                        else:
                            st.error(err or "로그인에 실패했습니다.")

        st.divider()

        user_id = st.session_state.logged_in_user_id
        if not user_id or not supabase or not llm or not embeddings or missing:
            st.info("로그인하고 필요한 API 키를 설정하면 세션/RAG 기능을 사용할 수 있습니다.")
            return

        st.markdown("### 세션 관리")
        try:
            rows = _fetch_sessions(supabase, str(user_id))
        except Exception as exc:  # noqa: BLE001
            st.warning(f"세션 목록을 불러오지 못했습니다: {exc}")
            rows = []
        st.session_state.session_rows = rows

        labels = ["— 세션 선택 —"]
        label_to_id: dict[str, str] = {}
        for r in rows:
            rid = str(r["id"])
            lab = f"{r.get('title') or '제목 없음'} ({rid[:8]}…)"
            labels.append(lab)
            label_to_id[lab] = rid

        def _on_session_dropdown_change() -> None:
            choice_inner = st.session_state.get("session_dropdown", labels[0])
            if choice_inner == labels[0]:
                return
            sid_inner = label_to_id.get(choice_inner)
            uid = st.session_state.get("logged_in_user_id")
            if not sid_inner or not uid:
                return
            try:
                _apply_loaded_session(supabase, str(uid), sid_inner)
            except Exception as exc:  # noqa: BLE001
                st.session_state["_session_load_error"] = str(exc)

        default_label = labels[0]
        if st.session_state.working_session_id:
            for lab, sid in label_to_id.items():
                if sid == st.session_state.working_session_id:
                    default_label = lab
                    break

        select_index = labels.index(default_label) if default_label in labels else 0

        st.selectbox(
            "저장된 세션",
            labels,
            index=select_index,
            key="session_dropdown",
            on_change=_on_session_dropdown_change,
        )

        if st.button("세션로드"):
            choice = st.session_state.get("session_dropdown", labels[0])
            if choice == labels[0]:
                st.warning("로드할 세션을 먼저 선택해 주세요.")
            else:
                sid = label_to_id.get(choice)
                if sid:
                    try:
                        _apply_loaded_session(supabase, str(user_id), sid)
                        st.success("세션을 불러왔습니다.")
                    except Exception as exc:  # noqa: BLE001
                        st.error(f"세션 로드 실패: {exc}")

        if st.button("세션저장"):
            try:
                _snapshot_session_explicit(supabase, str(user_id), llm)
            except Exception as exc:  # noqa: BLE001
                st.error(f"세션 저장 실패: {exc}")

        if st.button("세션삭제"):
            choice = st.session_state.get("session_dropdown", labels[0])
            if choice == labels[0]:
                st.warning("삭제할 세션을 선택해 주세요.")
            else:
                sid = label_to_id.get(choice)
                if sid:
                    try:
                        _delete_session(supabase, str(user_id), sid)
                        if st.session_state.working_session_id == sid:
                            st.session_state.working_session_id = None
                            st.session_state.chat_history = []
                            st.session_state.conversation_memory = []
                            st.session_state.processed_names = []
                        st.success("세션이 삭제되었습니다.")
                        st.session_state.session_rows = _fetch_sessions(supabase, str(user_id))
                    except Exception as exc:  # noqa: BLE001
                        st.error(f"삭제 실패: {exc}")

        if st.button("화면초기화"):
            st.session_state.chat_history = []
            st.session_state.conversation_memory = []
            st.session_state.working_session_id = None
            st.session_state.processed_names = []
            if "session_dropdown" in st.session_state:
                st.session_state.session_dropdown = labels[0]
            st.rerun()

        if st.button("vectordb"):
            wid = st.session_state.working_session_id
            if not wid:
                st.info("작업 중인 세션이 없습니다. 세션을 선택하거나 PDF를 처리해 주세요.")
            else:
                try:
                    names = _distinct_vector_filenames(supabase, str(user_id), str(wid))
                    if not names:
                        st.info("현재 세션에 인덱싱된 파일명이 없습니다.")
                    else:
                        st.markdown("**Vector DB 파일명**")
                        for n in names:
                            st.text(f"- {n}")
                except Exception as exc:  # noqa: BLE001
                    st.error(f"조회 실패: {exc}")

        st.divider()
        st.markdown("### RAG (PDF)")
        rag_on = st.radio(
            "RAG (PDF 검색)",
            ("사용 안 함", "RAG 사용"),
            index=1,
            key="multiusers_rag_on",
        )
        uploads = st.file_uploader(
            "PDF 파일 업로드",
            type=["pdf"],
            accept_multiple_files=True,
        )
        if st.button("파일 처리하기"):
            if not uploads:
                st.warning("업로드된 PDF가 없습니다.")
            else:
                try:
                    _process_pdf_to_supabase(list(uploads), supabase, str(user_id), embeddings)
                except Exception as exc:  # noqa: BLE001
                    logger.warning("PDF 처리 실패: %s", exc)
                    st.error(f"PDF 처리 중 오류: {exc}")

        if st.session_state.processed_names:
            st.markdown("**현재 세션 처리된 파일**")
            for name in st.session_state.processed_names:
                st.text(f"- {name}")

        err = st.session_state.pop("_session_load_error", None)
        if err:
            st.error(f"세션 자동 로드 실패: {err}")

        mem_count = len(st.session_state.conversation_memory)
        wid = st.session_state.working_session_id
        settings_text = (
            f"모델: gpt-4o-mini\n"
            f"RAG: {rag_on}\n"
            f"작업 세션 ID: {wid or '(없음)'}\n"
            f"대화 메시지 수: {mem_count}"
        )
        st.text(settings_text)

    # 메인 채팅 (로그인 + 키 완비 시에만 도달)
    user_id = str(st.session_state.logged_in_user_id)
    if supabase is None or llm is None or embeddings is None:
        st.error("앱 상태가 올바르지 않습니다. 페이지를 새로고침해 주세요.")
        return

    for msg in st.session_state.chat_history:
        role = msg["role"]
        content = remove_separators(msg["content"])
        with st.chat_message(role):
            st.markdown(content)

    user_input = st.chat_input("질문을 입력하세요")
    if not user_input:
        return

    st.session_state.chat_history.append({"role": "user", "content": user_input})
    st.session_state.conversation_memory.append({"role": "user", "content": user_input})
    if len(st.session_state.conversation_memory) > 50:
        st.session_state.conversation_memory = st.session_state.conversation_memory[-50:]

    with st.chat_message("user"):
        st.markdown(remove_separators(user_input))

    with st.chat_message("assistant"):
        placeholder = st.empty()
        full_answer = ""

        try:
            if rag_on == "RAG 사용":
                sid = st.session_state.working_session_id
                if not sid:
                    sid = _ensure_working_session(supabase, user_id, "대화 세션")
                docs = _retrieve_with_rpc(
                    supabase, embeddings, user_input, user_id, str(sid), k=8
                )
                if not docs:
                    ctx = "(관련 문서를 찾지 못했습니다. PDF를 업로드하고 파일 처리하기를 실행해 주세요.)"
                else:
                    ctx = "\n\n".join(d.page_content for d in docs)
                mem_txt = _format_memory_block(st.session_state.conversation_memory[:-1])
                messages = _build_rag_messages(user_input, ctx, mem_txt)
                acc = ""
                for chunk in llm.stream(messages):
                    piece = getattr(chunk, "content", "") or ""
                    if piece:
                        acc += piece
                        placeholder.markdown(remove_separators(acc) + "▌")
                full_answer = remove_separators(acc)
                placeholder.markdown(full_answer)
            else:
                mem_txt = _format_memory_block(st.session_state.conversation_memory[:-1])
                sys = f"{ANSWER_STYLE_SYSTEM}\n\n[대화 맥락]\n{mem_txt or '(없음)'}"
                msgs = [SystemMessage(content=sys), HumanMessage(content=user_input)]
                acc = ""
                for chunk in llm.stream(msgs):
                    piece = getattr(chunk, "content", "") or ""
                    if piece:
                        acc += piece
                        placeholder.markdown(remove_separators(acc) + "▌")
                full_answer = remove_separators(acc)
                placeholder.markdown(full_answer)

            follow = _generate_followup_section(llm, user_input, full_answer)
            if follow:
                full_answer += follow
                placeholder.markdown(remove_separators(full_answer))

        except Exception as exc:  # noqa: BLE001
            logger.warning("답변 생성 실패: %s", exc)
            full_answer = f"# 오류\n\n요청을 처리하는 중 문제가 발생했습니다.\n\n`{exc}`"
            placeholder.markdown(remove_separators(full_answer))

        st.session_state.chat_history.append({"role": "assistant", "content": full_answer})
        st.session_state.conversation_memory.append({"role": "assistant", "content": full_answer})
        if len(st.session_state.conversation_memory) > 50:
            st.session_state.conversation_memory = st.session_state.conversation_memory[-50:]

        try:
            sid2 = st.session_state.working_session_id or _ensure_working_session(
                supabase, user_id, "대화 세션"
            )
            _persist_turn(supabase, user_id, str(sid2), user_input, full_answer)
            applied = st.session_state.setdefault("_title_applied", {})
            if not applied.get(str(sid2)):
                first_u = next(
                    (m["content"] for m in st.session_state.chat_history if m["role"] == "user"),
                    "",
                )
                first_a = next(
                    (m["content"] for m in st.session_state.chat_history if m["role"] == "assistant"),
                    "",
                )
                if first_u and first_a:
                    new_title = _generate_session_title(llm, first_u, first_a)
                    _update_session_title(supabase, user_id, str(sid2), new_title)
                    applied[str(sid2)] = True
        except Exception as exc:  # noqa: BLE001
            logger.warning("자동 저장 실패: %s", exc)
            st.warning(f"Supabase 자동 저장에 실패했습니다: {exc}")


if __name__ == "__main__":
    main()
