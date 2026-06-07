import os
import json
import datetime
import asyncpg
import bcrypt
import jwt
from agentfield import Agent
from openai import OpenAI
from starlette.middleware.cors import CORSMiddleware

app = Agent(
    node_id="my-agent",
    agentfield_server="http://af-server:8080"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

client = OpenAI(
    api_key=os.getenv("OPENAI_API_KEY"),
    base_url=os.getenv("OPENAI_BASE_URL"),
)

JWT_SECRET = os.getenv("JWT_SECRET", "changeme")
DB_URL = "postgresql://agentfield:password@postgres:5432/agentfield"
MAX_TURNS = 10

# ── DB helpers ────────────────────────────────────────────

async def get_db():
    return await asyncpg.connect(DB_URL)

async def setup_tables():
    conn = await get_db()
    await conn.execute("""
        CREATE TABLE IF NOT EXISTS users (
            id SERIAL PRIMARY KEY,
            email TEXT UNIQUE NOT NULL,
            password_hash TEXT NOT NULL,
            created_at TIMESTAMP DEFAULT NOW()
        )
    """)
    await conn.execute("""
        CREATE TABLE IF NOT EXISTS chats (
            id SERIAL PRIMARY KEY,
            user_id TEXT NOT NULL,
            chat_id TEXT NOT NULL,
            title TEXT DEFAULT 'New conversation',
            is_archived BOOLEAN DEFAULT FALSE,
            created_at TIMESTAMP DEFAULT NOW(),
            UNIQUE(user_id, chat_id)
        )
    """)
    await conn.close()

# ── Auth helpers ──────────────────────────────────────────

def make_token(user_id: int, email: str) -> str:
    payload = {
        "user_id": user_id,
        "email": email,
        "exp": datetime.datetime.utcnow() + datetime.timedelta(days=7)
    }
    return jwt.encode(payload, JWT_SECRET, algorithm="HS256")

def verify_token(token: str) -> dict:
    return jwt.decode(token, JWT_SECRET, algorithms=["HS256"])

# ── Auth reasoners ────────────────────────────────────────

@app.reasoner()
async def signup(email: str, password: str) -> dict:
    await setup_tables()
    conn = await get_db()
    try:
        existing = await conn.fetchrow("SELECT id FROM users WHERE email=$1", email)
        if existing:
            return {"success": False, "error": "Email already registered"}

        password_hash = bcrypt.hashpw(password.encode(), bcrypt.gensalt()).decode()
        row = await conn.fetchrow(
            "INSERT INTO users (email, password_hash) VALUES ($1, $2) RETURNING id",
            email, password_hash
        )
        token = make_token(row["id"], email)
        return {"success": True, "token": token, "user_id": str(row["id"]), "email": email}
    except Exception as e:
        return {"success": False, "error": str(e)}
    finally:
        await conn.close()

@app.reasoner()
async def login(email: str, password: str) -> dict:
    await setup_tables()
    conn = await get_db()
    try:
        row = await conn.fetchrow("SELECT id, password_hash FROM users WHERE email=$1", email)
        if not row:
            return {"success": False, "error": "Email not found"}

        if not bcrypt.checkpw(password.encode(), row["password_hash"].encode()):
            return {"success": False, "error": "Incorrect password"}

        token = make_token(row["id"], email)
        return {"success": True, "token": token, "user_id": str(row["id"]), "email": email}
    except Exception as e:
        return {"success": False, "error": str(e)}
    finally:
        await conn.close()

# ── Chat list reasoners ───────────────────────────────────

@app.reasoner()
async def get_chats(token: str) -> dict:
    try:
        payload = verify_token(token)
        user_id = str(payload["user_id"])
    except Exception:
        return {"chats": [], "error": "Invalid token"}

    await setup_tables()
    conn = await get_db()
    try:
        rows = await conn.fetch(
            "SELECT chat_id, title, is_archived FROM chats WHERE user_id=$1 ORDER BY created_at ASC",
            user_id
        )
        chats = [{"chat_id": r["chat_id"], "title": r["title"], "is_archived": r["is_archived"]} for r in rows]
        return {"chats": chats}
    except Exception as e:
        return {"chats": [], "error": str(e)}
    finally:
        await conn.close()

@app.reasoner()
async def save_chat(token: str, chat_id: str, title: str = "New conversation") -> dict:
    try:
        payload = verify_token(token)
        user_id = str(payload["user_id"])
    except Exception:
        return {"success": False, "error": "Invalid token"}

    await setup_tables()
    conn = await get_db()
    try:
        await conn.execute("""
            INSERT INTO chats (user_id, chat_id, title)
            VALUES ($1, $2, $3)
            ON CONFLICT (user_id, chat_id) DO UPDATE SET title = $3
        """, user_id, chat_id, title)
        return {"success": True}
    except Exception as e:
        return {"success": False, "error": str(e)}
    finally:
        await conn.close()

@app.reasoner()
async def archive_chat(token: str, chat_id: str) -> dict:
    try:
        payload = verify_token(token)
        user_id = str(payload["user_id"])
    except Exception:
        return {"success": False, "error": "Invalid token"}

    conn = await get_db()
    try:
        await conn.execute(
            "UPDATE chats SET is_archived = TRUE WHERE user_id=$1 AND chat_id=$2",
            user_id, chat_id
        )
        return {"success": True}
    except Exception as e:
        return {"success": False, "error": str(e)}
    finally:
        await conn.close()

@app.reasoner()
async def delete_chat(token: str, chat_id: str) -> dict:
    try:
        payload = verify_token(token)
        user_id = str(payload["user_id"])
    except Exception:
        return {"success": False, "error": "Invalid token"}

    conn = await get_db()
    try:
        await conn.execute(
            "DELETE FROM chats WHERE user_id=$1 AND chat_id=$2",
            user_id, chat_id
        )
        return {"success": True}
    except Exception as e:
        return {"success": False, "error": str(e)}
    finally:
        await conn.close()

# ── Chat reasoners ────────────────────────────────────────

@app.reasoner()
async def chat(message: str, user_id: str, chat_id: str, token: str = None) -> dict:
    if token:
        try:
            payload = verify_token(token)
            user_id = str(payload["user_id"])
        except Exception:
            return {"reply": None, "error": "Invalid or expired token"}

    session_mem = app.memory.session(f"{user_id}:{chat_id}")
    history = await session_mem.get("conversation.history", default=[])
    summary = await session_mem.get("conversation.summary", default=None)

    system_prompt = "You are a helpful assistant."
    if summary:
        system_prompt += f"\n\nEarlier in this conversation:\n{summary}"

    history.append({"role": "user", "content": message})

    response = client.chat.completions.create(
        model="llama-3.1-8b-instant",
        messages=[
            {"role": "system", "content": system_prompt},
            *history,
        ]
    )

    reply = response.choices[0].message.content
    history.append({"role": "assistant", "content": reply})

    turns = len(history) // 2
    if turns >= MAX_TURNS:
        to_summarise = history[:-MAX_TURNS]

        summary_response = client.chat.completions.create(
            model="llama-3.1-8b-instant",
            messages=[
                {
                    "role": "system",
                    "content": (
                        "Extract every specific fact, name, number, preference, or personal detail "
                        "mentioned in this conversation as a bullet list. Be exhaustive."
                    )
                },
                {"role": "user", "content": json.dumps(to_summarise)},
            ]
        )
        new_summary = summary_response.choices[0].message.content

        if summary:
            merge_response = client.chat.completions.create(
                model="llama-3.1-8b-instant",
                messages=[
                    {
                        "role": "system",
                        "content": (
                            "Merge these two conversation summaries into one. "
                            "Preserve all facts, context, topics, and decisions from both."
                        )
                    },
                    {"role": "user", "content": f"Summary 1:\n{summary}\n\nSummary 2:\n{new_summary}"},
                ]
            )
            final_summary = merge_response.choices[0].message.content
        else:
            final_summary = new_summary

        await session_mem.set("conversation.summary", final_summary)
        history = history[-MAX_TURNS:]

    await session_mem.set("conversation.history", history)
    return {"reply": reply}


@app.reasoner()
async def get_history(user_id: str, chat_id: str, token: str = None) -> dict:
    if token:
        try:
            payload = verify_token(token)
            user_id = str(payload["user_id"])
        except Exception:
            return {"history": [], "error": "Invalid token"}

    session_mem = app.memory.session(f"{user_id}:{chat_id}")
    history = await session_mem.get("conversation.history", default=[])
    return {"history": history}


@app.reasoner()
async def delete_history(user_id: str, chat_id: str, token: str = None) -> dict:
    if token:
        try:
            payload = verify_token(token)
            user_id = str(payload["user_id"])
        except Exception:
            return {"success": False, "error": "Invalid token"}

    session_mem = app.memory.session(f"{user_id}:{chat_id}")
    await session_mem.delete("conversation.history")
    await session_mem.delete("conversation.summary")
    return {"success": True}


app.run()