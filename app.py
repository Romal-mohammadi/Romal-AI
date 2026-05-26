
"""
ROMAL AI — ChatGPT-style backend powered by Ollama (qwen3:8b)
Run: python app.py
Requires: pip install flask flask-cors requests
"""

from flask import Flask, request, jsonify, Response, send_file
from flask_cors import CORS
import requests
import json
import time
import uuid

app = Flask(__name__)
CORS(app)

# ── Configuration ──
OLLAMA_URL = "http://localhost:11434"
MODEL_NAME = "qwen3:8b"
SYSTEM_PROMPT = (
    "You are ROMAL AI, a helpful, knowledgeable, and friendly assistant. "
    "Provide clear, well-structured answers. Use markdown formatting when helpful. "
    "Be concise but thorough. If you don't know something, say so honestly."
)

# ── In-memory conversation store ──
conversations = {}


def get_or_create_conv(conv_id=None):
    """Get existing conversation or create a new one."""
    if conv_id and conv_id in conversations:
        return conv_id, conversations[conv_id]
    new_id = conv_id or str(uuid.uuid4())
    conversations[new_id] = {
        "id": new_id,
        "title": "New Chat",
        "messages": [],
        "created_at": time.time()
    }
    return new_id, conversations[new_id]


def build_ollama_messages(chat_messages):
    """Build the message list for Ollama API from stored conversation."""
    msgs = [{"role": "system", "content": SYSTEM_PROMPT}]
    for m in chat_messages:
        msgs.append({"role": m["role"], "content": m["content"]})
    return msgs


# ── Routes ──

@app.route("/")
def index():
    """Serve the frontend."""
    return send_file("index.html")


@app.route("/chat", methods=["POST"])
def chat():
    """
    Send a message and get AI response (streaming).
    Body: { "message": "...", "conversation_id": "..." (optional) }
    Returns: Server-Sent Events stream with tokens
    """
    data = request.get_json()
    if not data or not data.get("message", "").strip():
        return jsonify({"error": "Message is required"}), 400

    user_message = data["message"].strip()
    conv_id = data.get("conversation_id")

    conv_id, conv = get_or_create_conv(conv_id)

    # Store user message
    conv["messages"].append({"role": "user", "content": user_message})

    # Auto-title from first message
    if len(conv["messages"]) == 1:
        conv["title"] = user_message[:60] + ("..." if len(user_message) > 60 else "")

    # Build messages for Ollama
    ollama_messages = build_ollama_messages(conv["messages"])

    def generate():
        full_response = ""
        try:
            # Stream from Ollama
            payload = {
                "model": MODEL_NAME,
                "messages": ollama_messages,
                "stream": True,
                "options": {
                    "temperature": 0.7,
                    "top_p": 0.9,
                    "num_predict": 4096
                }
            }

            resp = requests.post(
                f"{OLLAMA_URL}/api/chat",
                json=payload,
                stream=True,
                timeout=120
            )
            resp.raise_for_status()

            for line in resp.iter_lines():
                if line:
                    chunk = json.loads(line)
                    token = chunk.get("message", {}).get("content", "")
                    if token:
                        full_response += token
                        # Send token as SSE
                        sse_data = json.dumps({
                            "token": token,
                            "conversation_id": conv_id,
                            "done": False
                        })
                        yield f"data: {sse_data}\n\n"

                    if chunk.get("done", False):
                        break

            # Store AI response
            conv["messages"].append({"role": "assistant", "content": full_response})

            # Send completion event
            sse_done = json.dumps({
                "token": "",
                "conversation_id": conv_id,
                "done": True,
                "full_response": full_response,
                "title": conv["title"]
            })
            yield f"data: {sse_done}\n\n"

        except requests.exceptions.ConnectionError:
            error_data = json.dumps({
                "error": "Cannot connect to Ollama. Make sure Ollama is running on localhost:11434",
                "done": True
            })
            yield f"data: {error_data}\n\n"

        except requests.exceptions.Timeout:
            error_data = json.dumps({
                "error": "Request timed out. The model may be loading — try again.",
                "done": True
            })
            yield f"data: {error_data}\n\n"

        except Exception as e:
            error_data = json.dumps({
                "error": f"An error occurred: {str(e)}",
                "done": True
            })
            yield f"data: {error_data}\n\n"

    return Response(generate(), mimetype="text/event-stream")


@app.route("/conversations", methods=["GET"])
def get_conversations():
    """List all conversations (id, title, created_at)."""
    result = []
    for cid, conv in sorted(
        conversations.items(),
        key=lambda x: x[1].get("created_at", 0),
        reverse=True
    ):
        result.append({
            "id": cid,
            "title": conv["title"],
            "created_at": conv["created_at"],
            "message_count": len(conv["messages"])
        })
    return jsonify(result)


@app.route("/conversations/<conv_id>", methods=["GET"])
def get_conversation(conv_id):
    """Get a single conversation with all messages."""
    if conv_id not in conversations:
        return jsonify({"error": "Conversation not found"}), 404
    return jsonify(conversations[conv_id])


@app.route("/conversations/<conv_id>", methods=["DELETE"])
def delete_conversation(conv_id):
    """Delete a conversation."""
    if conv_id in conversations:
        del conversations[conv_id]
        return jsonify({"status": "deleted"})
    return jsonify({"error": "Conversation not found"}), 404


@app.route("/health", methods=["GET"])
def health():
    """Health check — also checks if Ollama is reachable."""
    try:
        resp = requests.get(f"{OLLAMA_URL}/api/tags", timeout=5)
        models = [m["name"] for m in resp.json().get("models", [])]
        return jsonify({
            "status": "ok",
            "ollama": "connected",
            "models": models,
            "active_model": MODEL_NAME
        })
    except Exception:
        return jsonify({
            "status": "degraded",
            "ollama": "unreachable",
            "active_model": MODEL_NAME
        }), 503


# ── Run ──
if __name__ == "__main__":
    print("=" * 50)
    print("  ROMAL AI — Qwen3 via Ollama")
    print(f"  Model: {MODEL_NAME}")
    print(f"  Ollama: {OLLAMA_URL}")
    print(f"  URL: http://localhost:5000")
    print("=" * 50)
    app.run(host="0.0.0.0", port=5000, debug=True)