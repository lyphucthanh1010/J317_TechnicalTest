# main.py
from __future__ import annotations

import os
import json
import time
import argparse
from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Optional

from dotenv import load_dotenv
from cachetools import LRUCache
import openai as oai

from flask import Flask, render_template, request, make_response, Response, Blueprint

from llama_index.core import VectorStoreIndex, Settings, StorageContext, load_index_from_storage
from llama_index.core.prompts import PromptTemplate
from llama_index.llms import openai as llama_openai
from string_helper import PROMPT


CONTEXT_PROMPT = PromptTemplate(
    f"""
{PROMPT}

[CONTEXT BẮT ĐẦU]
{{context_str}}
[CONTEXT KẾT THÚC]

Câu hỏi của người dùng:
{{query_str}}
"""
)


@dataclass(frozen=True)
class AppConfig:
    persist_dir: str = "storage"
    llm_model: str = "gpt-4o-mini"
    temperature: float = 0.9
    similarity_top_k: int = 5
    cache_maxsize: int = 200


class AskBotServer:
    def __init__(self, config: AppConfig):
        self.config = config
        self.app = Flask(__name__)
        self.cache = LRUCache(maxsize=config.cache_maxsize)
        self.askbot_bp = Blueprint("askbot", __name__)

        self._setup_routes()
        self._initialize_app()

    # -------------------------
    # App init
    # -------------------------
    def _initialize_app(self) -> None:
        with self.app.app_context():
            self._load_env_and_keys()
            self._configure_llamaindex_llm()

            index = self._load_index(persist_dir=self.config.persist_dir)
            self.cache["index"] = index

            if self.askbot_bp.name not in self.app.blueprints:
                self.app.register_blueprint(self.askbot_bp, url_prefix="/askbot/ask")

            self.cache["initial_data"] = "Initial data"

    def _load_env_and_keys(self) -> None:
        load_dotenv()
        oai.api_key = os.getenv("OPENAI_API_KEY")

        if not oai.api_key:
            raise ValueError("OPENAI_API_KEY is not set in environment variables")

        # Một số lib đọc key từ env
        os.environ["OPENAI_API_KEY"] = oai.api_key

    def _configure_llamaindex_llm(self) -> None:
        Settings.llm = llama_openai.OpenAI(
            model=self.config.llm_model,
            system_prompt=PROMPT,
            temperature=self.config.temperature,
        )

    def _load_index(self, persist_dir: str) -> VectorStoreIndex:
        print(f"==> Loading index from {persist_dir} ...")
        storage_context = StorageContext.from_defaults(persist_dir=persist_dir)
        index = load_index_from_storage(storage_context)
        print("==> Index loaded successfully.")
        return index

    @staticmethod
    def _json_error(message: str, status_code: int = 500):
        return make_response(
            json.dumps({"error": message}, ensure_ascii=False),
            status_code,
            {"Content-Type": "application/json; charset=utf-8"},
        )

    @staticmethod
    def _sse_stream_words(
        *,
        response_text: str,
        request_model: str,
        prompt_tokens_est: int,
        completion_tokens_est: int,
        stream_id_prefix: str,
    ) -> Response:
        timestamp = int(time.time())

        def generate() -> Iterable[str]:
            words = response_text.split()
            for i, word in enumerate(words):
                is_last = i == (len(words) - 1)
                payload = {
                    "id": f"{stream_id_prefix}-{timestamp}",
                    "object": "chat.completion",
                    "created": timestamp,
                    "model": request_model,
                    "usage": {
                        "prompt_tokens": prompt_tokens_est,
                        "completion_tokens": completion_tokens_est,
                        "total_tokens": prompt_tokens_est + completion_tokens_est,
                    },
                    "choices": [
                        {
                            "message": {
                                "role": "assistant",
                                "content": word + (" " if not is_last else ""),
                            },
                            "logprobs": None,
                            "finish_reason": "stop" if is_last else None,
                            "index": 0,
                        }
                    ],
                }
                yield json.dumps(payload, ensure_ascii=False) + "\n\n"
                time.sleep(0.01)

        resp = Response(generate(), mimetype="text/event-stream")
        resp.headers["Cache-Control"] = "no-cache"
        resp.headers["Connection"] = "keep-alive"
        return resp

    def _get_index(self) -> Optional[VectorStoreIndex]:
        return self.cache.get("index")

    def _setup_routes(self) -> None:

        @self.askbot_bp.route("/chat", methods=["POST"])
        def ask_chatbot():
            try:
                index = self._get_index()
                if not index:
                    return self._json_error("Index not found in cache", 500)

                data = request.get_json(silent=True) or {}
                messages = data.get("messages")
                if not messages or not isinstance(messages, list):
                    return self._json_error("Messages are required and should be a non-empty list", 400)

                user_message_content = next(
                    (msg.get("content") for msg in reversed(messages) if msg.get("role") == "user"),
                    None,
                )
                if not user_message_content or not isinstance(user_message_content, str):
                    return self._json_error("No valid user message found", 400)

                request_model = data.get("model", self.config.llm_model)

                combined_history = "\n".join(
                    [f"{m.get('role', '')}: {m.get('content', '')}" for m in messages if isinstance(m, dict)]
                )

                chat_engine = index.as_chat_engine(
                    chat_mode="condense_plus_context",
                    context_prompt=CONTEXT_PROMPT,
                    verbose=False,
                )

                chat_response = chat_engine.chat(
                    user_message_content,
                    chat_history=None,
                )
                response_text = getattr(chat_response, "response", "") or ""
                print(f"[CHAT] {response_text}")

                return self._sse_stream_words(
                    response_text=response_text,
                    request_model=request_model,
                    prompt_tokens_est=len(combined_history.split()),
                    completion_tokens_est=len(response_text.split()),
                    stream_id_prefix="chatcmpl",
                )

            except Exception as e:
                return self._json_error(str(e), 500)

    def run(self, host: str, port: int) -> None:
        self.app.run(host=host, port=port, debug=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run AskBot server (LlamaIndex only)")
    parser.add_argument("--host", default=os.getenv("HOST", "0.0.0.0"))
    parser.add_argument("--port", type=int, default=int(os.getenv("FLASK_PORT", 8000)))
    parser.add_argument("--persist", default=os.getenv("PERSIST_DIR", "storage"))
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()

    config = AppConfig(persist_dir=args.persist)
    print("Starting AskBot")

    server = AskBotServer(config=config)
    server.run(host=args.host, port=args.port)
