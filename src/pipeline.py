# pipeline.py
from __future__ import annotations

import os
import argparse
from dataclasses import dataclass
from typing import Optional

from dotenv import load_dotenv
import openai as oai

from llama_index.core import VectorStoreIndex, SimpleDirectoryReader, Settings
from llama_index.llms import openai as llama_openai
from llama_index.core.node_parser import JSONNodeParser, TokenTextSplitter
from string_helper import PROMPT


@dataclass(frozen=True)
class PipelineConfig:
    directory_path: str = "data"
    persist_dir: str = "storage"
    llm_model: str = "gpt-4o-mini"
    temperature: float = 0.2
    chunk_size: int = 800
    chunk_overlap: int = 120
    required_ext: tuple[str, ...] = (".json",)


class LlamaIndexJsonPipeline:
    def __init__(self, config: PipelineConfig) -> None:
        self.config = config

    def run(self) -> None:
        self._load_env()
        self._configure_llm()
        self._configure_transformations()

        documents = self._load_documents()
        index = self._build_index(documents)
        self._persist(index)

        print("==> Done. Index built and persisted successfully.")

    def _load_env(self) -> None:
        print("==> Loading environment variables...")
        load_dotenv()
        oai.api_key = os.getenv("OPENAI_API_KEY")

        if not oai.api_key:
            raise ValueError("OPENAI_API_KEY is not set. Please set	req in .env or environment variables.")

    def _configure_llm(self) -> None:
        Settings.llm = llama_openai.OpenAI(
            model=self.config.llm_model,
            system_prompt=PROMPT,
            temperature=self.config.temperature,
        )

    def _configure_transformations(self) -> None:
        print("==> Configuring JSON structure-based chunking...")

        Settings.transformations = [
            JSONNodeParser(),
            TokenTextSplitter(
                chunk_size=self.config.chunk_size,
                chunk_overlap=self.config.chunk_overlap,
            ),
        ]

    def _load_documents(self):
        print("==> Loading documents...")
        reader = SimpleDirectoryReader(
            self.config.directory_path,
            recursive=True,
            required_exts=list(self.config.required_ext),
        )
        docs = reader.load_data()

        if not docs:
            raise FileNotFoundError(
                f"No JSON files found in '{self.config.directory_path}'. "
                f"Expected extensions: {self.config.required_ext}"
            )

        print(f"==> Loaded {len(docs)} document(s).")
        return docs

    def _build_index(self, documents):
        print("==> Building index...")
        index = VectorStoreIndex.from_documents(documents, show_progress=True)
        return index

    def _persist(self, index: VectorStoreIndex) -> None:
        print(f"==> Persisting index to: {self.config.persist_dir} ...")
        os.makedirs(self.config.persist_dir, exist_ok=True)
        index.storage_context.persist(persist_dir=self.config.persist_dir)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build & persist LlamaIndex with JSON structure chunking.")
    parser.add_argument("--data", dest="directory_path", default="data", help="Folder containing JSON files.")
    parser.add_argument("--persist", dest="persist_dir", default="storage", help="Persist directory for index storage.")
    parser.add_argument("--model", dest="llm_model", default="gpt-4o-mini", help="OpenAI model name.")
    parser.add_argument("--temp", dest="temperature", type=float, default=0.2, help="LLM temperature.")
    parser.add_argument("--chunk", dest="chunk_size", type=int, default=800, help="Chunk size in tokens.")
    parser.add_argument("--overlap", dest="chunk_overlap", type=int, default=120, help="Chunk overlap in tokens.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = PipelineConfig(
        directory_path=args.directory_path,
        persist_dir=args.persist_dir,
        llm_model=args.llm_model,
        temperature=args.temperature,
        chunk_size=args.chunk_size,
        chunk_overlap=args.chunk_overlap,
    )
    pipeline = LlamaIndexJsonPipeline(config)
    pipeline.run()


if __name__ == "__main__":
    main()
