"""Shared local model configuration and GPU request gate."""

import asyncio
import os


OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL_NAME", "qwen2.5:7b-instruct-q4_k_m")
GPU_SEMAPHORE = asyncio.Semaphore(1)
