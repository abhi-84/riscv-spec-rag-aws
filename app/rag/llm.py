"""Shared LLM helpers: one retry policy and one completion wrapper for the whole app."""
import logging

from litellm import completion
from tenacity import retry, stop_after_attempt, wait_exponential

from app.config import get_settings

logger = logging.getLogger(__name__)
_settings = get_settings()

# Bounded retries for interactive requests: short waits, re-raise the original error.
retry_policy = dict(
    wait=wait_exponential(multiplier=1, min=1, max=8),
    stop=stop_after_attempt(_settings.retry_attempts),
    reraise=True,
)


def chat(messages: list[dict], **kwargs):
    """Single place where the app calls the chat model (timeout always applied)."""
    return completion(
        model=_settings.chat_model,
        messages=messages,
        timeout=_settings.llm_timeout_s,
        **kwargs,
    )

import boto3
from botocore.config import Config

# One Bedrock client for the whole app, created when this module loads.
# It does not contact AWS until the first call, so imports and tests need no login.
# Credentials: AWS_PROFILE from .env locally; the IAM role on Lambda.
# botocore retries throttling errors itself ("standard" mode), so no tenacity retry here.
_bedrock = boto3.client(
    "bedrock-runtime",
    region_name=_settings.aws_region,
    config=Config(
        read_timeout=_settings.llm_timeout_s,                 # give up on a slow reply after this many seconds
        retries={"max_attempts": _settings.retry_attempts, "mode": "standard"},
    ),
)


def answer(messages: list[dict]) -> str:
    """Final answer from Nova via the Bedrock Converse API.

    Takes the app's chat-style messages ([{"role": ..., "content": ...}]) and converts them:
    Converse wants the system prompt separately, and each message's content as a list of text blocks.
    """
    system = [{"text": m["content"]} for m in messages if m["role"] == "system"]
    convo = [{"role": m["role"], "content": [{"text": m["content"]}]}
             for m in messages if m["role"] != "system"]          # user and assistant turns, in order
    r = _bedrock.converse(
        modelId=_settings.answer_model,
        system=system,
        messages=convo,
        inferenceConfig={"maxTokens": 1024, "temperature": 0.2},  # low temperature = steadier answers
    )
    if r["stopReason"] == "max_tokens":                           # reply was cut off by the length limit
        logger.warning("answer cut off at maxTokens")
    return r["output"]["message"]["content"][0]["text"]           # the generated text
