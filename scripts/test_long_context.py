#!/usr/bin/env python3
"""
Long-context Needle-In-A-Haystack (NIAH) + Prefill/MTP-Decode verifier
against rocmfpx-engine --server (2x R9700 TP, full 1,048,576 native ctx, Q8_0 KV).
"""
import argparse
import json
import time
import urllib.request


def wait_for_server(base_url: str, timeout_s: float = 90.0) -> None:
    health_url = base_url.rstrip("/")
    if health_url.endswith("/v1"):
        health_url = health_url[:-3]
    health_url += "/health"
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(health_url, timeout=3) as resp:
                if resp.status == 200:
                    return
        except Exception:
            time.sleep(0.5)
    raise RuntimeError(f"Server at {health_url} did not become healthy within {timeout_s}s")


def chat(base_url: str, model: str, user_msg: str, max_tokens: int = 64) -> dict:
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": user_msg}],
        "temperature": 0.0,
        "max_tokens": max_tokens,
        "stream": False,
        "enable_thinking": False,
        "cache_prompt": False,
    }
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        f"{base_url.rstrip('/')}/chat/completions",
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=900) as resp:
        return json.loads(resp.read().decode("utf-8"))


FILLER_PARAGRAPH = (
    "Engineering log entry: The distributed storage subsystem verifies sector checksums, "
    "rotates telemetry buffers, monitors PCIe link training states across NUMA nodes, and "
    "balances background compaction queues while maintaining bounded tail latency for "
    "concurrent analytical queries and checkpoint archival streams.\n"
)


def build_haystack(target_tokens: int, needle_depth: float, secret: str) -> str:
    # Each FILLER_PARAGRAPH is ~46 tokens in Qwen4 tokenizer.
    n_paras = max(10, int(target_tokens / 46))
    insert_at = max(1, int(n_paras * needle_depth))
    parts = [
        f"[Log #{i:06d}] {FILLER_PARAGRAPH}" if i != insert_at else (
            f"\n[CRITICAL ARCHIVE RECORD] The secret launch verification passphrase for Project Orion is: {secret}\n\n"
        )
        for i in range(n_paras)
    ]
    body = "".join(parts)
    return (
        "Read the following long engineering archive carefully.\n\n"
        f"{body}\n"
        "Question: What is the exact secret launch verification passphrase for Project Orion? "
        "Reply with ONLY the exact passphrase, followed by a brief 3-sentence summary of the log theme."
    )


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default="http://127.0.0.1:8095/v1")
    ap.add_argument("--model", default="qwen4-35b-a3b-rocmfpx")
    ap.add_argument("--lengths", default="32768,65536,131072,262144")
    args = ap.parse_args()

    wait_for_server(args.base_url)
    lengths = [int(x.strip()) for x in args.lengths.split(",") if x.strip()]
    all_ok = True

    for idx, target in enumerate(lengths):
        secret = f"ORION-{7419 + idx * 131}-ZETA-{target}"
        depth = 0.25 if idx % 2 == 0 else 0.50
        prompt = build_haystack(target, depth, secret)
        t0 = time.perf_counter()
        resp = chat(args.base_url, args.model, prompt, max_tokens=96)
        wall = time.perf_counter() - t0
        content = (resp["choices"][0]["message"].get("content") or "").strip()
        usage = resp.get("usage") or {}
        timings = resp.get("timings") or {}
        found = secret in content
        all_ok = all_ok and found
        print(
            f"[NIAH target={target:6d} | actual_prompt={usage.get('prompt_tokens',0):6d} tok | depth={int(depth*100)}%] "
            f"PASS={found} | prefill={timings.get('prefill_tok_s',0):7.1f} tok/s ({timings.get('prefill_ms',0)/1000.0:5.2f}s) | "
            f"decode={timings.get('decode_tok_s',0):5.1f} tok/s (gen={usage.get('completion_tokens',0)}) | wall={wall:.2f}s",
            flush=True,
        )
        print(f"  reply: {content[:180]!r}", flush=True)

    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
