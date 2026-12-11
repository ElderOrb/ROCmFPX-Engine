#!/usr/bin/env python3
"""
Scientific Official Log-Likelihood PIQA Evaluator (lm-evaluation-harness exact protocol).

Implements the exact EleutherAI lm-evaluation-harness `piqa.yaml` multiple-choice
log-likelihood specification against an OpenAI-compatible `/v1/completions` endpoint
supporting `echo=true`, `logprobs=1`, and `max_tokens=0`:
  - doc_to_text:   "Question: {{goal}}\\nAnswer:"
  - doc_to_choice: [sol1, sol2] with target_delimiter=" "
  - acc:           argmax_i sum(log P(continuation_tokens_i | context))
  - acc_norm:      argmax_i sum(log P(continuation_tokens_i | context)) / len(sol_i)
  - stderr:        sqrt(p * (1 - p) / (N - 1))

Dataset: official Yonatan Bisk PIQA validation set (1,838 items).
"""
import argparse
import json
import math
import sys
import time
import urllib.request
from pathlib import Path


def post_json(url: str, payload: dict, timeout: int = 300) -> dict:
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url, data=data, headers={"Content-Type": "application/json"}, method="POST"
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def wait_for_server(base_url: str, timeout_s: float = 60.0) -> dict:
    health_url = base_url.rstrip("/")
    if health_url.endswith("/v1"):
        health_url = health_url[:-3]
    health_url += "/health"
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(health_url, timeout=5) as resp:
                if resp.status == 200:
                    return json.loads(resp.read().decode("utf-8"))
        except Exception:
            time.sleep(0.5)
    raise RuntimeError(f"Server at {health_url} did not become healthy within {timeout_s}s")


def tokenize(base_url: str, text: str) -> list[int]:
    r = post_json(f"{base_url.rstrip('/')}/tokenize", {"text": text, "add_special": False})
    return [int(x) for x in r["tokens"]]


def load_piqa(data_dir: Path) -> list[dict]:
    jl = data_dir / "valid.jsonl"
    lb = data_dir / "valid-labels.lst"
    if not jl.exists() or not lb.exists():
        data_dir.mkdir(parents=True, exist_ok=True)
        for name in ("valid.jsonl", "valid-labels.lst"):
            url = f"https://yonatanbisk.com/piqa/data/{name}"
            print(f"Downloading {url} ...", flush=True)
            urllib.request.urlretrieve(url, data_dir / name)
    rows = [json.loads(line) for line in jl.read_text(encoding="utf-8").splitlines() if line.strip()]
    labels = [int(line.strip()) for line in lb.read_text(encoding="utf-8").splitlines() if line.strip()]
    if len(rows) != len(labels):
        raise RuntimeError(f"PIQA mismatch: {len(rows)} rows vs {len(labels)} labels")
    for r, y in zip(rows, labels):
        r["label"] = y
    return rows


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default="http://127.0.0.1:8095/v1")
    ap.add_argument("--model", default="qwen3.8-flash-next-rocmfpx")
    ap.add_argument("--data-dir", required=True, help="Directory containing valid.jsonl and valid-labels.lst")
    ap.add_argument("--limit", type=int, default=0, help="Evaluate only first N items (0 = all 1,838)")
    ap.add_argument("--out-json", default="")
    args = ap.parse_args()

    health = wait_for_server(args.base_url)
    print(f"Connected to server: {health}", flush=True)
    items = load_piqa(Path(args.data_dir))
    if args.limit > 0:
        items = items[: args.limit]
    N = len(items)
    print(f"Running official log-likelihood PIQA on N={N} validation items (lm-eval exact spec)...", flush=True)

    c_acc = 0
    c_acc_norm = 0
    c_acc_tok_norm = 0
    records = []
    t0 = time.perf_counter()

    for idx, doc in enumerate(items):
        ctx = f"Question: {doc['goal']}\nAnswer:"
        sols = [doc["sol1"], doc["sol2"]]
        ctx_ids = tokenize(args.base_url, ctx)
        prompts = []
        eval_froms = []
        cont_lens_tok = []
        for sol in sols:
            full_ids = tokenize(args.base_url, f"{ctx} {sol}")
            lcp = 0
            lim = min(len(ctx_ids), len(full_ids))
            while lcp < lim and ctx_ids[lcp] == full_ids[lcp]:
                lcp += 1
            ef = max(1, min(lcp, len(full_ids) - 1))
            prompts.append(full_ids)
            eval_froms.append(ef)
            cont_lens_tok.append(max(1, len(full_ids) - ef))

        resp = post_json(
            f"{args.base_url.rstrip('/')}/completions",
            {
                "model": args.model,
                "prompt": prompts,
                "max_tokens": 0,
                "echo": True,
                "logprobs": 1,
                "eval_from": eval_froms,
            },
        )
        lls = []
        for ci, ef in enumerate(eval_froms):
            tlp = resp["choices"][ci]["logprobs"]["token_logprobs"]
            vals = [float(v) for v in tlp[ef:] if v is not None]
            lls.append(sum(vals))

        # Official lm-eval metrics:
        #   acc:      raw sum of continuation log-probs
        #   acc_norm: sum / len(choice_str) (character length normalization)
        ll_norm = [lls[0] / max(1, len(sols[0])), lls[1] / max(1, len(sols[1]))]
        ll_tnorm = [lls[0] / cont_lens_tok[0], lls[1] / cont_lens_tok[1]]

        pred_acc = 0 if lls[0] >= lls[1] else 1
        pred_norm = 0 if ll_norm[0] >= ll_norm[1] else 1
        pred_tnorm = 0 if ll_tnorm[0] >= ll_tnorm[1] else 1
        y = int(doc["label"])

        c_acc += int(pred_acc == y)
        c_acc_norm += int(pred_norm == y)
        c_acc_tok_norm += int(pred_tnorm == y)

        records.append({
            "idx": idx,
            "label": y,
            "ll": [round(lls[0], 5), round(lls[1], 5)],
            "ll_norm": [round(ll_norm[0], 6), round(ll_norm[1], 6)],
            "pred_acc": pred_acc,
            "pred_norm": pred_norm,
        })

        done = idx + 1
        if done % 100 == 0 or done == N:
            dt = time.perf_counter() - t0
            print(
                f"  [{done:4d}/{N}] acc={100.0*c_acc/done:5.2f}% | acc_norm={100.0*c_acc_norm/done:5.2f}% | "
                f"acc_tok_norm={100.0*c_acc_tok_norm/done:5.2f}% | {done/max(dt,1e-3):.1f} items/s ({dt:.1f}s)",
                flush=True,
            )

    dt = time.perf_counter() - t0
    p_acc = c_acc / N
    p_norm = c_acc_norm / N
    p_tnorm = c_acc_tok_norm / N
    se_acc = math.sqrt(p_acc * (1.0 - p_acc) / max(1, N - 1))
    se_norm = math.sqrt(p_norm * (1.0 - p_norm) / max(1, N - 1))
    se_tnorm = math.sqrt(p_tnorm * (1.0 - p_tnorm) / max(1, N - 1))

    print("\n=== OFFICIAL LOG-LIKELIHOOD PIQA RESULTS (lm-evaluation-harness spec) ===")
    print(f"Model         : {args.model}")
    print(f"Split / N     : validation / {N}")
    print(f"acc           : {100.0*p_acc:.2f}% +/- {100.0*se_acc:.2f}% ({c_acc}/{N})")
    print(f"acc_norm      : {100.0*p_norm:.2f}% +/- {100.0*se_norm:.2f}% ({c_acc_norm}/{N})")
    print(f"acc_tok_norm  : {100.0*p_tnorm:.2f}% +/- {100.0*se_tnorm:.2f}% ({c_acc_tok_norm}/{N})")
    print(f"Elapsed       : {dt:.1f}s ({N/max(dt,1e-3):.2f} items/s)")

    if args.out_json:
        Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out_json).write_text(json.dumps({
            "server": health,
            "model": args.model,
            "n": N,
            "acc": p_acc,
            "acc_stderr": se_acc,
            "acc_norm": p_norm,
            "acc_norm_stderr": se_norm,
            "acc_tok_norm": p_tnorm,
            "acc_tok_norm_stderr": se_tnorm,
            "elapsed_s": round(dt, 2),
            "records": records,
        }, indent=2))
        print(f"Saved full PIQA receipt to {args.out_json}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
