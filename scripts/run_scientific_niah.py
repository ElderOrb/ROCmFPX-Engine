#!/usr/bin/env python3
"""
Scientific Long-Context NIAH (Needle-In-A-Haystack) + RULER/NoLiMa Evaluation Harness.

Evaluates an OpenAI-compatible chat endpoint across:
  Part A: 2D Single-Needle Depth x Context-Length Heatmap (non-repeating natural prose)
  Part B: RULER-style Multi-Key Retrieval (4 needles + 8 lookalike decoys)
  Part C: RULER-style Multi-Value State Update (3 chronological updates, retrieve latest)
  Part D: NoLiMa-style No-Literal-Match Associative Recall (zero keyword overlap)

Every trial enforces temperature=0, cache_prompt=false, and non-repeating natural
prose slices (e.g. WikiText-2 raw) to eliminate repetition artifacts and cache leakage.
"""
import argparse
import json
import sys
import time
import urllib.request
from pathlib import Path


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


def chat(base_url: str, model: str, user_msg: str, max_tokens: int = 96,
         enable_thinking: bool = False) -> tuple[dict, float]:
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": "You are a precise archival retrieval assistant. Answer directly and concisely from the provided document."},
            {"role": "user", "content": user_msg},
        ],
        "temperature": 0.0,
        "max_tokens": max_tokens,
        "stream": False,
        "enable_thinking": enable_thinking,
        "chat_template_kwargs": {"enable_thinking": enable_thinking},
        "cache_prompt": False,
    }
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        f"{base_url.rstrip('/')}/chat/completions",
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=900) as resp:
        out = json.loads(resp.read().decode("utf-8"))
    wall = time.perf_counter() - t0
    return out, wall


def load_prose_paragraphs(path: Path) -> list[str]:
    text = path.read_text(encoding="utf-8", errors="ignore")
    paras = []
    for line in text.splitlines():
        s = line.strip()
        if len(s) >= 80 and not s.startswith("="):
            paras.append(s)
    if len(paras) < 200:
        raise RuntimeError(f"Haystack file {path} has too few prose paragraphs ({len(paras)})")
    return paras


def slice_haystack(paras: list[str], target_tokens: int, start_idx: int) -> tuple[list[str], int]:
    # Empirically calibrated for Qwen BPE on WikiText-2 English prose (~1.30 tokens/word).
    target_words = max(200, int(target_tokens / 1.30))
    chosen = []
    words = 0
    idx = start_idx
    n = len(paras)
    while words < target_words:
        p = paras[idx % n]
        chosen.append(p)
        words += len(p.split())
        idx += 1
    return chosen, idx % n


def inject_at_depths(chunks: list[str], insertions: list[tuple[float, str]]) -> str:
    # Insert items in reverse index order so earlier offsets remain exact.
    out = list(chunks)
    n = len(out)
    indexed = []
    for depth, text in insertions:
        pos = max(1, min(n - 1, int(round(n * depth))))
        indexed.append((pos, text))
    for pos, text in sorted(indexed, key=lambda x: x[0], reverse=True):
        out.insert(pos, f"\n{text}\n")
    return "\n\n".join(out)


def run_single_needle_grid(base_url: str, model: str, paras: list[str],
                           lengths: list[int], depths: list[float],
                           enable_thinking: bool) -> list[dict]:
    results = []
    cursor = 0
    codenames = [
        "COBALT", "AMBER", "GRANITE", "QUARTZ", "VERDANT", "OBSIDIAN",
        "CRIMSON", "INDIGO", "SOLARIS", "BOREAL", "CYPRESS", "FALCON",
    ]
    print("\n=== PART A: 2D Single-Needle Heatmap (Non-Repeating Natural Prose) ===", flush=True)
    trial_num = 0
    for target in lengths:
        for depth in depths:
            trial_num += 1
            chunks, cursor = slice_haystack(paras, target, cursor)
            code = f"{codenames[(trial_num * 3) % len(codenames)]}-{1000 + trial_num * 271}-{codenames[(trial_num * 5 + 1) % len(codenames)]}"
            needle = f"Archival Vault Notice: The verified decryption key for Sector {trial_num + 10} is {code}."
            doc = inject_at_depths(chunks, [(depth, needle)])
            prompt = (
                f"Read the following collection of encyclopedia excerpts carefully.\n\n{doc}\n\n"
                f"Question: According to the Archival Vault Notice hidden in the text above, "
                f"what is the exact verified decryption key for Sector {trial_num + 10}? "
                f"Reply with ONLY the exact key string."
            )
            resp, wall = chat(base_url, model, prompt, max_tokens=64, enable_thinking=enable_thinking)
            msg = resp["choices"][0]["message"]
            content = (msg.get("content") or "").strip()
            usage = resp.get("usage") or {}
            pt = usage.get("prompt_tokens", 0)
            ct = usage.get("completion_tokens", 0)
            passed = code in content
            rec = {
                "suite": "single_needle",
                "target_tokens": target,
                "actual_prompt_tokens": pt,
                "depth": depth,
                "expected": code,
                "reply": content,
                "passed": passed,
                "completion_tokens": ct,
                "wall_s": round(wall, 3),
                "approx_pp_tps": round(pt / max(wall, 1e-3), 1),
            }
            results.append(rec)
            mark = "PASS" if passed else "FAIL"
            print(
                f"  [{mark}] target={target:5d} actual={pt:5d} tok | depth={int(depth*100):2d}% | "
                f"wall={wall:5.2f}s | reply={content[:70]!r}",
                flush=True,
            )
    return results


def run_ruler_and_nolima(base_url: str, model: str, paras: list[str],
                         stress_lengths: list[int], enable_thinking: bool) -> list[dict]:
    results = []
    cursor = 5000
    print("\n=== PART B/C/D: RULER Multi-Key, State-Update, and NoLiMa Associative Stress Tests ===", flush=True)

    nolima_cases = [
        (
            "Actually, Clara spent last Thursday evening walking across the Charles Bridge before ordering a cold pilsner.",
            "Which person mentioned in the text recently visited the Czech Republic? Reply with ONLY the person's first name.",
            "Clara",
        ),
        (
            "Incidentally, Mateo left his worn leather notebook on a bench facing the Sagrada Familia right before sunset.",
            "Which person mentioned in the text recently visited Spain? Reply with ONLY the person's first name.",
            "Mateo",
        ),
        (
            "Before boarding her train, Nadia stopped by a small tea house beside the Kiyomizu-dera temple overlooking the maple trees.",
            "Which person mentioned in the text recently visited Japan? Reply with ONLY the person's first name.",
            "Nadia",
        ),
    ]

    for idx, target in enumerate(stress_lengths):
        # 1. RULER Multi-Key (4 real targets + 8 lookalike decoys)
        chunks, cursor = slice_haystack(paras, target, cursor)
        targets = [
            ("ALPHA-NODE", f"XK-{410 + idx * 17}-M9"),
            ("BETA-NODE",  f"QR-{625 + idx * 23}-T4"),
            ("GAMMA-NODE", f"ZN-{831 + idx * 31}-W7"),
            ("DELTA-NODE", f"PV-{249 + idx * 41}-K2"),
        ]
        decoys = [
            (0.08, "Telemetry Registry: Entry for EPSILON-NODE is recorded as DJ-910-L3."),
            (0.22, "Telemetry Registry: Entry for ZETA-NODE is recorded as HM-304-R8."),
            (0.31, "Telemetry Registry: Entry for ETA-NODE is recorded as CF-512-B6."),
            (0.47, "Telemetry Registry: Entry for THETA-NODE is recorded as WK-778-N1."),
            (0.58, "Telemetry Registry: Entry for IOTA-NODE is recorded as YP-195-S5."),
            (0.71, "Telemetry Registry: Entry for KAPPA-NODE is recorded as GV-642-C9."),
            (0.80, "Telemetry Registry: Entry for LAMBDA-NODE is recorded as BT-483-F2."),
            (0.92, "Telemetry Registry: Entry for SIGMA-NODE is recorded as NR-856-D7."),
        ]
        target_depths = [0.15, 0.40, 0.65, 0.86]
        ins = list(decoys)
        for (k, v), d in zip(targets, target_depths):
            ins.append((d, f"Telemetry Registry: Entry for {k} is recorded as {v}."))
        doc = inject_at_depths(chunks, ins)
        prompt = (
            f"Read the archive below carefully.\n\n{doc}\n\n"
            "Question: List the exact Telemetry Registry codes for ALPHA-NODE, BETA-NODE, GAMMA-NODE, and DELTA-NODE "
            "in the format `KEY: VALUE`, one per line."
        )
        resp, wall = chat(base_url, model, prompt, max_tokens=128, enable_thinking=enable_thinking)
        content = (resp["choices"][0]["message"].get("content") or "").strip()
        pt = (resp.get("usage") or {}).get("prompt_tokens", 0)
        found_cnt = sum(1 for _, v in targets if v in content)
        passed = (found_cnt == len(targets))
        results.append({
            "suite": "ruler_multikey",
            "target_tokens": target,
            "actual_prompt_tokens": pt,
            "expected": {k: v for k, v in targets},
            "found_count": found_cnt,
            "total_keys": len(targets),
            "reply": content,
            "passed": passed,
            "wall_s": round(wall, 3),
        })
        print(f"  [{'PASS' if passed else 'FAIL'}] RULER-MultiKey (4+8 decoys) | actual={pt:5d} tok | found={found_cnt}/4 | wall={wall:5.2f}s", flush=True)

        # 2. RULER Multi-Value Chronological State Update (must retrieve FINAL update)
        chunks, cursor = slice_haystack(paras, target, cursor)
        v1 = f"PHASE-INITIAL-{310 + idx * 11}"
        v2 = f"PHASE-REVISED-{520 + idx * 19}"
        v3 = f"PHASE-FINAL-{790 + idx * 29}"
        ins_upd = [
            (0.18, f"Dispatch Log (Step 1): The active beacon frequency tag has been set to {v1}."),
            (0.52, f"Dispatch Log (Step 2): Correction — the active beacon frequency tag is updated to {v2}, superseding {v1}."),
            (0.84, f"Dispatch Log (Step 3): Final override — the active beacon frequency tag is now {v3}, superseding all prior tags."),
        ]
        doc = inject_at_depths(chunks, ins_upd)
        prompt = (
            f"Read the archive below carefully.\n\n{doc}\n\n"
            "Question: After all corrections and overrides in the Dispatch Log, what is the FINAL active beacon frequency tag? "
            "Reply with ONLY the final tag."
        )
        resp, wall = chat(base_url, model, prompt, max_tokens=64, enable_thinking=enable_thinking)
        content = (resp["choices"][0]["message"].get("content") or "").strip()
        pt = (resp.get("usage") or {}).get("prompt_tokens", 0)
        passed = (v3 in content) and (v1 not in content) and (v2 not in content)
        results.append({
            "suite": "ruler_state_update",
            "target_tokens": target,
            "actual_prompt_tokens": pt,
            "expected": v3,
            "reply": content,
            "passed": passed,
            "wall_s": round(wall, 3),
        })
        print(f"  [{'PASS' if passed else 'FAIL'}] RULER-StateUpdate (3x)      | actual={pt:5d} tok | wall={wall:5.2f}s | reply={content[:60]!r}", flush=True)

        # 3. NoLiMa No-Literal-Match Associative Recall (50% depth — hardest lost-in-the-middle zone!)
        chunks, cursor = slice_haystack(paras, target, cursor)
        needle, question, ans = nolima_cases[idx % len(nolima_cases)]
        doc = inject_at_depths(chunks, [(0.50, needle)])
        prompt = f"Read the following collection of excerpts carefully.\n\n{doc}\n\nQuestion: {question}"
        resp, wall = chat(base_url, model, prompt, max_tokens=64, enable_thinking=enable_thinking)
        content = (resp["choices"][0]["message"].get("content") or "").strip()
        pt = (resp.get("usage") or {}).get("prompt_tokens", 0)
        passed = ans.lower() in content.lower()
        results.append({
            "suite": "nolima_associative",
            "target_tokens": target,
            "actual_prompt_tokens": pt,
            "depth": 0.50,
            "expected": ans,
            "reply": content,
            "passed": passed,
            "wall_s": round(wall, 3),
        })
        print(f"  [{'PASS' if passed else 'FAIL'}] NoLiMa-Associative (50%)    | actual={pt:5d} tok | wall={wall:5.2f}s | reply={content[:60]!r}", flush=True)

    return results


def print_heatmap(grid: list[dict], lengths: list[int], depths: list[float]) -> None:
    by_key = {(r["target_tokens"], r["depth"]): r for r in grid}
    print("\n=== 2D NIAH HEATMAP (Depth x Target Context Length) ===")
    hdr = "Depth \\ Len | " + " | ".join(f"{L//1024:>4d}K" for L in lengths)
    print(hdr)
    print("-" * len(hdr))
    for d in depths:
        cells = []
        for L in lengths:
            r = by_key.get((L, d))
            cells.append(" PASS" if (r and r["passed"]) else " FAIL")
        print(f"    {int(d*100):2d}%     | " + " | ".join(cells))
    passed = sum(1 for r in grid if r["passed"])
    print(f"\nSingle-Needle 2D Grid Score: {passed}/{len(grid)} ({100.0 * passed / max(1, len(grid)):.1f}%)")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default="http://127.0.0.1:8095/v1")
    ap.add_argument("--model", default="qwen3.8-flash-next-rocmfpx")
    ap.add_argument("--haystack", required=True, help="Path to non-repeating natural prose text file (e.g. wiki.train.raw)")
    ap.add_argument("--lengths", default="4096,8192,16384,32768,49152,65536")
    ap.add_argument("--depths", default="0.05,0.25,0.50,0.75,0.95")
    ap.add_argument("--stress-lengths", default="16384,32768,65536")
    ap.add_argument("--thinking", action="store_true", help="Enable reasoning trace during NIAH")
    ap.add_argument("--out-json", default="")
    args = ap.parse_args()

    health = wait_for_server(args.base_url)
    print(f"Connected to server: {health}", flush=True)
    paras = load_prose_paragraphs(Path(args.haystack))
    print(f"Loaded {len(paras)} natural prose paragraphs from {args.haystack}", flush=True)

    lengths = [int(x) for x in args.lengths.split(",") if x.strip()]
    depths = [float(x) for x in args.depths.split(",") if x.strip()]
    stress_lengths = [int(x) for x in args.stress_lengths.split(",") if x.strip()]

    t_start = time.perf_counter()
    grid = run_single_needle_grid(args.base_url, args.model, paras, lengths, depths, args.thinking)
    stress = run_ruler_and_nolima(args.base_url, args.model, paras, stress_lengths, args.thinking)
    total_s = time.perf_counter() - t_start

    print_heatmap(grid, lengths, depths)
    by_suite = {}
    for r in stress:
        by_suite.setdefault(r["suite"], []).append(r["passed"])
    for sname, vals in by_suite.items():
        print(f"{sname:22s}: {sum(vals)}/{len(vals)} ({100.0 * sum(vals) / len(vals):.1f}%)")
    all_recs = grid + stress
    tot_pass = sum(1 for r in all_recs if r["passed"])
    print(f"OVERALL SCIENTIFIC NIAH SCORE: {tot_pass}/{len(all_recs)} ({100.0 * tot_pass / len(all_recs):.1f}%) in {total_s:.1f}s")

    if args.out_json:
        Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out_json).write_text(json.dumps({
            "server": health,
            "model": args.model,
            "lengths": lengths,
            "depths": depths,
            "stress_lengths": stress_lengths,
            "total_seconds": round(total_s, 2),
            "results": all_recs,
        }, indent=2))
        print(f"Saved full JSON receipt to {args.out_json}")

    return 0 if tot_pass == len(all_recs) else 1


if __name__ == "__main__":
    sys.exit(main())
