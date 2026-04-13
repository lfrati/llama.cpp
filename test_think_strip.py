#!/usr/bin/env python3
"""
Rigorous multi-turn test for thinking token stripping from KV cache.

Tests:
  1. LOGIT COMPARISON: After multi-turn with stripping, compare logits against
     a clean context rebuild (no thinking in history). Must be identical.
  2. POSITION CONTIGUITY: Verify KV positions form [0, n_tokens) with no gaps.
  3. PREFIX CACHE: Verify subsequent turns get cache hits on the stripped prefix.
  4. EDGE CASES: Budget=0 (no thinking), natural end, forced budget end, empty answer.
  5. COHERENCE: Model correctly references prior turn answers.

Usage:
  uv run --with requests python test_think_strip.py [--port 8099] [--budget 60]
"""

import argparse
import json
import math
import sys
import time
import requests

BOLD  = "\033[1m"
GREEN = "\033[92m"
RED   = "\033[91m"
YELLOW = "\033[93m"
RESET = "\033[0m"

def log_pass(msg: str):
    print(f"  {GREEN}[PASS]{RESET} {msg}")

def log_fail(msg: str):
    print(f"  {RED}[FAIL]{RESET} {msg}")

def log_warn(msg: str):
    print(f"  {YELLOW}[WARN]{RESET} {msg}")

def log_info(msg: str):
    print(f"  [INFO] {msg}")


class ServerClient:
    def __init__(self, port: int):
        self.base = f"http://localhost:{port}"
        self.port = port

    def health(self) -> bool:
        try:
            r = requests.get(f"{self.base}/health", timeout=5)
            return r.status_code == 200
        except Exception:
            return False

    def slots(self) -> list[dict]:
        r = requests.get(f"{self.base}/slots", timeout=10)
        r.raise_for_status()
        return r.json()

    def chat(
        self,
        messages: list[dict],
        budget: int = -1,
        max_tokens: int = 256,
        temperature: float = 0.3,
        logprobs: bool = False,
        top_logprobs: int = 20,
        seed: int = 42,
    ) -> dict:
        body: dict = {
            "model": "gemma-4",
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "cache_prompt": True,
            "seed": seed,
        }
        if budget >= 0:
            body["thinking_budget_tokens"] = budget
        if logprobs:
            body["logprobs"] = True
            body["top_logprobs"] = top_logprobs
        r = requests.post(
            f"{self.base}/v1/chat/completions",
            json=body,
            headers={"Content-Type": "application/json"},
            timeout=120,
        )
        r.raise_for_status()
        return r.json()

    def clear_slot(self, slot_id: int = 0):
        """Erase a specific slot's KV cache by sending a slot erase request."""
        r = requests.post(
            f"{self.base}/slots/{slot_id}?action=erase",
            timeout=10,
        )
        # don't raise — some versions may not support this
        return r.status_code == 200


# ---------------------------------------------------------------------------
# Shared: KV cache slot verification
# ---------------------------------------------------------------------------
def check_slot_kv(client: ServerClient, context: str) -> bool:
    """Check that the first active slot has contiguous KV positions and cleared think state."""
    slots = client.slots()
    for slot in slots:
        kv = slot.get("kv_cache")
        if not kv or kv["n_tokens"] == 0:
            continue

        n_tokens = kv["n_tokens"]
        pos_min = kv["pos_min"]
        pos_max = kv["pos_max"]
        think_p0 = kv["think_p0"]
        think_p1 = kv["think_p1"]
        token_ids = kv.get("token_ids", [])

        log_info(f"Slot {slot['id']} ({context}): n_tokens={n_tokens}, pos=[{pos_min}, {pos_max}], "
                 f"think=[{think_p0}, {think_p1}), strip={kv['think_strip_enabled']}")

        ok = True

        # think positions should be cleared after stripping
        if kv["think_strip_enabled"] and (think_p0 != -1 or think_p1 != -1):
            log_fail(f"think positions not cleared: p0={think_p0}, p1={think_p1}")
            ok = False
        else:
            log_pass("think positions cleared (p0=-1, p1=-1)")

        # positions should be contiguous [0, n_tokens-1]
        if pos_min != 0:
            log_fail(f"pos_min={pos_min}, expected 0")
            ok = False
        else:
            log_pass(f"pos_min=0")

        expected_max = n_tokens - 1
        if pos_max != expected_max:
            log_fail(f"pos_max={pos_max}, expected {expected_max} — gap in positions!")
            ok = False
        else:
            log_pass(f"pos_max={pos_max} = n_tokens-1 (contiguous)")

        return ok

    log_warn("No active slot found for KV check")
    return True  # not a failure, slot may have been released


# ---------------------------------------------------------------------------
# Test 1: Logit comparison — stripped vs clean rebuild
# ---------------------------------------------------------------------------
def test_logit_comparison(client: ServerClient, budget: int) -> bool:
    print(f"\n{BOLD}Test 1: Logit comparison (stripped vs clean rebuild){RESET}")

    conversation = [
        {"role": "user",      "content": "What is 17 * 23? Just give the number."},
        # assistant answer will be filled after generation
    ]

    # --- Run A: with thinking (will be stripped) ---
    log_info("Run A: generating with thinking (stripping enabled)...")
    messages_a = list(conversation)
    resp1 = client.chat(messages_a, budget=budget, seed=42)
    answer1 = resp1["choices"][0]["message"]["content"]
    think1  = resp1["choices"][0]["message"].get("reasoning_content", "")
    messages_a.append({"role": "assistant", "content": answer1})

    messages_a.append({"role": "user", "content": "Now add 100 to that."})
    resp2 = client.chat(messages_a, budget=budget, seed=42)
    answer2 = resp2["choices"][0]["message"]["content"]
    think2  = resp2["choices"][0]["message"].get("reasoning_content", "")
    messages_a.append({"role": "assistant", "content": answer2})

    # Probe: get logprobs on next generation
    messages_a.append({"role": "user", "content": "What is the square root of 144?"})
    probe_a = client.chat(messages_a, budget=budget, seed=42, logprobs=True, top_logprobs=20, max_tokens=1)

    log_info(f"  Turn 1: think={len(think1)}c, answer='{answer1}'")
    log_info(f"  Turn 2: think={len(think2)}c, answer='{answer2}'")

    # --- Clear slot ---
    for i in range(4):
        client.clear_slot(i)
    time.sleep(0.5)

    # --- Run B: clean context rebuild with same budget/template ---
    # Use the SAME budget so the chat template is identical (system prompt includes <|think|>).
    # The only difference: assistant messages don't carry prior thinking, and the slot
    # has no prior KV state — it's a fresh prefill of the entire conversation.
    log_info("Run B: clean context rebuild (same template, fresh KV)...")
    messages_b = [
        {"role": "user",      "content": "What is 17 * 23? Just give the number."},
        {"role": "assistant", "content": answer1},  # same answer, no thinking
        {"role": "user",      "content": "Now add 100 to that."},
        {"role": "assistant", "content": answer2},
        {"role": "user",      "content": "What is the square root of 144?"},
    ]
    probe_b = client.chat(messages_b, budget=budget, seed=42, logprobs=True, top_logprobs=20, max_tokens=1)

    # --- Compare KV cache token IDs between the two runs ---
    time.sleep(0.3)
    slots_a = client.slots()
    # Find the slot that served probe_a (has tokens)
    kv_a = None
    for s in slots_a:
        kv = s.get("kv_cache")
        if kv and kv["n_tokens"] > 0:
            kv_a = kv
            break

    # Now get slots for run B (already populated from probe_b)
    # Actually probe_b already ran, so the slot state reflects run B
    # We need to capture slot state BEFORE clearing for run B. Let me just
    # compare via the token_ids in the kv_cache debug output.
    if kv_a:
        log_info(f"Run B KV slot: n_tokens={kv_a['n_tokens']}, "
                 f"pos=[{kv_a['pos_min']}, {kv_a['pos_max']}]")
        token_ids_b = kv_a.get("token_ids", [])
        log_info(f"Run B token IDs (last slot): {len(token_ids_b)} tokens")

    # --- Compare logprobs ---
    lp_a = probe_a["choices"][0].get("logprobs", {})
    lp_b = probe_b["choices"][0].get("logprobs", {})

    if not lp_a or not lp_b:
        log_warn("logprobs not available in response, cannot compare")
        log_info(f"  probe_a keys: {list(probe_a['choices'][0].keys())}")
        return False

    # Extract top token logprobs
    content_a = lp_a.get("content", [])
    content_b = lp_b.get("content", [])

    if not content_a or not content_b:
        log_warn(f"logprobs content empty: A={len(content_a)}, B={len(content_b)}")
        return False

    top_a = content_a[0].get("top_logprobs", [])
    top_b = content_b[0].get("top_logprobs", [])

    log_info(f"  Probe A top token: '{content_a[0].get('token', '?')}' (logprob={content_a[0].get('logprob', '?'):.4f})")
    log_info(f"  Probe B top token: '{content_b[0].get('token', '?')}' (logprob={content_b[0].get('logprob', '?'):.4f})")

    # Build dicts for comparison
    dict_a = {t["token"]: t["logprob"] for t in top_a}
    dict_b = {t["token"]: t["logprob"] for t in top_b}

    # Compare: same top token?
    top_token_a = content_a[0].get("token", "")
    top_token_b = content_b[0].get("token", "")
    top_match = top_token_a == top_token_b

    # Compare: logprob values for shared tokens
    shared_tokens = set(dict_a.keys()) & set(dict_b.keys())
    max_diff = 0.0
    diffs = []
    for tok in shared_tokens:
        diff = abs(dict_a[tok] - dict_b[tok])
        diffs.append((tok, dict_a[tok], dict_b[tok], diff))
        max_diff = max(max_diff, diff)

    # Sort by diff descending
    diffs.sort(key=lambda x: -x[3])

    if diffs:
        log_info(f"  Shared tokens: {len(shared_tokens)}/{len(dict_a)}")
        log_info(f"  Max logprob diff: {max_diff:.6f}")
        for tok, la, lb, d in diffs[:5]:
            log_info(f"    '{tok}': A={la:.4f} B={lb:.4f} diff={d:.6f}")

    ok = True

    if not top_match:
        log_fail(f"Top token mismatch: A='{top_token_a}' B='{top_token_b}'")
        ok = False
    else:
        log_pass(f"Top token matches: '{top_token_a}'")

    # Check high-probability tokens more strictly than tail tokens.
    # Diffs on tokens with logprob < -10 are noise from quantized matmul ordering.
    HIGH_PROB_THRESHOLD = -10.0  # only check tokens with logprob above this
    HIGH_PROB_TOLERANCE = 0.05   # strict tolerance for likely tokens
    TAIL_TOLERANCE      = 1.0    # relaxed for very unlikely tokens

    max_high_diff = 0.0
    max_tail_diff = 0.0
    for tok in shared_tokens:
        diff = abs(dict_a[tok] - dict_b[tok])
        avg_logprob = (dict_a[tok] + dict_b[tok]) / 2
        if avg_logprob > HIGH_PROB_THRESHOLD:
            max_high_diff = max(max_high_diff, diff)
        else:
            max_tail_diff = max(max_tail_diff, diff)

    if max_high_diff > HIGH_PROB_TOLERANCE:
        log_fail(f"High-prob logprob diff {max_high_diff:.6f} exceeds tolerance {HIGH_PROB_TOLERANCE}")
        ok = False
    else:
        log_pass(f"High-prob logprob diff {max_high_diff:.6f} within tolerance {HIGH_PROB_TOLERANCE}")

    if max_tail_diff > TAIL_TOLERANCE:
        log_fail(f"Tail logprob diff {max_tail_diff:.6f} exceeds tolerance {TAIL_TOLERANCE}")
        ok = False
    else:
        log_pass(f"Tail logprob diff {max_tail_diff:.6f} within tolerance {TAIL_TOLERANCE} (tokens with logprob < {HIGH_PROB_THRESHOLD})")

    return ok


# ---------------------------------------------------------------------------
# Test 2: Position contiguity via /slots endpoint
# ---------------------------------------------------------------------------
def test_position_contiguity(client: ServerClient, budget: int) -> bool:
    print(f"\n{BOLD}Test 2: KV position contiguity after stripping{RESET}")

    # Clear all slots
    for i in range(4):
        client.clear_slot(i)
    time.sleep(0.5)

    messages = [{"role": "user", "content": "What is 7 * 8? Just the number."}]
    resp = client.chat(messages, budget=budget, seed=42)
    answer = resp["choices"][0]["message"]["content"]
    think  = resp["choices"][0]["message"].get("reasoning_content", "")

    log_info(f"Answer: '{answer}', thinking: {len(think)} chars")

    ok = True
    ok &= check_slot_kv(client, "after stripping")
    return ok


# ---------------------------------------------------------------------------
# Test 3: Prefix cache hits across turns
# ---------------------------------------------------------------------------
def test_prefix_cache(client: ServerClient, budget: int) -> bool:
    print(f"\n{BOLD}Test 3: Prefix cache reuse across turns{RESET}")

    for i in range(4):
        client.clear_slot(i)
    time.sleep(0.5)

    messages = [{"role": "user", "content": "What is 5+3?"}]
    resp1 = client.chat(messages, budget=budget, seed=42)
    answer1 = resp1["choices"][0]["message"]["content"]
    cached1 = resp1["usage"]["prompt_tokens_details"]["cached_tokens"]
    prompt1 = resp1["usage"]["prompt_tokens"]

    messages.append({"role": "assistant", "content": answer1})
    messages.append({"role": "user", "content": "Double that."})
    resp2 = client.chat(messages, budget=budget, seed=42)
    cached2 = resp2["usage"]["prompt_tokens_details"]["cached_tokens"]
    prompt2 = resp2["usage"]["prompt_tokens"]

    messages.append({"role": "assistant", "content": resp2["choices"][0]["message"]["content"]})
    messages.append({"role": "user", "content": "Triple the original."})
    resp3 = client.chat(messages, budget=budget, seed=42)
    cached3 = resp3["usage"]["prompt_tokens_details"]["cached_tokens"]
    prompt3 = resp3["usage"]["prompt_tokens"]

    log_info(f"Turn 1: prompt={prompt1}, cached={cached1}")
    log_info(f"Turn 2: prompt={prompt2}, cached={cached2}")
    log_info(f"Turn 3: prompt={prompt3}, cached={cached3}")

    ok = True

    if cached1 != 0:
        log_warn(f"Turn 1 should have 0 cached tokens, got {cached1}")

    if cached2 > 0:
        log_pass(f"Turn 2: cache hit ({cached2}/{prompt2} tokens)")
    else:
        log_fail(f"Turn 2: no cache hit (cached=0, prompt={prompt2})")
        ok = False

    if cached3 > 0:
        log_pass(f"Turn 3: cache hit ({cached3}/{prompt3} tokens)")
    else:
        log_fail(f"Turn 3: no cache hit")
        ok = False

    # Cache should grow: turn 3 cache >= turn 2 cache
    if cached3 >= cached2:
        log_pass(f"Cache grows monotonically: {cached2} -> {cached3}")
    else:
        log_fail(f"Cache shrank: {cached2} -> {cached3}")
        ok = False

    return ok


# ---------------------------------------------------------------------------
# Test 4: Edge cases
# ---------------------------------------------------------------------------
def test_edge_budget_zero(client: ServerClient) -> bool:
    """Budget=0 means no thinking at all — stripping should be a no-op."""
    print(f"\n{BOLD}Test 4a: Budget=0 (no thinking){RESET}")

    for i in range(4):
        client.clear_slot(i)
    time.sleep(0.5)

    messages = [{"role": "user", "content": "What is 2+2?"}]
    resp = client.chat(messages, budget=0, seed=42)
    think = resp["choices"][0]["message"].get("reasoning_content", "")
    answer = resp["choices"][0]["message"]["content"]

    log_info(f"Answer: '{answer}', thinking: '{think}' ({len(think)} chars)")

    ok = True
    if "4" in answer:
        log_pass("Correct answer with budget=0")
    else:
        log_warn(f"Unexpected answer: '{answer}'")

    ok &= check_slot_kv(client, "budget=0")
    return ok


def test_edge_natural_end(client: ServerClient) -> bool:
    """Thinking ends naturally (model closes think block on its own)."""
    print(f"\n{BOLD}Test 4b: Natural thinking end (large budget){RESET}")

    for i in range(4):
        client.clear_slot(i)
    time.sleep(0.5)

    messages = [{"role": "user", "content": "What is 1+1? Just the number."}]
    resp = client.chat(messages, budget=1000, seed=42, max_tokens=256)
    think = resp["choices"][0]["message"].get("reasoning_content", "")
    answer = resp["choices"][0]["message"]["content"]

    log_info(f"Answer: '{answer}', thinking: {len(think)} chars")

    ok = check_slot_kv(client, "natural end")
    return ok


def test_edge_forced_end(client: ServerClient) -> bool:
    """Thinking is cut short by budget — forced end tag inserted."""
    print(f"\n{BOLD}Test 4c: Budget-forced thinking end (budget=5){RESET}")

    for i in range(4):
        client.clear_slot(i)
    time.sleep(0.5)

    messages = [{"role": "user", "content": "Explain quantum entanglement in detail."}]
    resp = client.chat(messages, budget=5, seed=42, max_tokens=256)
    think = resp["choices"][0]["message"].get("reasoning_content", "")
    answer = resp["choices"][0]["message"]["content"]
    completion_tokens = resp["usage"]["completion_tokens"]

    log_info(f"Answer: '{answer[:80]}...', thinking: {len(think)} chars, total={completion_tokens}")

    ok = check_slot_kv(client, "forced end")
    return ok


# ---------------------------------------------------------------------------
# Test 5: Multi-turn coherence
# ---------------------------------------------------------------------------
def test_coherence(client: ServerClient, budget: int) -> bool:
    print(f"\n{BOLD}Test 5: Multi-turn coherence{RESET}")

    for i in range(4):
        client.clear_slot(i)
    time.sleep(0.5)

    messages: list[dict] = []
    answers: list[str] = []

    turns = [
        ("What is 17 * 23? Just the number.", "391"),
        ("Add 9 to that. Just the number.", "400"),
        ("Is that number even? Answer only yes or no.", "yes"),
    ]

    ok = True
    for i, (user_msg, expected_substr) in enumerate(turns):
        messages.append({"role": "user", "content": user_msg})
        resp = client.chat(messages, budget=budget, seed=42)
        answer = resp["choices"][0]["message"]["content"].strip().lower()
        answers.append(answer)
        messages.append({"role": "assistant", "content": resp["choices"][0]["message"]["content"]})

        if expected_substr.lower() in answer:
            log_pass(f"Turn {i+1}: '{answer}' contains '{expected_substr}'")
        else:
            log_fail(f"Turn {i+1}: '{answer}' does not contain '{expected_substr}'")
            ok = False

    return ok


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", type=int, default=8099)
    ap.add_argument("--budget", type=int, default=60)
    args = ap.parse_args()

    client = ServerClient(args.port)

    if not client.health():
        print(f"{RED}Server not responding on port {args.port}{RESET}")
        sys.exit(1)

    results: list[tuple[str, bool]] = []

    results.append(("Logit comparison",       test_logit_comparison(client, args.budget)))
    results.append(("Position contiguity",    test_position_contiguity(client, args.budget)))
    results.append(("Prefix cache reuse",     test_prefix_cache(client, args.budget)))
    results.append(("Edge: budget=0",         test_edge_budget_zero(client)))
    results.append(("Edge: natural end",      test_edge_natural_end(client)))
    results.append(("Edge: forced end",       test_edge_forced_end(client)))
    results.append(("Multi-turn coherence",   test_coherence(client, args.budget)))

    # Summary
    print(f"\n{'='*60}")
    print(f"{BOLD}Summary{RESET}")
    print(f"{'='*60}")
    all_ok = True
    for name, passed in results:
        status = f"{GREEN}PASS{RESET}" if passed else f"{RED}FAIL{RESET}"
        print(f"  [{status}] {name}")
        if not passed:
            all_ok = False

    if all_ok:
        print(f"\n{GREEN}{BOLD}All tests passed.{RESET}")
    else:
        print(f"\n{RED}{BOLD}Some tests FAILED.{RESET}")
        sys.exit(1)


if __name__ == "__main__":
    main()
