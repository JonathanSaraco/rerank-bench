"""Ask an LLM which side each labelled text is on, and compare with stance_auroc.py.

The LLM picks one letter: supports, contradicts, or neither. The score is
P(supports) - P(contradicts), read from the probabilities of the letters rather than from written
text, so it can be ranked like the NLI score. Each text is asked twice with the first two letters
swapped, and the scores averaged, because LLMs can favour a letter.

Texts are the same sample stance_auroc.py scores (same seed and --max-per-side).

DeepSeek (needs DEEPSEEK_API_KEY in the environment; never commit it):
    uv run python scripts/llm_judge.py --model deepseek-v4-pro --data cache/maud.json \\
        --out results/maud_deepseek
Local model, on Apple silicon, in its own environment so the project's packages are untouched:
    PYTHONPATH=src uv run --no-project --python 3.12 --with mlx-lm \\
        python scripts/llm_judge.py --data cache/maud.json --out results/maud_llm
Finished answers are saved as they come, so a stopped run can be restarted.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import random
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from rerank_bench.diagnostics import auroc, bootstrap_auroc_ci

PROMPT = """Read the text and the statement. Decide what the text says about the statement.

Text:
\"\"\"
{text}
\"\"\"

Statement: {claim}

{a}
{b}
C. The text does neither, or does not say.

Judge only by what the text says. Pay attention to exceptions, conditions, and exact wording.
Answer with one letter: A, B, or C."""
SUPPORTS = "The text supports the statement, or means it is true."
CONTRADICTS = "The text contradicts the statement, or means it is false."


def build_prompt(text: str, claim: str, swapped: bool) -> str:
    first, second = (CONTRADICTS, SUPPORTS) if swapped else (SUPPORTS, CONTRADICTS)
    return PROMPT.format(text=text, claim=claim, a=f"A. {first}", b=f"B. {second}")


def sample(data: dict, max_per_side: int, seed: int) -> list[tuple[str, str, str]]:
    """(claim id, side, doc id), drawn exactly as in stance_auroc.py."""
    rng, out = random.Random(seed), []
    for cid in sorted({q.rsplit(":", 1)[0] for q in data["queries"]}):
        pro, con = sorted(data["qrels"][f"{cid}:pro"]), sorted(data["qrels"][f"{cid}:con"])
        rng.shuffle(pro)
        rng.shuffle(con)
        out += [(cid, "pro", d) for d in pro[:max_per_side]]
        out += [(cid, "con", d) for d in con[:max_per_side]]
    return out


def letters_from_logprobs(top: list[dict]) -> tuple[np.ndarray, float]:
    """Like MlxJudge.letter_probs, from an API's list of likely first tokens ("A", " A", ...)."""
    got = np.zeros(3)
    for t in top:
        letter = t["token"].strip()
        if letter in ("A", "B", "C"):
            got["ABC".index(letter)] += math.exp(t["logprob"])
    if got.sum() == 0:
        raise ValueError(f"No A, B, or C among the likely tokens: "
                         f"{[(t['token'], round(t['logprob'], 1)) for t in top]}")
    return got / got.sum(), float(got.sum())


class DeepSeekJudge:
    """Thinking is off, because the letter probabilities are needed instead of a written answer.

    The reply is started for the model with `prefix` (a beta feature), so that the next token is
    the letter and not the start of a sentence. Temperature stays at 1: at 0 the API reports every
    token but the top one as -9999.
    """

    def __init__(self, model_name: str, prefix: str = "Answer:",
                 url: str = "https://api.deepseek.com/beta/chat/completions"):
        self.model_name, self.prefix, self.url = model_name, prefix, url
        self.key = os.environ.get("DEEPSEEK_API_KEY", "")
        if not self.key:
            raise SystemExit("Set DEEPSEEK_API_KEY first.")

    def letter_probs(self, prompt: str) -> tuple[np.ndarray, float]:
        return letters_from_logprobs(self.top_tokens(prompt))

    def top_tokens(self, prompt: str) -> list[dict]:
        messages = [{"role": "user", "content": prompt}]
        if self.prefix:
            messages.append({"role": "assistant", "content": self.prefix, "prefix": True})
        body = json.dumps({
            "model": self.model_name, "messages": messages,
            "thinking": {"type": "disabled"}, "temperature": 1, "max_tokens": 1,
            "logprobs": True, "top_logprobs": 20,
        }).encode()
        req = urllib.request.Request(self.url, data=body, headers={
            "Content-Type": "application/json", "Authorization": f"Bearer {self.key}"})
        for attempt in range(6):
            try:
                with urllib.request.urlopen(req, timeout=120) as resp:
                    answer = json.load(resp)
                content = (answer["choices"][0].get("logprobs") or {}).get("content")
                if content:
                    return content[0]["top_logprobs"]
                if attempt == 5:  # an empty reply; asking again usually works
                    raise SystemExit("DeepSeek kept sending empty replies.")
            except urllib.error.HTTPError as e:
                if e.code not in (429, 500, 502, 503) or attempt == 5:
                    raise SystemExit(f"DeepSeek error {e.code}: {e.read().decode()[:300]}") from None
            except (urllib.error.URLError, TimeoutError):
                if attempt == 5:
                    raise
            time.sleep(2 ** attempt)
        raise AssertionError("unreachable")


class MlxJudge:
    def __init__(self, model_name: str):
        from mlx_lm import load

        self.model, self.tokenizer = load(model_name)
        self.letters = [self.tokenizer.encode(x, add_special_tokens=False)[0] for x in "ABC"]

    def letter_probs(self, prompt: str) -> tuple[np.ndarray, float]:
        """P(A), P(B), P(C) scaled to sum to 1, and the total probability those letters had."""
        import mlx.core as mx

        ids = self.tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}], add_generation_prompt=True, enable_thinking=False)
        p = mx.softmax(self.model(mx.array([ids]))[0, -1].astype(mx.float32))
        got = np.array([float(p[i]) for i in self.letters])
        return got / got.sum(), float(got.sum())


def judge_text(judge, text: str, claim: str) -> tuple[list[list[float]], float]:
    """[supports, contradicts, neither] for each letter order, and the lower letter mass."""
    probs, mass = [], []
    for swapped in (False, True):
        q, m = judge.letter_probs(build_prompt(text, claim, swapped))
        probs.append([round(float(x), 5) for x in (q[[1, 0, 2]] if swapped else q)])
        mass.append(m)
    return probs, round(min(mass), 4)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="cache/maud.json")
    p.add_argument("--model", default="mlx-community/Qwen3.5-9B-MLX-4bit")
    p.add_argument("--max-per-side", type=int, default=100)
    p.add_argument("--limit", type=int, help="only judge this many texts, as a trial; no scores")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--pairs", help="judge the pairs listed by llm_rerank.py instead; no scores")
    p.add_argument("--out", required=True)
    args = p.parse_args()

    data = json.loads(Path(args.data).read_text())
    if args.pairs:
        items = [(cid, "", doc) for cid, doc in json.loads(Path(args.pairs).read_text())]
    else:
        items = sample(data, args.max_per_side, args.seed)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    log = out / ("answers.jsonl" if args.pairs else "llm_answers.jsonl")
    done = {}
    if log.exists():
        for line in log.read_text().splitlines():
            r = json.loads(line)
            if r["model"] == args.model:
                done[r["claim"], r["doc"]] = r

    remote = args.model.startswith("deepseek")
    judge, t0 = (DeepSeekJudge if remote else MlxJudge)(args.model), time.perf_counter()

    def ask(item: tuple[str, str, str]) -> dict:
        cid, side, doc = item
        probs, mass = judge_text(judge, data["docs"][doc], data["claims"][f"{cid}:pro"])
        return {"model": args.model, "claim": cid, "side": side, "doc": doc,
                "probs": probs, "letter_mass": mass}

    todo = [i for i in items if (i[0], i[2]) not in done][: args.limit]
    # The local model runs one text at a time, in this thread; the API takes several at once.
    pool = ThreadPoolExecutor(8) if remote else None
    with log.open("a") as f:
        for n, r in enumerate(pool.map(ask, todo) if pool else map(ask, todo), 1):
            done[r["claim"], r["doc"]] = r
            f.write(json.dumps(r) + "\n")
            f.flush()
            if n % 50 == 0:
                print(f"{n}/{len(todo)}  {time.perf_counter() - t0:.0f}s", flush=True)
    if args.limit or args.pairs:
        print(f"Done: {len(todo)} texts, lowest letter mass "
              f"{min((r['letter_mass'] for r in done.values()), default=0)}")
        return

    rows = []
    for cid in sorted({c for c, _, _ in items}):
        score = {"pro": [], "con": []}
        picks = {"pro": [], "con": []}
        for c, side, doc in items:
            if c == cid:
                mean = np.mean(done[c, doc]["probs"], axis=0)
                score[side].append(mean[0] - mean[1])
                picks[side].append(int(mean.argmax()))
        lo, hi = bootstrap_auroc_ci(score["pro"], score["con"])
        rows.append({
            "claim": cid, "n_pro": len(score["pro"]), "n_con": len(score["con"]),
            "auroc": round(auroc(score["pro"], score["con"]), 3),
            "ci_low": round(lo, 3), "ci_high": round(hi, 3),
            "pro_called_supports": round(float(np.mean([x == 0 for x in picks["pro"]])), 3),
            "con_called_contradicts": round(float(np.mean([x == 1 for x in picks["con"]])), 3),
            "called_neither": round(float(np.mean([x == 2 for x in picks["pro"] + picks["con"]])), 3),
        })
        print(rows[-1])
    print(f"mean AUROC {np.mean([r['auroc'] for r in rows]):.3f}   "
          f"lowest letter mass {min(done[c, d]['letter_mass'] for c, _, d in items)}")
    with (out / "llm_auroc.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
