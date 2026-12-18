"""Freeze independent training-source questions before any model outputs."""

import hashlib
import json
import os
import re
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pyarrow.parquet as pq
import requests
from datasets import Dataset

from .records import save, sha

DATA = Path(os.environ["RAPS_DATA"])
REPOS = {
    "openr1": ("open-r1/OpenR1-Math-220k", "default", "e4e141ec9dea9f8326f4d347be56105859b2bd68"),
    "codecontests": (
        "deepmind/code_contests",
        "default",
        "802411c3010cb00d1b05bad57ca77365a3c699d6",
    ),
    "mbpp": ("google-research-datasets/mbpp", "full", "4bb6404fdc6cacfda99d4ac4205087b89d32030c"),
}
COUNTS = {
    "gsm": 100,
    "math": 150,
    "openr1": 150,
    "mmlu": 150,
    "arc": 50,
    "codecontests": 150,
    "mbpp": 50,
}


def digest(s):
    return hashlib.sha256(s.encode()).hexdigest()


def norm(s):
    return " ".join(re.findall(r"\w+", s.lower()))


def grams(s):
    w = norm(s).split()
    return {" ".join(w[i : i + 30]) for i in range(len(w) - 29)}


def fetch(job):
    family, offset = job
    p = DATA / "raw" / f"{family}_{offset}.json"
    if p.exists():
        return family, json.loads(p.read_text())
    repo, config, rev = REPOS[family]
    r = requests.get(
        "https://datasets-server.huggingface.co/rows",
        params=dict(dataset=repo, config=config, split="train", offset=offset, length=100),
        timeout=120,
    )
    r.raise_for_status()
    d = r.json()
    keep = {
        "openr1": ["problem", "answer", "source", "uuid", "problem_type", "question_type"],
        "codecontests": [
            "name",
            "description",
            "public_tests",
            "private_tests",
            "generated_tests",
            "input_file",
            "output_file",
            "source",
            "cf_rating",
        ],
        "mbpp": ["task_id", "text", "code", "test_list", "test_setup_code", "challenge_test_list"],
    }[family]
    rows = []
    for row in d["rows"]:
        if set(row.get("truncated_cells", [])) & set(keep):
            continue
        rows.append({"index": row["row_idx"], **{k: row["row"][k] for k in keep}})
    save(p, rows)
    print("FETCH", family, offset, len(rows), flush=True)
    return family, rows


def main():
    DATA.mkdir(parents=True, exist_ok=True)
    if (DATA / "COMPLETE").exists():
        m = json.loads((DATA / "manifest.json").read_text())
        assert sha(DATA / "questions.json") == m["questions_sha256"]
        print("DATA_FROZEN", m["counts"])
        return
    # The rows service serves current revision. Verify it before and after fetch and archive retained fields.
    for repo, config, rev in REPOS.values():
        r = requests.get("https://huggingface.co/api/datasets/" + repo, timeout=60)
        r.raise_for_status()
        assert r.json()["sha"] == rev, (repo, "revision changed")
    jobs = (
        [("openr1", i) for i in [0, 10000, 15000, 20000, 25000, 30000, 40000, 50000, 60000]]
        + [("codecontests", i) for i in [1000, 3000, 6000, 9000, 12000]]
        + [("mbpp", 0), ("mbpp", 100)]
    )
    fetched = defaultdict(list)
    with ThreadPoolExecutor(4) as pool:
        for f, rows in pool.map(fetch, jobs):
            fetched[f].extend(rows)
    for repo, config, rev in REPOS.values():
        r = requests.get("https://huggingface.co/api/datasets/" + repo, timeout=60)
        r.raise_for_status()
        assert r.json()["sha"] == rev
    candidates = defaultdict(list)

    def add(f, identity, q, gold, task, group=None, **extra):
        candidates[f].append(
            dict(
                sample_id=f + ":" + str(identity),
                family=f,
                group=group or f,
                question=q,
                gold=gold,
                task=task,
                question_sha256=digest(norm(q)),
                **extra,
            )
        )

    old = Path(os.environ["RAPS_PARQUET"])
    for f in ["gsm", "math", "arc"]:
        for p in sorted((old / f).rglob("*.parquet")):
            for i, r in enumerate(pq.read_table(p).to_pylist()):
                identity = str(p.relative_to(old / f)) + ":" + str(i)
                if f == "gsm":
                    add(f, identity, r["question"], r["answer"].split("####")[-1].strip(), "gsm8k")
                elif f == "math":
                    add(
                        f,
                        identity,
                        r["problem"],
                        r["solution"],
                        "math_500",
                        group="math/" + p.parent.name,
                    )
                elif len(r["choices"]["text"]) == 4:
                    labels = r["choices"]["label"]
                    idx = labels.index(r["answerKey"])
                    q = (
                        r["question"]
                        + "\n"
                        + "\n".join(a + ". " + b for a, b in zip("ABCD", r["choices"]["text"]))
                    )
                    add(f, identity, q, "ABCD"[idx], "gpqa_diamond")
    for r in fetched["openr1"]:
        # Reliable short scalar/expression answers, no historical AIME or named target contests.
        q = r["problem"]
        a = r["answer"]
        if not isinstance(a, str) or not a.strip() or len(a) > 128:
            continue
        if re.search(r"aime|amc|gpqa|gsm8k|math.?500|livecodebench", q + " " + r["source"], re.I):
            continue
        if re.search(r"prove|show that|证明|https?://|!\[|<img", q, re.I):
            continue
        if re.search(r"[=;\n]", a) or a.lower().strip() in ("yes", "no", "true", "false"):
            continue
        add(
            "openr1",
            r["uuid"],
            q,
            "\\boxed{" + a + "}",
            "math_500",
            group="openr1/" + r["problem_type"],
        )
    cache = Path(os.environ["HF_DATASETS_CACHE"])
    stem = {
        "college_physics",
        "college_chemistry",
        "college_biology",
        "college_mathematics",
        "college_computer_science",
        "electrical_engineering",
        "astronomy",
        "anatomy",
        "medical_genetics",
        "conceptual_physics",
        "high_school_physics",
        "high_school_chemistry",
    }
    for p in sorted((cache / "hails___mmlu_no_train").glob("*/**/*-validation.arrow")):
        subject = p.relative_to(cache / "hails___mmlu_no_train").parts[0]
        for i, r in enumerate(Dataset.from_file(str(p))):
            q = r["question"] + "\n" + "\n".join(a + ". " + b for a, b in zip("ABCD", r["choices"]))
            add(
                "mmlu",
                subject + ":" + str(i),
                q,
                "ABCD"[r["answer"]],
                "gpqa_diamond",
                group="mmlu/stem" if subject in stem else "mmlu/other",
                subject=subject,
            )
    for r in fetched["codecontests"]:
        if r["input_file"] or r["output_file"]:
            continue
        tests = {"input": [], "output": []}
        for key in ("public_tests", "private_tests", "generated_tests"):
            tests["input"] += r[key]["input"]
            tests["output"] += r[key]["output"]
        assert len(tests["input"]) == len(tests["output"])
        if not tests["input"] or len(r["description"]) > 18000:
            continue
        add(
            "codecontests",
            r["index"],
            r["description"],
            None,
            "code",
            group="codecontests",
            tests=tests,
            public_tests=r["public_tests"],
            source_name=r["name"],
        )
    for r in fetched["mbpp"]:
        tests = r["test_list"] + r["challenge_test_list"]
        if not tests:
            continue
        # Function name/signature must be specified; official examples are part of task input.
        q = r["text"] + "\nYour solution must satisfy these examples:\n" + "\n".join(r["test_list"])
        add(
            "mbpp",
            r["task_id"],
            q,
            None,
            "code",
            tests=tests,
            test_setup_code=r["test_setup_code"],
            reference_code=r["code"],
        )
    # Full locally cached target tests and explicit MMLU few-shot dev examples.
    blocked = set()
    audit = []
    patterns = [
        "**/gsm8k-test.arrow",
        "**/math-500-test.arrow",
        "**/gpqa-*.arrow",
        "**/aime25-*.arrow",
        "**/aime_2025-*.arrow",
        "**/mmlu-pro-test.arrow",
        "**/mmlu-pro-validation.arrow",
        "**/mmlu_pro-test.arrow",
        "**/mmlu_pro-validation.arrow",
        "**/code_generation_lite-test.arrow",
        "hails___mmlu_no_train/**/*-dev.arrow",
    ]
    paths = sorted(set(p for pat in patterns for p in cache.glob(pat)))
    covered = set()
    for p in paths:
        if "gpqa" in str(p) and "diamond" not in str(p):
            continue
        d = Dataset.from_file(str(p))
        audit.append(dict(path=str(p), sha256=sha(p), rows=len(d)))
        for r in d:
            for field in ["question", "Question", "problem", "question_content", "Problem"]:
                if isinstance(r.get(field), str):
                    blocked.add(norm(r[field]))
                    break
        covered.add(p.name)
    # Include frozen current evaluation prompts, including all six tasks and model-specific few-shot instructions.
    for p in (Path(os.environ["RAPS_EXCLUSIONS"])).glob("*/*/questions.json"):
        audit.append(dict(path=str(p), sha256=sha(p)))
        for r in json.loads(p.read_text()):
            blocked.add(norm(r["problem"]))
    if len(blocked) < 1500:
        raise RuntimeError("Insufficient target exclusion coverage")
    bg = set().union(*(grams(q) for q in blocked))
    blocked_text = "\n".join(sorted(blocked))
    seen = set()
    excluded = []
    selected = []
    for f, n in COUNTS.items():
        eligible = []
        for r in sorted(candidates[f], key=lambda r: digest("42:" + r["sample_id"])):
            q = norm(r["question"])
            key = r["question_sha256"]
            if q in blocked or (len(q) > 80 and q in blocked_text) or grams(q) & bg or key in seen:
                excluded.append(r["sample_id"])
                continue
            eligible.append(r)
            seen.add(key)
        if f == "mmlu":
            eligible = [r for r in eligible if r["group"] == "mmlu/stem"][:100] + [
                r for r in eligible if r["group"] == "mmlu/other"
            ][:50]
        else:
            # Round robin content subdomains, not greedy output outcomes.
            groups = defaultdict(list)
            for r in eligible:
                groups[r["group"]].append(r)
            eligible = []
            while any(groups.values()):
                for g in sorted(groups):
                    if groups[g]:
                        eligible.append(groups[g].pop(0))
        if len(eligible) < n:
            raise RuntimeError(f"Not enough independent {f}: {len(eligible)} < {n}")
        rows = eligible[:n]
        # Deterministic source-stratified 25% validation, global exact 200 via family allocation.
        nv = {
            "gsm": 25,
            "math": 38,
            "openr1": 37,
            "mmlu": 38,
            "arc": 12,
            "codecontests": 38,
            "mbpp": 12,
        }[f]
        valid = {
            r["sample_id"]
            for r in sorted(rows, key=lambda r: digest("split42:" + r["sample_id"]))[:nv]
        }
        for r in rows:
            r["split"] = "validation" if r["sample_id"] in valid else "train"
        selected.extend(rows)
    assert len(selected) == 800 and Counter(r["split"] for r in selected) == {
        "train": 600,
        "validation": 200,
    }
    save(DATA / "questions.json", selected)
    save(
        DATA / "manifest.json",
        dict(
            counts=dict(Counter(r["family"] for r in selected)),
            split=dict(Counter(r["split"] for r in selected)),
            questions_sha256=sha(DATA / "questions.json"),
            sources=REPOS,
            local_source_hashes={
                str(p): sha(p) for f in ("gsm", "math", "arc") for p in (old / f).rglob("*.parquet")
            },
            raw_hashes={str(p): sha(p) for p in (DATA / "raw").glob("*.json")},
            exclusion_sources=audit,
            excluded=excluded,
            notes=[
                "Source train splits and MMLU validation only; no benchmark outcome selection.",
                "OpenR1 explicit AIME references excluded; normalized exact/containment/30-word duplicate checks do not guarantee removal of all semantic paraphrases.",
                "No teacher solutions/trajectories used as features or target generations.",
                "600 train / 200 validation frozen before generation; fit uses only vanilla-correct training questions.",
            ],
        ),
    )
    (DATA / "COMPLETE").write_text("800 independent candidates frozen\n")
    print("DATA_COMPLETE", COUNTS, flush=True)


if __name__ == "__main__":
    main()
