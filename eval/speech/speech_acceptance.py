"""Read-only replay of the original 270 speech votes. New calls use eval.acceptance speech."""

from __future__ import annotations

import argparse
import json
import re
from typing import Any

import httpx

from app.services.speech_review import prompt
from eval.models.provider_study import MODEL, PRIVATE, Meter, read_key as read_key
from eval.speech.review_replay import REPORT, bundle, identities, key
from eval.speech.speech_report import SPLITS, read
from eval.switch_transfer import digest

FOLDER = REPORT / "deepseek"
OUTPUT = REPORT / "review-ds-model.json"
SOURCE = REPORT / "review-release.json"
VOTES = FOLDER / "votes.jsonl"
MAX_REQUESTS = 288
NANO_USD = 32_000_000
SEALED = {
    "dev": "9afbb15c9f97177e6262807bea1d0a31c09c98e0055bb971deab1df96778ec9a",
    "unseen": "63fd8d51ced1577bb618d95e6b4615b1f78be176b389f465c448ae725e3a6265",
    "controls": "2f904747c64719e6d15aa257055ab989c7646b6ee6df94109c19153d93ddde46",
    "validation": "817cf1a7a3d4d212b823b82e9e3e5b3e15c5e5a23441617b0d298772f111ce21",
    "followup": "84b6793cf9d1cf2298057ad2968d115ff7782f66ad5d8eb88d7189aafea89263",
    "challenge": "5aa62b52443cc0722834b22c6f5b6d5c4d9d532272bedb9b2b4010e4948b501a",
}
Row = dict[str, Any]
Request = tuple[str, str, str]


class Guard(Meter):
    async def pre(self, request: httpx.Request) -> None:
        reserve = 300 * (len(request.content) + 1024) + 1200 * 4
        if self.last >= MAX_REQUESTS or sum(self.book.values()) + reserve > NANO_USD:
            raise RuntimeError("limit")
        await super().pre(request)


def jobs(*, live: bool = False) -> dict[Request, list[Row]]:
    inputs = bundle(SPLITS)
    seal = identities()
    log = read(SOURCE)
    # A later code change must not invalidate offline audits of a sealed run.
    # A live request also checks the original executable snapshot.
    if (
        digest(SOURCE) != "505e664030f1473986853997a96662019830a54d72cc9d8295d2c08a50bc10ff"
        or seal["samples"] != SEALED
        or log["samples"] != SEALED
        or (live and log["app"] != seal["app"])
    ):
        raise ValueError("unrecognized snapshot")
    jobs = {}
    for s, questions in inputs.items():
        rows = log["runs"]["gate"][s]["rows"]
        for q, r in zip(questions, rows, strict=True):
            if q["id"] != r["id"] or q["track"] != r["track"]:
                raise ValueError("ordering")
            tags = "AB" if r["calls"] else "A" if s in {"unseen", "challenge"} else ""
            for tag in tags:
                messages = prompt(q["q"], q["track"], tag)
                encoded = json.dumps(messages, ensure_ascii=False)
                if re.search("(?i)ORD[-_]?\\d+", encoded) or PRIVATE.search(encoded):
                    raise ValueError("not redacted")
                if tag == "A" and r["calls"] and key(messages) != r["calls"][0]["key"]:
                    raise ValueError("attempted prompt change")
                jobs[s, q["id"], tag] = messages
    if len(jobs) != 270:
        raise ValueError("unexpected volume")
    return jobs


def votes(plan: dict[Request, list[Row]]) -> dict[Request, Row]:
    ans: dict[Request, Row] = {}
    if VOTES.exists():
        for line in VOTES.read_text("utf8").splitlines():
            row = json.loads(line)
            k = (row["split"], row["id"], row["position"])
            # Group hex digests when saving so an incidental run of digits
            # cannot resemble a contact number. Verify the full digest on load.
            row["wire"] = row["wire"].replace("-", "")
            if k in ans or key(plan[k]) != row["wire"]:
                raise ValueError("ledger mismatch")
            ans[k] = row
    return ans


def verify(plan: dict[Request, list[Row]]) -> None:
    index = votes(plan)
    if set(index) != set(plan):
        raise RuntimeError("incomplete votes")
    ledger = {
        r["number"]: r
        for r in map(json.loads, (FOLDER / "usage.jsonl").read_text("utf8").splitlines())
    }
    if len({r["number"] for r in index.values()}) != len(index):
        raise ValueError("reused response")
    result = []
    for s, qs in bundle(SPLITS).items():
        for q in qs:
            row = {"split": s, "id": q["id"]}
            for tag in "AB":
                v = index.get((s, q["id"], tag))
                if not v:
                    row["wire_" + tag] = None
                    continue
                entry = ledger[v["number"]]
                if (
                    entry["status"] != 200
                    or entry["id"] != s + "-" + q["id"]
                    or entry["arm"] != "speech-" + tag
                    or entry["prompt"] != v["tokens"]
                ):
                    raise ValueError("ledger")
                row["wire_" + tag] = v["wire"]
                row["tokens_" + tag] = v["tokens"]
                row["valid_" + tag] = v["choice"] != "?"
                row["margin_" + tag] = 1 if v["choice"] == tag else -1
            result.append(row)
    meta = dict(
        review=True,
        datasets=SEALED,
        provider=MODEL,
        source=digest(SOURCE),
        ledger=digest(FOLDER / "usage.jsonl"),
        votes=digest(VOTES),
        semantics="margin encodes observed choice only, not logits",
    )
    expected = dict(meta=meta, rows=result)
    if read(OUTPUT) != expected:
        raise ValueError("different archived run")
    print(len(index), "verified", sum(x["choice"] == "?" for x in index.values()), "invalid")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--verify", action="store_true")
    args = p.parse_args()
    plan = jobs()
    print(len(plan), "archived requests", len(votes(plan)), "recorded votes")
    if args.verify:
        verify(plan)


if __name__ == "__main__":
    main()
