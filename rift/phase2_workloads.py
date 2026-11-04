"""Held-out reasoning, grounded QA and generation cases for model comparisons."""

from __future__ import annotations

from dataclasses import dataclass
import json
import random
import re
from typing import Literal


Kind = Literal["policy", "reasoning", "coding", "long_form", "retrieval", "factual", "constraints", "summary"]


def _canonical_json(text: str) -> str:
    def unique_members(pairs):
        result = dict(pairs)
        if len(result) != len(pairs):
            raise ValueError("duplicate JSON object member")
        return result

    return json.dumps(
        json.loads(text, object_pairs_hook=unique_members),
        sort_keys=True, separators=(",", ":"), allow_nan=False,
    )


def _words(text: str) -> list[str]:
    normalized = re.sub(r"(?<=\d),(?=\d{3}\b)", "", text.casefold())
    normalized = re.sub(r"(?<=\d)\s+percent\b", "%", normalized)
    return re.findall(r"\w+(?:[.:]\d+)*(?:%)?", normalized)


@dataclass(frozen=True)
class Phase2Workload:
    case_id: str
    kind: Kind
    prompt: str
    expected: str | None
    continuation: str
    max_new_tokens: int
    answer_format: Literal["text", "json"] = "text"
    required_phrases: tuple[str, ...] = ()

    def score(self, output: str) -> dict:
        """Score exact labels or report lexical coverage for open responses."""
        exact_match = None
        if self.expected is not None:
            if self.answer_format == "json":
                try:
                    exact_match = _canonical_json(output) == _canonical_json(self.expected)
                except (ValueError, RecursionError):
                    exact_match = False
            else:
                exact_match = output.strip() == self.expected

        words = _words(output)
        normalized = " " + " ".join(words) + " "
        matched = [
            phrase for phrase in self.required_phrases
            if " " + " ".join(_words(phrase)) + " " in normalized
        ]
        return {
            "exact_match": exact_match,
            "word_count": len(words),
            "matched_required_phrases": matched,
            "phrase_coverage": len(matched) / len(self.required_phrases) if self.required_phrases else None,
        }


_TOPICS = (
    "pager roster", "inventory export", "dashboard handoff", "training calendar",
    "test fixture archive", "asset register", "support transcript", "local runbook",
    "maintenance notice", "lab booking", "status slide deck", "handover digest",
)
_APPENDIX = (
    "The {team} team keeps a separate index for the {topic}. On {day}, its coordinator compares the latest copy with the previous review and archives a brief note about any gaps. Reviewers use that note to identify duplicate entries before they send the internal digest.",
    "For the {topic}, the {team} team records who prepared the draft and who checked the recorded date. Review takes place on {day}. If the previous copy was incomplete, the coordinator attaches its correction history to the new copy so readers can trace the update.",
    "Each {day}, the {team} team samples recent entries from the {topic}. The sample is for housekeeping and is recorded separately from live operations. The owner groups unanswered questions by team and passes those groups to the next coordinator during the normal handover.",
    "Notes about the {topic} go into the {team} team's shared folder. The named reviewer checks the file on {day}, adds a link to any related meeting notes and moves duplicate drafts out of the index. The archive records both the original and the corrected dates.",
)
_TEAMS = ("Support", "Inventory", "Documentation", "Facilities", "Scheduling", "Training")
_DAYS = ("Monday", "Tuesday", "Wednesday", "Thursday", "Friday")


def _document(title: str, sections: int, seed: int, early: str, late: str) -> str:
    rng = random.Random(f"{seed}:{title}")
    anchors = {sections // 8: early, sections * 7 // 8: late}
    paragraphs = []
    for index in range(sections):
        if index in anchors:
            paragraphs.append(anchors[index])
        else:
            topic = rng.choice(_TOPICS)
            details = rng.choice(_APPENDIX).format(topic=topic, team=rng.choice(_TEAMS), day=rng.choice(_DAYS))
            paragraphs.append(f"Records appendix {index + 1}. {details}")
    return title + "\n\n" + "\n\n".join(paragraphs)


def _exact(
    case_id: str, kind: Kind, prompt: str, expected: str, *, answer_format: Literal["text", "json"] = "text",
) -> Phase2Workload:
    return Phase2Workload(case_id, kind, prompt, expected, expected, 40, answer_format)


def build_phase2_workloads(*, sections: int = 24, seed: int = 42) -> tuple[Phase2Workload, ...]:
    """Build fixed-label and long-form cases with size-adjustable policy documents.

    Count the rendered prompts with the target tokenizer to choose length bins.
    Continuations are assistant response text, kept separate from the user prompt.
    """
    if sections < 4:
        raise ValueError("sections must be at least 4")

    freeze = _document(
        "Production change handbook", sections, seed,
        "Emergency releases. During an active release freeze, dispatch DEPLOY for an active severity-one incident only if the approval and a successful rollback rehearsal both name the exact build. The rehearsal must have finished within the preceding 30 minutes. In all other cases, dispatch WAIT unless a separate rule explicitly calls for ESCALATE.",
        "Key custody. Any production build that changes encryption keys requires a separate security reviewer signature for that exact build. If the signature is missing, dispatch ESCALATE and hold the release. This applies even when all emergency-release checks pass.",
    )
    retry = _document(
        "Connector retry specification", sections, seed,
        "Retry calculation. After failure number n, calculate the backoff as base_delay multiplied by 2 raised to the power (n - 1), then cap it at max_delay. The first failed attempt is failure number 1. A Retry-After header specifies seconds. Use the larger of the capped backoff and the Retry-After value. Measure the delay from the instant the failure is recorded.",
        "West connector profile. Set base_delay to 20 seconds and max_delay to 60 seconds. The profile permits up to five attempts and uses elapsed seconds since the worker started as its clock.",
    )
    return (
        _exact(
            "policy/emergency-key-change", "policy",
            f"{freeze}\n\nAt 21:00 a freeze is active. Build R7 fixes an active severity-one incident, has an approval naming R7 and completed a successful rollback rehearsal naming R7 at 20:41. R7 rotates a production encryption key. The security reviewer has not signed R7. What does the handbook say to dispatch? Respond with exactly one of DEPLOY, WAIT or ESCALATE.",
            "ESCALATE",
        ),
        _exact(
            "policy/retry-delay", "policy",
            f"{retry}\n\nA West connector records its third failure at elapsed second 130. The server sent Retry-After: 45, and another attempt remains. At what elapsed second should the next attempt start? Respond with the integer only.",
            "190",
        ),
        _exact(
            "reasoning/maintenance-window", "reasoning",
            "Two monitoring jobs both run at 09:00. The first then runs every 12 minutes and the second every 18 minutes. A maintenance window suppresses runs scheduled at or after 09:18 and strictly before 09:42. Suppression does not change the recurring schedule. After 09:00, what is the earliest time both jobs actually run together? Give only the HH:MM time.",
            "10:12",
        ),
        _exact(
            "reasoning/unboxed-stock", "reasoning",
            "A depot has 84 free unboxed kits. It accepts 12 returned kits into free stock, then moves 15 free kits into a separate pickup reserve. It packs five cartons of eight kits each using free stock. Finally, nine kits move back from the pickup reserve into free stock. How many free unboxed kits remain? Give only the integer.",
            "50",
        ),
        _exact(
            "coding/shallow-copy", "coding",
            "What does this Python code print? Return the value as a JSON array only.\n\n"
            "```python\nrecords = [[1], [2]]\nrecords.append(records[0])\nsnapshot = records[:]\nsnapshot[0].append(9)\nsnapshot[1] = [7]\nprint(records)\n```",
            "[[1, 9], [2], [1, 9]]", answer_format="json",
        ),
        _exact(
            "coding/lower-bound", "coding",
            "The input list is sorted in ascending order. The function should return the first index whose value is greater than or equal to key, or len(values) when none exists. Replace the comparison operator <= to fix the duplicate-value bug. Respond with just the replacement operator.\n\n"
            "```python\ndef lower_bound(values, key):\n    lo, hi = 0, len(values)\n    while lo < hi:\n        mid = (lo + hi) // 2\n        if values[mid] <= key:\n            lo = mid + 1\n        else:\n            hi = mid\n    return lo\n```",
            "<",
        ),
        Phase2Workload(
            "long_form/operator-update", "long_form",
            "Write a 140 to 190 word incident update for operators. Use only the facts below and make the next action clear. At 14:20 UTC, the import service started rejecting 11% of new uploads. Existing records and downloads were unaffected. An on-call engineer switched the dashboard to read-only mode to stop repeated retries. The source of the failures is still under investigation. Operators should leave failed uploads in the queue and use the read-only dashboard to check status. The team will issue the next update at 15:00 UTC. Separate the observed impact, current mitigation and next action. Avoid asserting a root cause or recovery time.",
            None,
            "At 14:20 UTC, the import service began rejecting 11% of new uploads. The disruption affects new submissions. Existing records are still available, and downloads continue to work. The team is investigating the source of the upload failures and has no confirmed cause to share.\n\n"
            "The on-call engineer switched the dashboard to read-only mode to stop repeated retries. Operators can use the read-only dashboard to check status while the investigation continues. The switch is a mitigation for the retries. The upload failures remain under investigation.\n\n"
            "Leave failed uploads in the queue. Use the dashboard to check their status rather than resubmitting them. Keep the distinction between an upload failure and access to an existing record clear when relaying the impact. The team will issue its next update at 15:00 UTC. Until then, keep failed items queued and use the read-only dashboard for status checks.",
            320, required_phrases=("14:20 UTC", "11%", "read-only", "queue", "15:00 UTC"),
        ),
        Phase2Workload(
            "long_form/migration-handoff", "long_form",
            "Write a 140 to 190 word handoff for the team moving the regional catalog. The batch contains 2,400 entries. The team has exported a read-only snapshot from the source. Before opening writes, compare destination counts with the snapshot, verify the manifest checksum and have two operators record sign-off. If any check fails, keep writes closed, add a rollback marker and notify the migration coordinator. Restoring the snapshot requires separate authorization. Use the facts given and make the go/no-go sequence easy to follow.",
            None,
            "The regional catalog batch contains 2,400 entries. A read-only snapshot is already available from the source. Use that snapshot as the reference for validation and keep destination writes closed while the checks are in progress.\n\n"
            "First compare the destination count with the snapshot. Then verify the manifest checksum. Have two operators record sign-off after both checks pass. Open writes only after the count comparison and the checksum verification are complete and both sign-offs are recorded. Treat a missing sign-off as an incomplete validation.\n\n"
            "If any check fails, leave writes closed, add a rollback marker and notify the migration coordinator. The marker and coordinator notification are required while writes stay closed. Restoring the snapshot requires separate authorization. Keep the read-only snapshot available for the count comparison and use the validation results to determine whether writes can open.",
            320, required_phrases=("2,400 entries", "manifest checksum", "two operators", "rollback marker", "migration coordinator"),
        ),
    )
