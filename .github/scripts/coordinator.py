"""Select one LCONRG task from GitHub. Only explicit lock commands write."""

import argparse
import json
import re
import subprocess
import uuid

REPO = "rossmoffat/lconrg"
TRACKERS = (147, 154, 160, 167, 172, 177, 182, 186, 191, 195)
LOCK = "refs/heads/coordination/active-run"
REMOTE = f"https://github.com/{REPO}.git"


def git(*args: str) -> str:
    """Run Git without interpreting any issue content as shell syntax."""
    return subprocess.check_output(["git", *args], text=True).strip()  # noqa: S603, S607


def pages(path: str) -> list[dict]:
    """Read full REST collections, including on older GitHub CLI versions."""
    results = []
    for page in range(1, 101):
        batch = json.loads(
            subprocess.check_output(  # noqa: S603
                [  # noqa: S607
                    "gh",
                    "api",
                    "--hostname",
                    "github.com",
                    f"repos/{REPO}/{path}?per_page=100&page={page}",
                ]
            )
        )
        if not isinstance(batch, list):
            raise ValueError("Unexpected GitHub response")
        results.extend(batch)
        if len(batch) < 100:
            return results
    raise ValueError("Incomplete GitHub response")


def active(trackers: list[dict]) -> int | None:
    """Require an intact roadmap and explicit completion of earlier stages."""
    rows = {t["number"]: t for t in trackers}
    if set(rows) != set(TRACKERS):
        raise ValueError("Check the roadmap under #136 before continuing")
    for number in TRACKERS:
        row = rows[number]
        if row["state"] == "open":
            return number
        summary = row["sub_issues_summary"]
        if (
            row["state_reason"] != "completed"
            or not summary["total"]
            or summary["completed"] != summary["total"]
        ):
            raise ValueError(f"Reconcile closed tracker #{number}")
    return None


def select(tracker: int, tasks: list[dict], pulls: list[dict]) -> dict:
    """Resume open work first, then select by priority and issue number."""
    if not tasks:
        raise ValueError("Empty tracker")
    prs = [
        p["number"]
        for p in pulls
        if p["head"]["ref"].startswith("coordinator/")
        or any(
            re.search(
                rf"(?i)\b(?:refs?|close[sd]?|fix(?:es|ed)?|resolve[sd]?)\s+#{t['number']}\b",
                p["body"] or "",
            )
            for t in tasks
        )
    ]
    if prs:
        return {"action": "inspect open PRs", "pulls": sorted(prs)}
    queue = []
    for task in tasks:
        number = task["number"]
        if task["state"] == "closed":
            if task["state_reason"] != "completed":
                return {"action": "review closure", "issue": number}
            continue
        if task["issue_dependencies_summary"]["blocked_by"]:
            continue
        priority = re.search(r"\bP([01])\b", (task["body"] or "").partition("\n")[0])
        if not priority:
            raise ValueError(f"Check priority on #{number}")
        queue.append((int(priority[1]), number))
    if queue:
        return {"action": "start", "issue": min(queue)[1]}
    action = "blocked" if any(t["state"] == "open" for t in tasks) else "review gate"
    return {"action": action, "tracker": tracker}


def run() -> dict:
    """Fetch live state. Never interpret a selection as permission to merge."""
    tracker = active(pages("issues/136/sub_issues"))
    if tracker is None:
        return {"action": "complete"}
    tasks = pages(f"issues/{tracker}/sub_issues")
    decision = select(tracker, tasks, pages("pulls"))
    if decision["action"] == "start":
        issue = decision["issue"]
        if git("ls-remote", REMOTE, f"refs/heads/coordinator/{issue}"):
            decision["action"] = "inspect existing branch"
    return decision


def lock() -> str:
    """Atomically reserve the coordinator with a unique, empty marker commit."""
    head = git("rev-parse", "refs/remotes/origin/master")
    marker = git(
        "commit-tree",
        f"{head}^{{tree}}",
        "-p",
        head,
        "-m",
        f"LCONRG coordinator {uuid.uuid4()}",
    )
    git("push", f"--force-with-lease={LOCK}:", REMOTE, f"{marker}:{LOCK}")
    return marker


def unlock(marker: str) -> None:
    """Release only this run's marker, without touching any delivery branch."""
    if not re.fullmatch("[0-9a-f]{40}", marker):
        raise ValueError("Supply the original lock commit SHA")
    git("push", f"--force-with-lease={LOCK}:{marker}", REMOTE, f":{LOCK}")


def main() -> None:
    """Default to a read-only selection."""
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--lock", action="store_true")
    group.add_argument("--unlock", metavar="MARKER")
    args = parser.parse_args()
    if args.lock:
        print(lock())
    elif args.unlock:
        unlock(args.unlock)
    else:
        print(json.dumps(run()))


if __name__ == "__main__":
    main()
