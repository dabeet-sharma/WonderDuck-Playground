"""Fail when a blocked word appears in the repository or its GitHub text.

Checks tracked files and their names, every commit message, author and
committer reachable from HEAD, branch names, and the pull request title and
description when GitHub Actions supplies them. File contents in older commits
are not checked. Output gives locations only, never the matching text.
"""

from __future__ import annotations

import os
import re
import subprocess
import sys

# Split so that this file does not contain the words it looks for.
BLOCKED = ("cl" + "aude", "anth" + "ropic")
PATTERN = re.compile("|".join(BLOCKED), re.IGNORECASE)


def git(*args: str, ok: tuple[int, ...] = (0,)) -> str:
    result = subprocess.run(["git", *args], capture_output=True)
    if result.returncode not in ok:
        raise SystemExit(result.stderr.decode(errors="replace"))
    return result.stdout.decode(errors="replace")


def find_problems() -> list[str]:
    problems = []

    # `git grep` exits with 1 when nothing matches.
    grep = ["grep", "-a", "-i", "-l", "-z", "-E", "|".join(BLOCKED)]
    problems += [f"file contents: {p}" for p in git(*grep, ok=(0, 1)).split("\0") if p]

    for number, path in enumerate(git("ls-files", "-z").split("\0"), 1):
        if PATTERN.search(path):
            problems.append(f"file name: entry {number} of `git ls-files`")

    log = git("log", "-z", "--format=%h%n%an%n%ae%n%cn%n%ce%n%B")
    for entry in log.split("\0"):
        commit, _, text = entry.partition("\n")
        if PATTERN.search(text):
            problems.append(f"commit message or author: {commit}")

    branches = git("for-each-ref", "--format=%(refname)", "refs/heads", "refs/remotes")
    names = branches.splitlines()
    names += [os.environ.get("GITHUB_HEAD_REF", ""), os.environ.get("GITHUB_REF_NAME", "")]
    if any(PATTERN.search(name) for name in names):
        problems.append("branch name")

    for label, variable in (("title", "PR_TITLE"), ("description", "PR_BODY")):
        if PATTERN.search(os.environ.get(variable, "")):
            problems.append(f"pull request {label}")

    return problems


def main() -> None:
    problems = find_problems()
    if problems:
        print("Blocked words found:")
        for problem in problems:
            print(f"  {problem}")
        sys.exit(1)
    print("PASS: no blocked words found")


if __name__ == "__main__":
    main()
