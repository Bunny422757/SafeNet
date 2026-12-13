"""Check release file names and high-signal secret patterns without printing contents."""
import argparse
from pathlib import Path, PurePosixPath
import re
import subprocess

ROOT = Path(__file__).resolve().parents[1]
TEXT_TYPES = {".py", ".md", ".txt", ".html", ".css", ".js", ".mjs", ".json", ".yml", ".yaml", ".bat", ".example"}
FORBIDDEN_SUFFIXES = {
    ".sqlite", ".sqlite3", ".db", ".pickle", ".pkl", ".log", ".joblib", ".safetensors",
    ".ckpt", ".onnx", ".pt", ".pth", ".pem", ".key", ".pfx", ".p12", ".zip", ".bak", ".csv",
}
PRIVATE_DIRS = {"venv", ".venv", ".huggingface", "__pycache__", "media", "local_data", "local_runs", ".local"}
PATTERNS = {
    "Google client secret": rb"GOCSPX-[A-Za-z0-9_-]{15,}",
    "Google API key": rb"AIza[A-Za-z0-9_-]{30,}",
    "Google OAuth token": rb"(?:ya29\.|[14]//)[A-Za-z0-9_-]{15,}",
    "GitHub token": rb"\b(?:gh[pousr]_[A-Za-z0-9_]{20,}|github_pat_[A-Za-z0-9_]{20,})",
    "Django development key": rb"django-insecure-[^\s'\x22]{20,}",
    "private key": rb"-----BEGIN (?:RSA |OPENSSH |EC )?PRIVATE KEY-----",
    "local home directory": rb"(?i)(?:[A-Z]:[/\\](?:Users|Documents and Settings)[/\\]|/(?:home|Users)/[a-z0-9_.-]+/)",
}


def check_file(name, contents):
    path = PurePosixPath(name)
    lower = path.name.lower()
    if (
        path.suffix.lower() in FORBIDDEN_SUFFIXES
        or any(part.lower() in PRIVATE_DIRS for part in path.parts[:-1])
        or lower.startswith(("client_secret", "credentials", "token", "retrain_queue"))
        or (lower.startswith(".env") and lower != ".env.example")
    ):
        return ["private or generated path"]
    if path.suffix in {".png", ".jpeg"} and not (name.startswith("docs/screenshots/") or name == "demo/icon.png"):
        return ["image outside the reviewed documentation directory"]
    if len(contents) > 1_000_000:
        return ["file exceeds the release size limit"]
    if path.suffix.lower() not in TEXT_TYPES:
        return []
    reasons = [kind for kind, pattern in PATTERNS.items() if re.search(pattern, contents)]
    if lower == ".env.example" and re.search(
        rb"(?m)^(?:DJANGO_SECRET_KEY|GOOGLE_CLIENT_ID|GOOGLE_CLIENT_SECRET|GOOGLE_CLIENT_SECRETS_FILE)=\S",
        contents,
    ):
        reasons.append("nonempty credential placeholder")
    return reasons


def git(*args):
    return subprocess.check_output(["git", "-C", str(ROOT), *args])


def entries(staged):
    if staged:
        top = Path(git("rev-parse", "--show-toplevel").decode().strip()).resolve()
        if top != ROOT:
            raise SystemExit("Run the staged scan only in a fresh SafeNet release repository.")
        for name in git("ls-files", "-z").decode("utf-8").split("\0"):
            if name:
                yield name, git("show", f":{name}")
        return
    excluded = {".git", "build"}
    for item in sorted(ROOT.rglob("*")):
        relative = item.relative_to(ROOT)
        if item.is_file() and not excluded.intersection(relative.parts):
            yield relative.as_posix(), item.read_bytes()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--staged", action="store_true")
    args = parser.parse_args()
    count = size = issues = 0
    for name, contents in entries(args.staged):
        count += 1
        size += len(contents)
        for reason in check_file(name, contents):
            issues += 1
            print(f"{name}: {reason}")
    print(f"Scanned {count} files ({size:,} bytes), {issues} findings.")
    return bool(issues or not count)


if __name__ == "__main__":
    raise SystemExit(main())
