#!/usr/bin/env python3
"""Public-repository sanitization auditor (Anonymization / Secret Hygiene / Size Gate).

Design principle (Anti Self-Leakage):
This script contains ONLY generic structural rules (absolute filesystem paths,
non-noreply email patterns, non-loopback IPv4 quads, credential prefixes, private
key headers, forbidden binary extensions, and 10 MB per-file size limits).

Private literal denylists or hashed sensitive tokens can be supplied at audit
time strictly from an external file path outside the repository via
`--extra-denylist` or `--denylist-hashes`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Sequence


REPO_ROOT = Path(__file__).resolve().parents[1]
MAX_FILE_BYTES = 10 * 1024 * 1024  # 10 MB

SKIP_DIRS = {".git", "__pycache__", ".pytest_cache", ".venv", "venv", ".tmp"}
IMAGE_BINARY_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".ico", ".svg"}
FORBIDDEN_BINARY_EXTS = {
    ".gguf",
    ".safetensors",
    ".pt",
    ".pth",
    ".onnx",
    ".sqlite",
    ".sqlite3",
    ".db",
    ".zip",
    ".tar",
    ".gz",
    ".cab",
    ".msi",
    ".exe",
    ".whl",
}

STRUCTURAL_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "ABS_WINDOWS_USER_OR_DRIVE_PATH",
        re.compile(r"(?i)(?:[A-Z]:\\\\(?:Users|ProgramData|Antigravity|[0-9]{2}_[A-Z0-9_]+)\\\\|[A-Z]:/(?:Users|ProgramData|Antigravity)/)"),
    ),
    (
        "ABS_POSIX_HOME_OR_MOUNT_PATH",
        re.compile(r"(?<![A-Za-z0-9_])(?:/home/[a-z0-9._-]+/|/mnt/[a-z]/|/workspace/[a-z0-9._-]+)"),
    ),
    (
        "CLOUD_SYNC_FOLDER_REF",
        re.compile(r"(?i)(?:[\\/]OneDrive(?:[ -][A-Za-z0-9]+)?[\\/])"),
    ),
    (
        "NON_NOREPLY_EMAIL",
        re.compile(r"[A-Za-z0-9._%+-]+@(?!users\.noreply\.github\.com)[A-Za-z0-9.-]+\.[A-Za-z]{2,}"),
    ),
    (
        "API_SECRET_OR_TOKEN",
        re.compile(r"(?:sk-[A-Za-z0-9]{20,}|ghp_[A-Za-z0-9]{20,}|AIza[0-9A-Za-z_-]{35}|Bearer\s+[A-Za-z0-9._-]{16,})"),
    ),
    (
        "PRIVATE_KEY_HEADER",
        re.compile(r"-----BEGIN (?:RSA |OPENSSH |EC |[A-Z]+ )?PRIVATE KEY-----"),
    ),
)

IPV4_PATTERN = re.compile(
    r"(?<![\w.])(?:(?:25[0-5]|2[0-4]\d|1?\d{1,2})\.){3}(?:25[0-5]|2[0-4]\d|1?\d{1,2})(?![\w.])"
)
ALLOWED_IPV4 = {"127.0.0.1", "0.0.0.0"}


@dataclass(frozen=True)
class AuditFinding:
    file: str
    line: int
    rule: str
    detail: str


def _load_external_literals(path: Path, repo_root: Path) -> list[str]:
    resolved = path.resolve()
    root_resolved = repo_root.resolve()
    try:
        resolved.relative_to(root_resolved)
    except ValueError:
        pass
    else:
        raise ValueError(
            "Security policy violation: --extra-denylist MUST reside outside the public repository."
        )

    literals: list[str] = []
    for raw in resolved.read_text(encoding="utf-8").splitlines():
        token = raw.strip()
        if token and not token.startswith("#"):
            literals.append(token)
    return literals


def _load_external_hashes(path: Path, repo_root: Path) -> set[str]:
    resolved = path.resolve()
    root_resolved = repo_root.resolve()
    try:
        resolved.relative_to(root_resolved)
    except ValueError:
        pass
    else:
        raise ValueError(
            "Security policy violation: --denylist-hashes MUST reside outside the public repository."
        )
    data = json.loads(resolved.read_text(encoding="utf-8"))
    return {str(h).lower() for h in data}


def _iter_repo_files(repo_root: Path) -> list[Path]:
    files: list[Path] = []
    for path in sorted(repo_root.rglob("*")):
        if any(part in SKIP_DIRS for part in path.relative_to(repo_root).parts):
            continue
        if path.is_file():
            files.append(path)
    return files


def audit_repo(
    repo_root: Path = REPO_ROOT,
    extra_denylist: Path | None = None,
    denylist_hashes: Path | None = None,
) -> dict[str, object]:
    """Audit all tracked/untracked files inside repo_root."""
    literals = _load_external_literals(extra_denylist, repo_root) if extra_denylist else []
    hashes = _load_external_hashes(denylist_hashes, repo_root) if denylist_hashes else set()

    findings: list[AuditFinding] = []
    oversized_files: list[str] = []
    forbidden_binaries: list[str] = []
    scanned_files = 0

    for path in _iter_repo_files(repo_root):
        rel = path.relative_to(repo_root).as_posix()
        scanned_files += 1
        size = path.stat().st_size

        if size > MAX_FILE_BYTES:
            oversized_files.append(f"{rel} ({size} bytes)")
            findings.append(
                AuditFinding(rel, 0, "MAX_FILE_SIZE_EXCEEDED", f"{size} > {MAX_FILE_BYTES} bytes")
            )

        suffix = path.suffix.lower()
        if suffix in FORBIDDEN_BINARY_EXTS:
            forbidden_binaries.append(rel)
            findings.append(AuditFinding(rel, 0, "FORBIDDEN_BINARY_EXTENSION", suffix))
            continue

        if suffix in IMAGE_BINARY_EXTS and suffix != ".svg":
            continue

        try:
            text = path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            findings.append(AuditFinding(rel, 0, "UNEXPECTED_NON_UTF8_FILE", suffix or "binary"))
            continue

        for line_no, line in enumerate(text.splitlines(), start=1):
            for rule_name, pattern in STRUCTURAL_PATTERNS:
                match = pattern.search(line)
                if match:
                    findings.append(
                        AuditFinding(rel, line_no, rule_name, f"matched {rule_name}")
                    )

            for ip_match in IPV4_PATTERN.finditer(line):
                ip = ip_match.group(0)
                if ip not in ALLOWED_IPV4:
                    findings.append(
                        AuditFinding(rel, line_no, "NON_LOOPBACK_IPV4", ip)
                    )

            line_lower = line.lower()
            for lit in literals:
                if lit.lower() in line_lower:
                    findings.append(
                        AuditFinding(rel, line_no, "EXTERNAL_DENYLIST_LITERAL", "matched external denylist")
                    )

            if hashes:
                for token in re.findall(r"[A-Za-z0-9_.@-]{4,}", line):
                    digest = hashlib.sha256(token.lower().encode("utf-8")).hexdigest()
                    if digest in hashes:
                        findings.append(
                            AuditFinding(rel, line_no, "EXTERNAL_DENYLIST_HASH", digest[:12])
                        )

    return {
        "repo_root": str(repo_root.name),
        "scanned_files": scanned_files,
        "findings_count": len(findings),
        "oversized_files": oversized_files,
        "forbidden_binaries": forbidden_binaries,
        "findings": [asdict(f) for f in findings],
        "status": "PASS" if not findings else "FAIL",
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Audit public repository for sanitization compliance.")
    parser.add_argument("--repo-root", type=Path, default=REPO_ROOT)
    parser.add_argument("--extra-denylist", type=Path, default=None)
    parser.add_argument("--denylist-hashes", type=Path, default=None)
    args = parser.parse_args(argv)

    report = audit_repo(
        repo_root=args.repo_root,
        extra_denylist=args.extra_denylist,
        denylist_hashes=args.denylist_hashes,
    )
    print(json.dumps(report, indent=2))
    return 0 if report["findings_count"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
