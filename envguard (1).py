#!/usr/bin/env python3
"""EnvGuard (single-file edition): Zero-dependency .env validator, secret scanner, and template generator.

Usage:
    python3 envguard.py check [env_file] [--example .env.example] [--gitignore .gitignore] [--strict] [--format json]
    python3 envguard.py scan [path] [--include-env] [--format json]
    python3 envguard.py example [env_file] [-o .env.example] [--placeholder VALUE]
    python3 envguard.py test

Author: Hamza Soliman
License: MIT (2026)
"""

from __future__ import annotations

import argparse
from contextlib import redirect_stdout
from dataclasses import dataclass, field
import io
import json
from pathlib import Path
import re
import tempfile
from typing import Dict, Iterable, List, Pattern, Sequence, Tuple
import unittest

__version__ = "0.1.0"

# ---------------------------------------------------------------------------
# Parser
# ---------------------------------------------------------------------------

KEY_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_.-]*$")


@dataclass
class EnvIssue:
    line: int
    severity: str  # "error" | "warning"
    code: str
    message: str


@dataclass
class ParsedEnv:
    entries: Dict[str, str] = field(default_factory=dict)
    key_lines: Dict[str, List[int]] = field(default_factory=dict)
    issues: List[EnvIssue] = field(default_factory=list)


def _strip_inline_comment(value: str) -> str:
    """Strip an unquoted inline `# comment` from a raw env value."""
    for idx, ch in enumerate(value):
        if ch == "#" and idx > 0 and value[idx - 1].isspace():
            return value[:idx].rstrip()
    return value.rstrip()


def _parse_value(raw: str, line_no: int, key: str) -> Tuple[str, EnvIssue | None]:
    stripped = raw.strip()
    if not stripped:
        return "", None

    if stripped[0] in ('"', "'"):
        quote = stripped[0]
        escaped = False
        end_idx = None
        for idx in range(1, len(stripped)):
            ch = stripped[idx]
            if quote == '"' and ch == "\\" and not escaped:
                escaped = True
                continue
            if ch == quote and not escaped:
                end_idx = idx
                break
            escaped = False

        if end_idx is None:
            return stripped, EnvIssue(
                line=line_no,
                severity="error",
                code="unclosed_quote",
                message=f"Unclosed {quote} quote for key '{key}'.",
            )

        trailing = stripped[end_idx + 1 :].strip()
        if trailing and not trailing.startswith("#"):
            return stripped[1:end_idx], EnvIssue(
                line=line_no,
                severity="warning",
                code="trailing_chars",
                message=f"Unexpected trailing text after closing quote for key '{key}'.",
            )
        return stripped[1:end_idx], None

    return _strip_inline_comment(stripped), None


def parse_env_text(text: str) -> ParsedEnv:
    """Parse .env file text and report syntax errors and duplicate keys."""
    result = ParsedEnv()

    for line_no, raw_line in enumerate(text.splitlines(), start=1):
        stripped = raw_line.strip()
        if not stripped or stripped.startswith("#"):
            continue

        if stripped.startswith("export ") and "=" in stripped:
            stripped = stripped[len("export ") :].lstrip()

        if "=" not in stripped:
            result.issues.append(
                EnvIssue(
                    line=line_no,
                    severity="error",
                    code="missing_equals",
                    message="Line does not contain a KEY=VALUE assignment.",
                )
            )
            continue

        key, raw_val = stripped.split("=", 1)
        key = key.strip()

        if not KEY_RE.match(key):
            result.issues.append(
                EnvIssue(
                    line=line_no,
                    severity="error",
                    code="invalid_key",
                    message=f"Invalid variable name '{key}'.",
                )
            )
            continue

        value, val_issue = _parse_value(raw_val, line_no, key)
        if val_issue is not None:
            result.issues.append(val_issue)

        if key in result.key_lines:
            result.issues.append(
                EnvIssue(
                    line=line_no,
                    severity="warning",
                    code="duplicate_key",
                    message=f"Duplicate key '{key}' (previously defined on line {result.key_lines[key][0]}).",
                )
            )
            result.key_lines[key].append(line_no)
        else:
            result.key_lines[key] = [line_no]

        result.entries[key] = value

    return result


def parse_env_file(path: Path) -> ParsedEnv:
    """Read and parse a .env file from disk."""
    return parse_env_text(path.read_text(encoding="utf-8"))


def generate_example_text(text: str, placeholder: str = "") -> str:
    """Produce a sanitized .env.example preserving comments and key order."""
    output_lines: List[str] = []

    for raw_line in text.splitlines():
        stripped = raw_line.strip()
        if not stripped or stripped.startswith("#"):
            output_lines.append(raw_line)
            continue

        prefix = ""
        body = raw_line.lstrip()
        if body.startswith("export ") and "=" in body:
            prefix = "export "
            body = body[len("export ") :].lstrip()

        if "=" not in body:
            output_lines.append(f"# {raw_line}")
            continue

        key, _ = body.split("=", 1)
        key = key.strip()
        if not KEY_RE.match(key):
            output_lines.append(f"# {raw_line}")
            continue

        output_lines.append(f"{prefix}{key}={placeholder}")

    return "\n".join(output_lines) + ("\n" if output_lines else "")


# ---------------------------------------------------------------------------
# Checker
# ---------------------------------------------------------------------------

@dataclass
class CheckReport:
    env_path: str
    example_path: str | None = None
    syntax_issues: List[EnvIssue] = field(default_factory=list)
    missing_keys: List[str] = field(default_factory=list)
    extra_keys: List[str] = field(default_factory=list)
    empty_keys: List[str] = field(default_factory=list)
    gitignore_warning: str | None = None

    @property
    def has_errors(self) -> bool:
        has_syntax_error = any(i.severity == "error" for i in self.syntax_issues)
        return bool(has_syntax_error or self.missing_keys)

    @property
    def has_warnings(self) -> bool:
        has_syntax_warn = any(i.severity == "warning" for i in self.syntax_issues)
        return bool(
            has_syntax_warn
            or self.extra_keys
            or self.empty_keys
            or self.gitignore_warning
        )

    def to_dict(self) -> dict:
        return {
            "env_path": self.env_path,
            "example_path": self.example_path,
            "has_errors": self.has_errors,
            "has_warnings": self.has_warnings,
            "syntax_issues": [
                {
                    "line": i.line,
                    "severity": i.severity,
                    "code": i.code,
                    "message": i.message,
                }
                for i in self.syntax_issues
            ],
            "missing_keys": self.missing_keys,
            "extra_keys": self.extra_keys,
            "empty_keys": self.empty_keys,
            "gitignore_warning": self.gitignore_warning,
        }


def is_env_ignored(gitignore_path: Path, env_filename: str = ".env") -> bool:
    """Return True if a .gitignore file appears to exclude the env file."""
    if not gitignore_path.is_file():
        return False

    name = Path(env_filename).name
    accepted_patterns = {
        name,
        f"/{name}",
        f"**/{name}",
        f"{name}*",
        f"/{name}*",
        "*.env",
    }
    if name.startswith(".env."):
        accepted_patterns.update({".env.*", "/.env.*", ".env.local", f"{name}"})

    ignored = False
    for raw_line in gitignore_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line in accepted_patterns:
            ignored = True
        elif line == f"!{name}" or line == f"!/{name}":
            ignored = False
    return ignored


def check_env(
    env_path: Path,
    example_path: Path | None = None,
    gitignore_path: Path | None = None,
    allow_empty: bool = False,
) -> CheckReport:
    """Validate an environment file against syntax, template, and .gitignore rules."""
    parsed_env = parse_env_file(env_path)
    report = CheckReport(
        env_path=str(env_path),
        example_path=str(example_path) if example_path else None,
        syntax_issues=list(parsed_env.issues),
    )

    if not allow_empty:
        report.empty_keys = sorted(
            key for key, value in parsed_env.entries.items() if value == ""
        )

    if example_path is not None:
        if example_path.is_file():
            parsed_example = parse_env_file(example_path)
            env_keys = set(parsed_env.entries.keys())
            example_keys = set(parsed_example.entries.keys())
            report.missing_keys = sorted(example_keys - env_keys)
            report.extra_keys = sorted(env_keys - example_keys)
        else:
            report.syntax_issues.append(
                EnvIssue(
                    line=0,
                    severity="warning",
                    code="missing_example",
                    message=f"Template file '{example_path}' was not found.",
                )
            )

    if gitignore_path is not None:
        if not gitignore_path.is_file():
            report.gitignore_warning = (
                f"No .gitignore file found at '{gitignore_path}'. Make sure '{env_path.name}' is not committed."
            )
        elif not is_env_ignored(gitignore_path, env_path.name):
            report.gitignore_warning = (
                f"'{env_path.name}' does not appear to be ignored in '{gitignore_path}'."
            )

    return report


# ---------------------------------------------------------------------------
# Scanner
# ---------------------------------------------------------------------------

SECRET_PATTERNS: Sequence[Tuple[str, Pattern[str]]] = (
    ("AWS Access Key ID", re.compile(r"\bAKIA[0-9A-Z]{16}\b")),
    ("OpenAI / Anthropic-style API Key", re.compile(r"\bsk-[A-Za-z0-9_-]{20,}\b")),
    ("GitHub Personal Access Token", re.compile(r"\bgh[pousr]_[A-Za-z0-9]{30,}\b")),
    ("Google / Firebase API Key", re.compile(r"\bAIza[0-9A-Za-z_-]{35}\b")),
    ("Telegram Bot Token", re.compile(r"\b\d{8,11}:[A-Za-z0-9_-]{35}\b")),
    ("Stripe Live Secret Key", re.compile(r"\bsk_live_[0-9a-zA-Z]{24,}\b")),
    ("Private Key Block", re.compile(r"-----BEGIN (?:RSA |EC |OPENSSH |DSA )?PRIVATE KEY-----")),
    ("Slack Token", re.compile(r"\bxox[baprs]-[0-9A-Za-z-]{10,}\b")),
)

DEFAULT_IGNORE_DIRS = {
    ".git",
    ".venv",
    "venv",
    "node_modules",
    "__pycache__",
    ".pytest_cache",
    "dist",
    "build",
    ".next",
}

DEFAULT_IGNORE_SUFFIXES = {
    ".png",
    ".jpg",
    ".jpeg",
    ".gif",
    ".webp",
    ".ico",
    ".pdf",
    ".zip",
    ".tar",
    ".gz",
    ".woff",
    ".woff2",
    ".ttf",
    ".mp4",
    ".mp3",
    ".sqlite",
    ".db",
    ".pyc",
}


@dataclass
class SecretFinding:
    path: str
    line: int
    rule: str
    masked_match: str

    def to_dict(self) -> dict:
        return {
            "path": self.path,
            "line": self.line,
            "rule": self.rule,
            "masked_match": self.masked_match,
        }


def mask_secret(value: str) -> str:
    """Redact the middle portion of a matched secret for safe logging."""
    if len(value) <= 8:
        return "*" * len(value)
    return f"{value[:4]}{'*' * min(len(value) - 8, 12)}{value[-4:]}"


def scan_text(text: str, source_path: str = "<string>") -> List[SecretFinding]:
    """Scan a text string for known secret formats."""
    findings: List[SecretFinding] = []
    for line_no, line in enumerate(text.splitlines(), start=1):
        if "envguard:ignore" in line:
            continue
        for rule_name, pattern in SECRET_PATTERNS:
            for match in pattern.finditer(line):
                findings.append(
                    SecretFinding(
                        path=source_path,
                        line=line_no,
                        rule=rule_name,
                        masked_match=mask_secret(match.group(0)),
                    )
                )
    return findings


def iter_candidate_files(
    root: Path,
    include_env: bool = False,
    max_file_bytes: int = 1_000_000,
) -> Iterable[Path]:
    """Yield text files under root while skipping binary/vendor directories."""
    if root.is_file():
        yield root
        return

    for path in sorted(root.rglob("*")):
        if not path.is_file():
            continue
        if any(part in DEFAULT_IGNORE_DIRS for part in path.parts):
            continue
        if path.suffix.lower() in DEFAULT_IGNORE_SUFFIXES:
            continue
        if not include_env and (
            path.name == ".env" or (path.name.startswith(".env.") and path.name != ".env.example")
        ):
            continue
        try:
            if path.stat().st_size > max_file_bytes:
                continue
        except OSError:
            continue
        yield path


def scan_path(root: Path, include_env: bool = False) -> List[SecretFinding]:
    """Recursively scan a file or directory for potential hardcoded secrets."""
    findings: List[SecretFinding] = []
    for file_path in iter_candidate_files(root, include_env=include_env):
        try:
            raw = file_path.read_bytes()
        except OSError:
            continue
        if b"\x00" in raw[:1024]:
            continue
        text = raw.decode("utf-8", errors="ignore")
        findings.extend(scan_text(text, source_path=str(file_path)))
    return findings


# ---------------------------------------------------------------------------
# Built-in Test Suite (`python3 envguard.py test`)
# ---------------------------------------------------------------------------

class _SelfTest(unittest.TestCase):
    def test_parses_valid_entries_and_comments(self) -> None:
        text = """
        # App configuration
        APP_NAME="My App"
        export PORT=8080
        DEBUG=true # inline comment
        EMPTY=
        """
        parsed = parse_env_text(text)
        self.assertEqual(parsed.issues, [])
        self.assertEqual(parsed.entries["APP_NAME"], "My App")
        self.assertEqual(parsed.entries["PORT"], "8080")
        self.assertEqual(parsed.entries["DEBUG"], "true")
        self.assertEqual(parsed.entries["EMPTY"], "")

    def test_detects_syntax_errors_and_duplicates(self) -> None:
        text = """
        BROKEN_LINE
        123BAD=val
        KEY="unclosed
        DUP=first
        DUP=second
        """
        parsed = parse_env_text(text)
        codes = [i.code for i in parsed.issues]
        self.assertIn("missing_equals", codes)
        self.assertIn("invalid_key", codes)
        self.assertIn("unclosed_quote", codes)
        self.assertIn("duplicate_key", codes)

    def test_generate_example_strips_values(self) -> None:
        src = "# Firebase\nAPI_KEY=secret123\nexport MODE=prod\n"
        out = generate_example_text(src, placeholder="YOUR_VALUE")
        self.assertEqual(out, "# Firebase\nAPI_KEY=YOUR_VALUE\nexport MODE=YOUR_VALUE\n")

    def test_check_env_detects_missing_extra_and_gitignore(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            env_file = root / ".env"
            example_file = root / ".env.example"
            gitignore = root / ".gitignore"

            env_file.write_text("PORT=3000\nEXTRA_VAR=1\nEMPTY_VAR=\n", encoding="utf-8")
            example_file.write_text("PORT=\nAPI_KEY=\n", encoding="utf-8")
            gitignore.write_text("node_modules/\n", encoding="utf-8")

            report = check_env(env_file, example_file, gitignore)
            self.assertTrue(report.has_errors)
            self.assertEqual(report.missing_keys, ["API_KEY"])
            self.assertEqual(report.extra_keys, ["EMPTY_VAR", "EXTRA_VAR"])
            self.assertEqual(report.empty_keys, ["EMPTY_VAR"])
            self.assertIsNotNone(report.gitignore_warning)

    def test_is_env_ignored_respects_negation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            gi = Path(tmp) / ".gitignore"
            gi.write_text(".env\n", encoding="utf-8")
            self.assertTrue(is_env_ignored(gi, ".env"))

            gi.write_text(".env\n!.env\n", encoding="utf-8")
            self.assertFalse(is_env_ignored(gi, ".env"))

    def test_detects_and_masks_secret_patterns(self) -> None:
        fake_key = "AKIA" + "IOSFODNN7EXAMPLE"
        findings = scan_text(f'aws_key = "{fake_key}"', source_path="app.py")
        self.assertEqual(len(findings), 1)
        self.assertEqual(findings[0].rule, "AWS Access Key ID")
        self.assertNotIn(fake_key, findings[0].masked_match)
        self.assertTrue(findings[0].masked_match.startswith("AKIA"))

    def test_respects_ignore_comment(self) -> None:
        fake_key = "AKIA" + "IOSFODNN7EXAMPLE"
        findings = scan_text(f'demo = "{fake_key}"  # envguard:ignore', source_path="doc.py")
        self.assertEqual(findings, [])

    def test_scan_path_skips_env_by_default(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            fake_token = "ghp_" + "A" * 36
            (root / ".env").write_text(f"TOKEN={fake_token}\n", encoding="utf-8")
            (root / "main.py").write_text("print('safe')\n", encoding="utf-8")

            self.assertEqual(scan_path(root, include_env=False), [])
            self.assertEqual(len(scan_path(root, include_env=True)), 1)

    def test_mask_secret_short(self) -> None:
        self.assertEqual(mask_secret("abcd"), "****")

    def test_cli_check_json_pass(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            env_file = root / ".env"
            example_file = root / ".env.example"
            gitignore = root / ".gitignore"

            env_file.write_text("PORT=3000\n", encoding="utf-8")
            example_file.write_text("PORT=\n", encoding="utf-8")
            gitignore.write_text(".env\n", encoding="utf-8")

            buf = io.StringIO()
            with redirect_stdout(buf):
                code = main(
                    [
                        "check",
                        str(env_file),
                        "--example",
                        str(example_file),
                        "--gitignore",
                        str(gitignore),
                        "--format",
                        "json",
                    ]
                )
            self.assertEqual(code, 0)
            payload = json.loads(buf.getvalue())
            self.assertFalse(payload["has_errors"])
            self.assertFalse(payload["has_warnings"])

    def test_cli_example_stdout(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            env_file = Path(tmp) / ".env"
            env_file.write_text("SECRET_KEY=topsecret\n", encoding="utf-8")

            buf = io.StringIO()
            with redirect_stdout(buf):
                code = main(["example", str(env_file), "-o", "-"])
            self.assertEqual(code, 0)
            self.assertEqual(buf.getvalue(), "SECRET_KEY=\n")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _cmd_check(args: argparse.Namespace) -> int:
    env_path = Path(args.env_file)
    if not env_path.is_file():
        print(f"Error: environment file '{env_path}' not found.")
        return 2

    example_path = Path(args.example) if args.example else None
    gitignore_path = None if args.no_gitignore else Path(args.gitignore)

    report = check_env(
        env_path=env_path,
        example_path=example_path,
        gitignore_path=gitignore_path,
        allow_empty=args.allow_empty,
    )

    if args.format == "json":
        print(json.dumps(report.to_dict(), indent=2))
    else:
        print(f"EnvGuard check: {report.env_path}")
        if report.syntax_issues:
            print("\nSyntax issues:")
            for issue in report.syntax_issues:
                tag = issue.severity.upper()
                loc = f"line {issue.line}" if issue.line > 0 else "file"
                print(f"  [{tag}] {loc}: {issue.message}")
        if report.missing_keys:
            print("\nMissing keys (in template, absent from .env):")
            for key in report.missing_keys:
                print(f"  - {key}")
        if report.extra_keys:
            print("\nExtra keys (in .env, absent from template):")
            for key in report.extra_keys:
                print(f"  - {key}")
        if report.empty_keys:
            print("\nEmpty values:")
            for key in report.empty_keys:
                print(f"  - {key}")
        if report.gitignore_warning:
            print(f"\n[WARNING] {report.gitignore_warning}")

        if not report.has_errors and not report.has_warnings:
            print("All checks passed.")

    if report.has_errors:
        return 1
    if args.strict and report.has_warnings:
        return 1
    return 0


def _cmd_scan(args: argparse.Namespace) -> int:
    target = Path(args.path)
    if not target.exists():
        print(f"Error: target path '{target}' does not exist.")
        return 2

    findings = scan_path(target, include_env=args.include_env)
    if args.format == "json":
        print(json.dumps([f.to_dict() for f in findings], indent=2))
    else:
        if not findings:
            print(f"No potential secrets found in '{target}'.")
        else:
            print(f"Found {len(findings)} potential secret(s) in '{target}':")
            for item in findings:
                print(f"  [{item.rule}] {item.path}:{item.line} -> {item.masked_match}")
    return 1 if findings else 0


def _cmd_example(args: argparse.Namespace) -> int:
    source = Path(args.env_file)
    if not source.is_file():
        print(f"Error: environment file '{source}' not found.")
        return 2

    rendered = generate_example_text(
        source.read_text(encoding="utf-8"),
        placeholder=args.placeholder,
    )
    if args.output == "-":
        print(rendered, end="")
    else:
        output_path = Path(args.output)
        output_path.write_text(rendered, encoding="utf-8")
        print(f"Wrote sanitized template to '{output_path}'.")
    return 0


def _cmd_test(_args: argparse.Namespace) -> int:
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(_SelfTest)
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    return 0 if result.wasSuccessful() else 1


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="envguard",
        description="Zero-dependency .env validator, secret scanner, and .env.example generator.",
    )
    parser.add_argument(
        "--version", action="version", version=f"%(prog)s {__version__}"
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    p_check = subparsers.add_parser(
        "check",
        help="Validate .env syntax, compare against .env.example, and verify .gitignore.",
    )
    p_check.add_argument("env_file", nargs="?", default=".env", help="Path to .env file")
    p_check.add_argument(
        "--example",
        default=".env.example",
        help="Path to template file (default: .env.example)",
    )
    p_check.add_argument(
        "--gitignore",
        default=".gitignore",
        help="Path to .gitignore file (default: .gitignore)",
    )
    p_check.add_argument(
        "--no-gitignore",
        action="store_true",
        help="Skip .gitignore safety check",
    )
    p_check.add_argument(
        "--allow-empty",
        action="store_true",
        help="Do not warn on empty variable values",
    )
    p_check.add_argument(
        "--strict",
        action="store_true",
        help="Exit with code 1 on warnings as well as errors",
    )
    p_check.add_argument(
        "--format",
        choices=("text", "json"),
        default="text",
        help="Output format (default: text)",
    )
    p_check.set_defaults(func=_cmd_check)

    p_scan = subparsers.add_parser(
        "scan",
        help="Scan a file or repository for accidentally hardcoded API keys and tokens.",
    )
    p_scan.add_argument("path", nargs="?", default=".", help="File or directory to scan")
    p_scan.add_argument(
        "--include-env",
        action="store_true",
        help="Also scan .env files (skipped by default)",
    )
    p_scan.add_argument(
        "--format",
        choices=("text", "json"),
        default="text",
        help="Output format (default: text)",
    )
    p_scan.set_defaults(func=_cmd_scan)

    p_example = subparsers.add_parser(
        "example",
        help="Generate a sanitized .env.example file from an existing .env file.",
    )
    p_example.add_argument("env_file", nargs="?", default=".env", help="Source .env file")
    p_example.add_argument(
        "-o",
        "--output",
        default=".env.example",
        help="Output file path, or '-' for stdout (default: .env.example)",
    )
    p_example.add_argument(
        "--placeholder",
        default="",
        help="Optional placeholder string for values (default: empty)",
    )
    p_example.set_defaults(func=_cmd_example)

    p_test = subparsers.add_parser(
        "test",
        help="Run built-in unit tests.",
    )
    p_test.set_defaults(func=_cmd_test)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
