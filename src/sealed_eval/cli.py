"""Command-line interface: `sealed-eval freeze | verify | seal | open-test`.

Exit codes: 0 success, 1 verification failed (tampered file), 2 test opening
refused, 3 invalid input.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path

from .errors import ProtocolError, TamperedError, TestAlreadyOpenedError
from .protocol import freeze, verify
from .sealed import AccessLog, open_test, seal


def _cmd_freeze(args: argparse.Namespace) -> int:
    draft = json.loads(Path(args.protocol).read_text(encoding="utf-8"))
    out = Path(args.out) if args.out else Path(args.protocol).with_suffix(".frozen.json")
    digest = freeze(draft, out)
    print(f"frozen {out}\nsha256 {digest}")
    return 0


def _cmd_verify(args: argparse.Namespace) -> int:
    verify(args.protocol, expected_sha256=args.expect)
    print(f"OK {args.protocol}")
    if args.log:
        entries = AccessLog(args.log).entries()
        granted = sum(e["granted"] for e in entries)
        print(f"OK {args.log}: {len(entries)} entries, {granted} granted opening(s)")
    return 0


def _cmd_seal(args: argparse.Namespace) -> int:
    lines = Path(args.case_ids).read_text(encoding="utf-8").splitlines()
    ids = [line.strip() for line in lines if line.strip()]
    manifest = seal(ids)
    digest = manifest.save(args.out)
    print(f"sealed {len(ids)} cases in {args.out}\nsha256 {digest}")
    return 0


def _cmd_open_test(args: argparse.Namespace) -> int:
    _, manifest, entry = open_test(
        args.protocol,
        args.manifest,
        args.log,
        args.purpose,
        max_openings=args.max_openings,
        override_reason=args.override_reason,
    )
    print(json.dumps(entry, indent=2))
    print(f"test set opened: {len(manifest.case_ids)} cases")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="sealed-eval", description="Frozen protocols and sealed test sets."
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("freeze", help="validate a draft protocol and freeze it by SHA-256")
    p.add_argument("protocol", help="draft protocol JSON")
    p.add_argument("--out", help="frozen file (default: <name>.frozen.json)")
    p.set_defaults(func=_cmd_freeze)

    p = sub.add_parser("verify", help="check a frozen protocol (and optionally an access log)")
    p.add_argument("protocol", help="frozen protocol JSON")
    p.add_argument("--expect", help="hash recorded elsewhere that the file must match")
    p.add_argument("--log", help="access log to check for edits or deletions")
    p.set_defaults(func=_cmd_verify)

    p = sub.add_parser("seal", help="seal a test set from a file with one case ID per line")
    p.add_argument("case_ids")
    p.add_argument("--out", required=True, help="manifest JSON to write")
    p.set_defaults(func=_cmd_seal)

    p = sub.add_parser("open-test", help="verify everything and log one test-set opening")
    p.add_argument("--protocol", required=True)
    p.add_argument("--manifest", required=True)
    p.add_argument("--log", required=True, help="append-only JSONL access log")
    p.add_argument("--purpose", required=True)
    p.add_argument("--max-openings", type=int, default=1)
    p.add_argument("--override-reason", help="recorded reason to open beyond the limit")
    p.set_defaults(func=_cmd_open_test)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return args.func(args)
    except TamperedError as e:
        print(f"TAMPERED: {e}", file=sys.stderr)
        return 1
    except TestAlreadyOpenedError as e:
        print(f"REFUSED: {e}", file=sys.stderr)
        return 2
    except (ProtocolError, ValueError, FileExistsError, FileNotFoundError) as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 3


if __name__ == "__main__":
    sys.exit(main())
