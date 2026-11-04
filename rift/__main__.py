"""Rift command line entry point."""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import sys

from .policy import load_config, resolve
from .runtime import Engine


def main() -> int:
    parser = argparse.ArgumentParser(prog="rift")
    parser.add_argument("--config", type=Path, required=True)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("plan", help="inspect effective policy without loading the model")
    run = commands.add_parser("run", help="generate a response to a prompt")
    run.add_argument("prompt", nargs="?", help="defaults to reading stdin")
    run.add_argument("--max-tokens", type=int, default=128)
    run.add_argument("--owner", help="cache namespace when using vLLM exact prefix reuse")
    server = commands.add_parser("serve", help="run a single-tenant loopback endpoint")
    server.add_argument("--port", type=int, default=8765)
    server.add_argument("--owner", help="fixed cache namespace for vLLM exact prefix reuse")
    args = parser.parse_args()
    try:
        model, policy = load_config(args.config)
        if args.command == "plan":
            report = asdict(resolve(model, policy))
        elif args.command == "run":
            engine = Engine(model, policy)
            prompt = args.prompt if args.prompt is not None else sys.stdin.read()
            report = {
                "plan": asdict(engine.plan),
                "generation": asdict(engine.generate(prompt, args.max_tokens, args.owner)),
            }
        else:
            from .server import serve

            if not 0 <= args.port <= 65535:
                raise ValueError("port must be in [0, 65535]")
            serve(Engine(model, policy), args.port, args.owner)
            return 0
    except KeyboardInterrupt:
        return 130
    except (OSError, RuntimeError, TypeError, ValueError) as error:
        print(f"rift: {error}", file=sys.stderr)
        return 1
    print(json.dumps(report, ensure_ascii=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
