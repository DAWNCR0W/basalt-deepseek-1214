"""Launch the 1214 profile from this checkout or the matching release archive."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import sys
import tempfile

ROOT = Path(__file__).resolve().parent
PROFILE = ROOT / "profile-1214.json"
SIDECAR = "BASALT_DEEPSEEK_DIRECT_EXPERT_SIDECAR"


def bounded(minimum: int, maximum: int):
    def parse(value: str) -> int:
        n = int(value)
        if not minimum <= n <= maximum:
            raise argparse.ArgumentTypeError(f"expected {minimum}..{maximum}")
        return n
    return parse


def arguments(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, default=ROOT / "models",
                        help="directory containing the pack, experts, ranking and optional BF16 vision companion")
    parser.add_argument("--engine", type=Path, default=ROOT / "bin" / ("basalt.exe" if os.name == "nt" else "basalt"),
                        help="path to the native executable from this fork")
    parser.add_argument("--slots", "--max-running", type=bounded(1, 64), help="requested concurrent slots (default 3)")
    parser.add_argument("--context", "--max-context", type=bounded(1024, 1048576),
                        help="tokens per slot, total input plus output (default 262144)")
    parser.add_argument("--resident-gib", type=bounded(1, 65535), help="resident RAM budget in GiB (default 41)")
    parser.add_argument("--port", type=bounded(1, 65535), help="loopback TCP port (default 8080)")
    parser.add_argument("--vision", choices=("dynamic", "off"), help="encode images on demand or use only text")
    parser.add_argument("--api-key-file", type=Path, help="server key on the first line of a private local file")
    parser.add_argument("--check", action="store_true", help="check files, flags and options without loading a model")
    parser.add_argument("--verify", action="store_true", help="also hash both large files before continuing (reads 120 GB)")
    return parser.parse_args(argv)


def check_file(path: Path, spec: dict, full: bool) -> None:
    if not path.is_file():
        raise ValueError(f"missing file: {path}")
    if path.stat().st_size != spec["bytes"]:
        raise ValueError(f"incorrect size: {path.name}")
    with path.open("rb") as source:
        if path.suffix == ".prof" or full:
            if hashlib.file_digest(source, "sha256").hexdigest() != spec["sha256"]:
                raise ValueError(f"SHA-256 mismatch: {path.name}")
        elif path.suffix == ".gguf":
            if source.read(8) != b"GGUF\x03\x00\x00\x00":
                raise ValueError(f"invalid BF16 vision companion: {path.name}")
        elif source.read(12) != b"BASALTMF\x02\x00\x00\x00":
            raise ValueError(f"invalid Basalt v2 header: {path.name}")


def prepare(args: argparse.Namespace) -> tuple[dict, dict[str, str]]:
    profile = json.loads(PROFILE.read_text(encoding="utf-8"))
    config = profile["config"]
    model, = config["models"]
    pack = model["model"]
    ranking = model["expert-profile"]
    sidecar = pack + ".experts"
    projector = pack + ".mmproj.gguf"
    names = (pack, sidecar, ranking, projector)
    if set(names) != set(profile["files"]) or any(Path(n).name != n for n in names):
        raise ValueError("invalid file list in bundled profile")
    directory = args.model_dir.expanduser().resolve()
    if args.vision is not None:
        model["vision"] = args.vision
    for name in names:
        if name == projector and model["vision"] == "off":
            continue
        # The server validates the projector digest in model_config before launching the engine.
        check_file(directory / name, profile["files"][name], args.verify and name != projector)
    model["model"] = str(directory / pack)
    model["expert-profile"] = str(directory / ranking)
    for field, override in (("max-running", args.slots), ("max-context", args.context),
                            ("resident-budget-gib", args.resident_gib)):
        if override is not None:
            model[field] = override
    server = config["server"]
    server["host"] = "127.0.0.1"
    if args.port is not None:
        server["port"] = args.port
    # Only read tuning variables from the profile distributed with this script.
    env = profile["environment"]
    if not all(re.fullmatch(r"BASALT_DEEPSEEK_[A-Z0-9_]+", k) and isinstance(v, str) for k, v in env.items()):
        raise ValueError("invalid engine environment in bundled profile")
    env[SIDECAR] = str(directory / sidecar)
    return config, env


def main(argv: list[str]) -> int:
    if sys.version_info < (3, 12):
        raise ValueError("Python 3.12 or newer is required")
    args = arguments(argv)
    engine = args.engine.expanduser().resolve()
    if not engine.is_file():
        raise ValueError(f"engine missing, use --engine PATH: {engine}")
    config, env = prepare(args)
    model = config["models"][0]
    os.environ.update(env)
    sys.path.insert(0, str(ROOT))
    from serve import server
    from serve.config import check_engine_flags, engine_flags_of
    from serve.config_check import problems

    with tempfile.TemporaryDirectory(prefix="basalt-1214-") as folder:
        path = Path(folder) / "config.json"
        path.write_text(json.dumps(config), encoding="utf-8")
        cli = ["--config", str(path), "--engine-bin", str(engine)]
        if args.api_key_file:
            key = args.api_key_file.expanduser().resolve()
            server.api_key_from_file(str(key))
            cli.extend(["--api-key-file", str(key)])
        errors = problems(str(path))
        if errors:
            raise ValueError(str(errors))
        settings = server.model_settings(server.build_parser(), cli)
        (parsed, _, engine_args, cli_args), = settings
        server.check_settings(parsed, engine_args, cli_args)
        if args.check:
            flags = engine_flags_of(str(engine))
            if not flags:
                raise ValueError("could not query the engine with --list-flags")
            check_engine_flags(engine_args, flags, "1214 profile")
        missing = server.model_file_problems(settings)
        if missing:
            raise ValueError("\n".join(missing))
        if (parsed.host != "127.0.0.1" or parsed.max_running != model["max-running"]
                or parsed.vision != model["vision"]):
            raise ValueError("server options did not round-trip")
        print(f"Requested {parsed.max_running} slot(s) x {model['max-context']} tokens, "
              f"resident budget {model['resident-budget-gib']} GiB, vision {parsed.vision}, "
              f"{parsed.host}:{parsed.port}", flush=True)
        if args.check:
            if parsed.vision == "dynamic":
                from serve.engine.modelfile import ModelSpec, model_config
                cfg = model_config(ModelSpec(parsed.model, vision=parsed.vision), str(engine))
                if "--vision" not in cfg["args"] or cfg["vision"]["mode"] != "dynamic":
                    raise ValueError("dynamic image encoder was not selected")
                print("OK: BF16 vision companion SHA-256 and dynamic image configuration.")
            mode = "SHA-256" if args.verify else "sizes and headers"
            print(f"OK: pack and sidecar ({mode}), ranking SHA-256, server options and native flags. "
                  "No inference or GPU test. Actual capacity is checked at startup.")
            return 0
        if not args.api_key_file:
            print("Loopback only, no API key. Use --api-key-file for authentication.", file=sys.stderr)
        sys.argv = [str(ROOT / "serve/server.py"), *cli]
        return server.main()


if __name__ == "__main__":
    try:
        sys.exit(main(sys.argv[1:]))
    except (OSError, ValueError, ImportError) as why:
        sys.exit(f"1214: {why}")
