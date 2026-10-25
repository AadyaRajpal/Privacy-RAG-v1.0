"""Hardware and software profiling for Privacy RAG v1.0 benchmarks."""

from __future__ import annotations

import hashlib
import json
import os
import platform
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
OUTPUT_FILE = REPO_ROOT / "benchmarks" / "hardware_profile.json"


def run_cmd(cmd: list[str], timeout: float = 10.0) -> str:
    try:
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        return result.stdout.strip()
    except Exception:
        return ""


def get_git_info() -> dict:
    return {
        "commit": run_cmd(["git", "rev-parse", "HEAD"]),
        "branch": run_cmd(["git", "branch", "--show-current"]),
        "remote": run_cmd(["git", "remote", "get-url", "origin"]),
    }


def get_cpu_info() -> dict:
    return {
        "processor": platform.processor(),
        "architecture": platform.machine(),
        "cores_physical": os.cpu_count() or 0,
    }


def get_ram_info() -> dict:
    try:
        import psutil
        vm = psutil.virtual_memory()
        return {
            "total_mb": round(vm.total / (1024 * 1024), 1),
            "available_mb": round(vm.available / (1024 * 1024), 1),
            "percent_used": vm.percent,
        }
    except ImportError:
        return {"error": "psutil not installed"}


def get_os_info() -> dict:
    return {
        "system": platform.system(),
        "release": platform.release(),
        "python_version": platform.python_version(),
    }


def get_docker_info() -> dict:
    return {
        "version": run_cmd(["docker", "--version"]),
        "compose_version": run_cmd(["docker", "compose", "version"]),
    }


def get_ollama_info() -> dict:
    info = {"version": run_cmd(["ollama", "--version"]), "models": []}
    try:
        import httpx
        with httpx.Client(timeout=5.0) as client:
            resp = client.get("http://localhost:11434/api/tags")
            if resp.status_code == 200:
                info["api_models"] = resp.json().get("models", [])
    except Exception:
        info["api_error"] = "unreachable"
    return info


def get_corpus_hash() -> dict:
    corpus_root = REPO_ROOT / "data" / "corpus"
    hashes = {}
    total_size = 0
    file_count = 0
    if corpus_root.exists():
        for fp in sorted(corpus_root.rglob("*")):
            if fp.is_file():
                rel = str(fp.relative_to(corpus_root))
                file_count += 1
                total_size += fp.stat().st_size
                size = fp.stat().st_size
                with open(fp, "rb") as f:
                    data = f.read(65536) + (f.read()[-65536:] if size > 128 * 1024 else b"")
                    hashes[rel] = hashlib.sha256(data).hexdigest()[:16]
    return {"file_count": file_count, "total_size_bytes": total_size, "hashes": hashes}


def get_backend_health() -> dict:
    try:
        import httpx
        with httpx.Client(timeout=5.0) as client:
            health = client.get("http://localhost:8000/healthz")
            ready = client.get("http://localhost:8000/readyz")
            return {
                "health": health.status_code,
                "ready": ready.status_code,
                "ready_body": ready.json() if ready.status_code == 200 else None,
            }
    except Exception as exc:
        return {"error": str(exc)}


def capture_profile() -> dict:
    return {
        "captured_at": datetime.now(UTC).isoformat(),
        "hostname": platform.node(),
        "os": get_os_info(),
        "cpu": get_cpu_info(),
        "ram": get_ram_info(),
        "git": get_git_info(),
        "docker": get_docker_info(),
        "ollama": get_ollama_info(),
        "corpus": get_corpus_hash(),
        "backend": get_backend_health(),
    }


def main() -> int:
    print("Capturing hardware profile...")
    profile = capture_profile()
    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_FILE.write_text(json.dumps(profile, indent=2))
    print(f"Saved to: {OUTPUT_FILE}")
    print(f"OS: {profile['os']['system']} {profile['os']['release']}")
    print(f"Python: {profile['os']['python_version']}")
    print(f"CPU: {profile['cpu']['cores_physical']} cores")
    print(f"RAM: {profile['ram'].get('total_mb', 'N/A')} MB")
    print(f"Git: {profile['git']['commit'][:8]} on {profile['git']['branch']}")
    print(f"Corpus: {profile['corpus']['file_count']} files")
    return 0


if __name__ == "__main__":
    sys.exit(main())
