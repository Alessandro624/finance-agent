"""Shared notebook setup. No third-party imports are needed before installation."""

import json
import os
import re
import shutil
import socket
import subprocess
import sys
import tempfile
import time
from importlib.util import find_spec
from pathlib import Path
from urllib.request import urlopen

from src.model_ids import MODELS

ROOT = Path(__file__).resolve().parents[1]


def install(backend, *, dashboard=False, voice=False):
    """Install in this kernel, including uv environments without pip."""
    if backend is not None and backend not in MODELS:
        raise ValueError("Choose ollama or unsloth.")
    if find_spec("pip"):
        command = [sys.executable, "-m", "pip", "install"]
    elif uv := shutil.which("uv"):
        command = [uv, "pip", "install", "--python", sys.executable]
    else:
        raise RuntimeError("This kernel needs pip or uv on PATH.")
    requirements = (
        "requirements-voice.txt" if voice else "requirements-ui.txt" if dashboard else "requirements.txt"
    )
    packages = ["-r", requirements]
    if backend == "unsloth":
        if not (shutil.which("nvidia-smi") or os.environ.get("CUDA_VISIBLE_DEVICES")):
            raise RuntimeError("Select a GPU runtime for Unsloth or choose Ollama.")
        packages.append("unsloth")
    print("Installing", *packages, flush=True)
    subprocess.run([*command, *packages], cwd=ROOT, check=True)


def ready(url):
    try:
        with urlopen(url, timeout=2) as response:
            return response.status == 200
    except OSError:
        return False


class NotebookServices:
    """Track only processes launched by this kernel. Never stop an external Ollama server."""

    def __init__(self):
        self.ollama = self.dashboard = self.tunnel = None

    def stop(self):
        for process in (self.tunnel, self.dashboard, self.ollama):
            if process and process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait(timeout=5)

    def prepare_ollama(self, model, url="http://127.0.0.1:11434", *, colab=False):
        """Reuse an existing server, including WSL, and fetch only missing weights."""
        host = url.rstrip("/")
        api = host + "/api/tags"
        local_env = {**os.environ, "OLLAMA_HOST": host}

        if not ready(api):
            if host not in ("http://127.0.0.1:11434", "http://localhost:11434"):
                raise RuntimeError(
                    f"Cannot reach {api}. Check the server address and start Ollama on that host."
                )

            if not shutil.which("ollama"):
                if not colab:
                    raise RuntimeError(
                        f"Cannot reach {api}. Start Ollama in WSL or set url to its reachable address."
                    )

                installer = Path(tempfile.mkdtemp()) / "install.sh"
                subprocess.run(
                    ["curl", "-fsSL", "https://ollama.com/install.sh", "-o", str(installer)], check=True
                )

                if not shutil.which("zstd"):
                    subprocess.run(["apt-get", "update", "-qq"], check=True)
                    subprocess.run(["apt-get", "install", "-y", "-qq", "zstd"], check=True)

                print("Installing Ollama in this Colab runtime...", flush=True)

                log_path = installer.with_name("install.log")

                with log_path.open("w") as log:
                    result = subprocess.run(["sh", str(installer)], stdout=log, stderr=subprocess.STDOUT)

                if result.returncode:
                    tail = log_path.read_text(errors="replace")[-3000:]
                    raise RuntimeError(
                        f"Ollama installation failed ({result.returncode}). Log: {log_path}\n{tail}"
                    )
            ollama_log = Path(tempfile.mkdtemp()) / "ollama.log"

            with ollama_log.open("w") as log:
                self.ollama = subprocess.Popen(
                    ["ollama", "serve"], env=local_env, stdout=log, stderr=subprocess.STDOUT
                )

            for _ in range(60):
                if ready(api):
                    break

                if self.ollama.poll() is not None:
                    raise RuntimeError(ollama_log.read_text(errors="replace")[-2000:])
                time.sleep(1)
            else:
                raise RuntimeError(f"Ollama startup timed out. Check {ollama_log}")

        with urlopen(api, timeout=5) as response:
            installed = {m["name"] for m in json.load(response)["models"]}

        if model not in installed:
            from urllib.request import Request

            print(f"Downloading {model} on {host} ...", flush=True)
            request = Request(
                host + "/api/pull",
                data=json.dumps({"model": model, "stream": True}).encode(),
                headers={"Content-Type": "application/json"},
            )

            with urlopen(request, timeout=600) as response:
                status = None

                for line in response:
                    event = json.loads(line)

                    if "error" in event:
                        raise RuntimeError(event["error"])
                    status = event.get("status")

                if status != "success":
                    raise RuntimeError("The download did not complete. Rerun this cell to resume.")

    def start_dashboard(self, backend, model, url, voice):
        """Start Streamlit on loopback and wait for its health endpoint."""
        if self.dashboard and self.dashboard.poll() is None:
            raise RuntimeError("Stop the existing dashboard before restarting it.")
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]
        env = dict(
            os.environ,
            FINANCE_DEMO_BACKEND=backend,
            FINANCE_DEMO_MODEL=model,
            FINANCE_DEMO_VOICE=str(int(voice)),
            FINANCE_OLLAMA_URL=url.rstrip("/"),
        )
        log_path = Path(tempfile.mkdtemp()) / "streamlit.log"
        with log_path.open("w") as log:
            self.dashboard = subprocess.Popen(
                [
                    sys.executable,
                    "-m",
                    "streamlit",
                    "run",
                    "dashboard.py",
                    "--server.headless=true",
                    "--server.address=127.0.0.1",
                    f"--server.port={port}",
                ],
                cwd=ROOT,
                env=env,
                stdout=log,
                stderr=subprocess.STDOUT,
            )
        for _ in range(60):
            if ready(f"http://127.0.0.1:{port}/_stcore/health"):
                return port
            if self.dashboard.poll() is not None:
                raise RuntimeError(log_path.read_text(errors="replace")[-2000:])
            time.sleep(1)
        self.stop()
        raise TimeoutError(f"Streamlit startup failed. See {log_path}")

    def public_link(self, port):
        """Optional Colab fallback. Do not start a second tunnel on a cell rerun."""
        if not self.dashboard or self.dashboard.poll() is not None:
            raise RuntimeError("Start the dashboard first.")
        if self.tunnel and self.tunnel.poll() is None:
            return self.tunnel_url
        folder = Path(tempfile.mkdtemp())
        binary = folder / "cloudflared"
        release = "https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64"
        subprocess.run(["curl", "-fsSL", "--max-time", "60", release, "-o", str(binary)], check=True)
        binary.chmod(0o700)
        log_path = folder / "tunnel.log"
        with log_path.open("w") as log:
            self.tunnel = subprocess.Popen(
                [str(binary), "tunnel", "--url", f"http://127.0.0.1:{port}"],
                stdout=log,
                stderr=subprocess.STDOUT,
            )
        for _ in range(30):
            match = re.search(r"https://[-a-z0-9]+\.trycloudflare\.com", log_path.read_text(errors="replace"))
            if match:
                self.tunnel_url = match.group()
                return self.tunnel_url
            if self.tunnel.poll() is not None:
                break
            time.sleep(1)
        if self.tunnel.poll() is None:
            self.tunnel.kill()
            self.tunnel.wait(timeout=5)
        raise RuntimeError(f"No public URL received. See {log_path}")


def review_answers(path):
    """Write a separate review and preserve the original answers for audit."""
    from datetime import datetime

    import pandas as pd

    review = pd.read_csv(path, keep_default_na=False)
    for index, row in review.iterrows():
        print(row.question, row.expected, row.answer, sep="\n")
        print("Tools:", row.tools or "none", "| Flags:", row["flags"] or "none")
        verdict = ""
        while verdict not in {"pass", "fail", "unclear"}:
            verdict = input("Verdict (pass/fail/unclear): ").strip().lower()
        review.at[index, "verdict"] = verdict
        review.at[index, "notes"] = input("Reason: ")
    destination = path.parent / "reviewed" / f"{path.stem}_{datetime.now():%Y%m%d_%H%M%S_%f}.csv"
    destination.parent.mkdir(exist_ok=True)
    review.to_csv(destination, index=False, mode="x")
    print("Saved", destination)
    return review
