import argparse
import os
import subprocess
import sys
from pathlib import Path

from device import pick_device


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True, help="Pfad zum geklonten microsoft/VibeVoice Repo")
    ap.add_argument("--audio", required=True, help="Pfad zur Audio-Datei")
    ap.add_argument("--model", default="microsoft/VibeVoice-ASR", help="HF Model ID oder lokaler model_path")
    ap.add_argument("--prefer", default=None, help="cuda|mps|cpu (optional)")
    args = ap.parse_args()

    repo = Path(args.repo).expanduser().resolve()
    audio = Path(args.audio).expanduser().resolve()
    script = repo / "demo" / "vibevoice_asr_inference_from_file.py"

    if not repo.exists():
        raise SystemExit(f"Repo not found: {repo}")
    if not audio.exists():
        raise SystemExit(f"Audio not found: {audio}")
    if not script.exists():
        raise SystemExit(f"Script not found: {script}")

    device = pick_device(args.prefer)
    print(f"[info] selected device: {device}")

    # Wenn du sicherstellen willst, dass CUDA nicht genutzt wird:
    env = os.environ.copy()
    if device != "cuda":
        env["CUDA_VISIBLE_DEVICES"] = ""  # verhindert versehentliches CUDA

    # Achtung: Ob das Script --device unterstützt hängt von deiner Repo-Version ab.
    cmd = [
        sys.executable,
        str(script),
        "--model_path", args.model,
        "--audio_files", str(audio),
    ]

    # Wenn das Script device-Argument kennt, aktivieren:
    cmd += ["--device", device]

    print("[info] running:", " ".join(cmd))

    p = subprocess.run(
        cmd,
        cwd=str(repo),
        env=env,
        text=True,
    )

    print(f"[info] exit code: {p.returncode}")
    return p.returncode


if __name__ == "__main__":
    raise SystemExit(main())
