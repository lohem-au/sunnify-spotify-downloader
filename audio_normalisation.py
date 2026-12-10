"""Two-pass loudness normalisation for downloaded audio.

Standalone module: stdlib only, shells out to a local FFmpeg/FFprobe binary.
No Qt, no yt-dlp imports, so it can be exercised on its own (see __main__).

How it works
------------
Pass 1 measures the file's integrated loudness (LUFS), true peak (dBTP),
loudness range (LU) and threshold with ffmpeg's loudnorm filter in analysis
mode (print_format=json).
Pass 2 re-encodes the file applying loudnorm with those measured values and
linear=true, which makes ffmpeg apply a static gain wherever possible. Per
the filter's own rules, linear mode is only used when the target loudness can
be reached without pushing the true peak past the ceiling; otherwise the
filter automatically reverts to dynamic mode, so the true-peak ceiling is
never violated at the cost of missing the target.

The result is written to a temporary file next to the original, verified,
then atomically os.replace()d over it. The original is never touched until
the normalised output exists in full.

Metadata note: ffmpeg copies global/tag metadata by default, but attached
artwork rides a non-audio stream and is dropped by -vn. In Sunnify's
pipeline this is moot: tags and cover art are written by the existing
mutagen writers *after* normalisation.
"""

from __future__ import annotations

import json
import logging
import os
import shutil
import subprocess
import sys

log = logging.getLogger("sunnify")

# ---------------------------------------------------------------------------
# Tunables. Ranges mirror ffmpeg's loudnorm option limits; the custom-target
# range is the app's own (stricter) allowance for user input.
# ---------------------------------------------------------------------------

DEFAULT_TARGET_LUFS = -16.0
PRESET_TARGETS = {"Quiet": -18.0, "Balanced": -16.0, "Loud": -14.0}
CUSTOM_TARGET_MIN_LUFS = -24.0
CUSTOM_TARGET_MAX_LUFS = -9.0
TRUE_PEAK_CEILING_DBTP = -1.5
LOUDNESS_RANGE_TARGET_LU = 11.0

# Refuse to "normalise" effectively silent input: reaching any sane target
# from below this would mean amplifying the noise floor by 30+ dB.
_SILENT_INPUT_FLOOR_LUFS = -45.0

# ffmpeg's loudnorm option ranges (ref: ffmpeg.org/ffmpeg-filters.html#loudnorm)
_LOUDNORM_I_RANGE = (-70.0, -5.0)
_LOUDNORM_TP_RANGE = (-9.0, 0.0)
_LOUDNORM_LRA_RANGE = (1.0, 50.0)

SUPPORTED_SAMPLE_RATES = ("auto", "44100", "48000")


class NormalisationError(RuntimeError):
    """Loudness analysis or normalisation could not be completed safely."""


def _binary(name: str, ffmpeg_dir: str | None) -> str:
    """Locate an ffmpeg/ffprobe binary, preferring an explicit directory."""
    if ffmpeg_dir:
        exe = f"{name}.exe" if sys.platform == "win32" else name
        candidate = os.path.join(ffmpeg_dir, exe)
        if os.path.isfile(candidate):
            return candidate
        raise NormalisationError(f"FFmpeg binary not found in {ffmpeg_dir}")
    found = shutil.which(name)
    if not found:
        raise NormalisationError(
            "FFmpeg not found. Install FFmpeg (brew install ffmpeg on macOS, "
            "winget install Gyan.FFmpeg on Windows, or your package manager)"
        )
    return found


def _run(cmd: list[str]) -> subprocess.CompletedProcess:
    try:
        return subprocess.run(cmd, capture_output=True, text=True)
    except OSError as exc:
        raise NormalisationError(f"Could not execute {cmd[0]!r}: {exc}") from exc
    except subprocess.SubprocessError as exc:
        raise NormalisationError(f"{cmd[0]!r} did not finish: {exc}") from exc


def _extract_json_block(stderr: str) -> dict | None:
    """Pull the loudnorm measurement JSON (the last {...} block) out of stderr."""
    start = stderr.find("{")
    end = stderr.rfind("}")
    if start == -1 or end <= start:
        return None
    try:
        parsed = json.loads(stderr[start : end + 1])
    except json.JSONDecodeError:
        return None
    return parsed if isinstance(parsed, dict) else None


def _measured_values(analysis: dict) -> dict:
    """Validate the pass-1 JSON and return the four values pass 2 needs."""
    try:
        return {
            "measured_I": float(analysis["input_i"]),
            "measured_TP": float(analysis["input_tp"]),
            "measured_LRA": float(analysis["input_lra"]),
            "measured_thresh": float(analysis["input_thresh"]),
        }
    except (KeyError, TypeError, ValueError) as exc:
        raise NormalisationError(
            "FFmpeg's loudnorm analysis returned unexpected values"
        ) from exc


def analyze_loudness(path: str, ffmpeg_dir: str | None = None) -> dict:
    """Pass 1: measure loudness metadata of *path* without rendering audio.

    Returns the parsed loudnorm JSON (input_i / input_tp / input_lra /
    input_thresh and friends, exactly as ffmpeg prints them).
    """
    if not os.path.isfile(path):
        raise NormalisationError(f"File not found: {path}")

    cmd = [
        _binary("ffmpeg", ffmpeg_dir),
        "-hide_banner",
        "-nostdin",
        "-i",
        path,
        "-af",
        (
            "loudnorm=I="
            f"{DEFAULT_TARGET_LUFS}:TP={TRUE_PEAK_CEILING_DBTP}:"
            f"LRA={LOUDNESS_RANGE_TARGET_LU}:print_format=json"
        ),
        "-vn",
        "-f",
        "null",
        "-",
    ]
    proc = _run(cmd)
    analysis = _extract_json_block(proc.stderr or "")
    if proc.returncode != 0 or not analysis:
        # stderr carries the usual "At least one output file must be specified"
        # style error when the input isn't readable audio
        detail = (proc.stderr or "").strip().splitlines()
        tail = detail[-1] if detail else "no output"
        raise NormalisationError(f"FFmpeg analysis failed for {path}: {tail}")
    return analysis


def _encoding_args(fmt: str, quality: str | None) -> list[str]:
    """Encoder arguments for the chosen output format, mirroring what the
    download pipeline already requests (bitrate in kbps for lossy formats)."""
    if fmt == "mp3":
        args = ["-c:a", "libmp3lame"]
    elif fmt == "m4a":
        args = ["-c:a", "aac", "-movflags", "+faststart"]
    elif fmt == "opus":
        args = ["-c:a", "libopus"]
    elif fmt == "flac":
        args = ["-c:a", "flac"]
    elif fmt == "wav":
        args = ["-c:a", "pcm_s16le"]
    else:
        raise NormalisationError(f"Unsupported format: {fmt}")
    if quality and fmt in ("mp3", "m4a", "opus"):
        args += ["-b:a", f"{quality}k"]
    return args


def _sample_rate_args(path: str, sample_rate: str, ffmpeg_dir: str | None) -> list[str]:
    """-ar for the output: an explicit setting wins; "auto" keeps the source
    rate (probed, never guessed, so loudnorm's internal 192 kHz upsampling in
    dynamic mode never leaks into the output)."""
    if sample_rate and sample_rate != "auto":
        if not sample_rate.isdigit() or int(sample_rate) not in (44100, 48000):
            raise NormalisationError(f"Invalid sample rate: {sample_rate}")
        return ["-ar", sample_rate]
    probe = _run(
        [
            _binary("ffprobe", ffmpeg_dir),
            "-v",
            "error",
            "-select_streams",
            "a:0",
            "-show_entries",
            "stream=sample_rate",
            "-of",
            "default=nw=1:nk=1",
            path,
        ]
    )
    rate = (probe.stdout or "").strip()
    return ["-ar", rate] if rate.isdigit() else []


def build_normalisation_filter(target_lufs: float, measured: dict) -> str:
    """The pass-2 loudnorm filter string with the measured values baked in."""
    return (
        "loudnorm="
        f"I={target_lufs}:TP={TRUE_PEAK_CEILING_DBTP}:LRA={LOUDNESS_RANGE_TARGET_LU}"
        f":measured_I={measured['measured_I']}"
        f":measured_TP={measured['measured_TP']}"
        f":measured_LRA={measured['measured_LRA']}"
        f":measured_thresh={measured['measured_thresh']}"
        ":linear=true"
    )


def normalise_file(
    path: str,
    target_lufs: float,
    ffmpeg_dir: str | None = None,
    quality: str | None = None,
    sample_rate: str = "auto",
) -> str:
    """Two-pass loudness-normalise *path* in place, preserving the format.

    Returns the (unchanged) path on success. On any failure the original is
    left exactly as it was and NormalisationError is raised.
    """
    if not os.path.isfile(path):
        raise NormalisationError(f"File not found: {path}")
    if not (_LOUDNORM_I_RANGE[0] <= target_lufs <= _LOUDNORM_I_RANGE[1]):
        raise NormalisationError(
            f"Target loudness {target_lufs} LUFS is outside ffmpeg's supported range "
            f"({_LOUDNORM_I_RANGE[0]} to {_LOUDNORM_I_RANGE[1]} LUFS)"
        )

    log.info("normalising: %s -> %.1f LUFS", path, target_lufs)
    analysis = analyze_loudness(path, ffmpeg_dir)
    measured = _measured_values(analysis)
    if measured["measured_I"] < _SILENT_INPUT_FLOOR_LUFS:
        raise NormalisationError(
            f"{os.path.basename(path)} is effectively silent "
            f"({measured['measured_I']} LUFS); not normalising"
        )

    directory = os.path.dirname(path) or "."
    ext = os.path.splitext(path)[1].lstrip(".").lower()
    stem = os.path.splitext(os.path.basename(path))[0]
    tmp = os.path.join(directory, f".{stem}.loudnorm-tmp.{ext}")

    filter_chain = build_normalisation_filter(target_lufs, measured)
    cmd = [
        _binary("ffmpeg", ffmpeg_dir),
        "-hide_banner",
        "-nostdin",
        "-i",
        path,
        "-vn",
        "-af",
        filter_chain,
        *_encoding_args(ext, quality),
        *_sample_rate_args(path, sample_rate, ffmpeg_dir),
        "-y",
        tmp,
    ]
    try:
        proc = _run(cmd)
        if proc.returncode != 0 or not os.path.isfile(tmp) or os.path.getsize(tmp) == 0:
            detail = (proc.stderr or "").strip().splitlines()
            tail = detail[-1] if detail else "no output"
            raise NormalisationError(f"FFmpeg normalisation failed: {tail}")
        # sanity check: the temp file must be decodable audio before it is
        # allowed to replace the original
        check = _run(
            [
                _binary("ffprobe", ffmpeg_dir),
                "-v",
                "error",
                "-select_streams",
                "a:0",
                "-show_entries",
                "format=duration",
                "-of",
                "default=nw=1:nk=1",
                tmp,
            ]
        )
        if check.returncode != 0 or not (check.stdout or "").strip():
            raise NormalisationError("normalised temp file is not valid audio")
        os.replace(tmp, path)
    except Exception:
        # never leave a half-written temp file behind, and never touch the
        # original until the normalised version exists in full
        try:
            if os.path.exists(tmp):
                os.remove(tmp)
        except OSError:
            pass
        raise
    log.info("normalisation complete: %s", path)
    return path


def main(argv: list[str] | None = None) -> int:
    """Minimal CLI so the module can be tested without the full pipeline:
    audio_normalisation.py [--target LUFS] [--quality KBPS] FILE [FILE ...]"""
    import argparse

    parser = argparse.ArgumentParser(
        description="Loudness-normalise audio files (two-pass, ffmpeg loudnorm)."
    )
    parser.add_argument("paths", nargs="+", help="audio files to normalise in place")
    parser.add_argument(
        "--target", type=float, default=DEFAULT_TARGET_LUFS, metavar="LUFS",
        help="target loudness (default -16)",
    )
    parser.add_argument(
        "--quality", default=None, metavar="KBPS",
        help="bitrate for lossy formats (mp3/m4a/opus)",
    )
    parser.add_argument(
        "--ffmpeg-dir", default=None,
        help="directory containing ffmpeg/ffprobe",
    )
    args = parser.parse_args(argv)

    failed = 0
    for path in args.paths:
        try:
            normalise_file(path, args.target, ffmpeg_dir=args.ffmpeg_dir, quality=args.quality)
            print(f"normalised: {path}")
        except NormalisationError as exc:
            failed += 1
            print(f"failed: {path}: {exc}", file=sys.stderr)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
