"""Reproduce out-of-fold grouped-CV predictions and summarize fixed-threshold F1."""

import sys
import threading
import time
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from qktox.classical_f1_analysis import run_f1_analysis


def format_elapsed(seconds: float) -> str:
    """Format seconds as HH:MM:SS."""
    seconds = int(seconds)
    hours, rem = divmod(seconds, 3600)
    minutes, secs = divmod(rem, 60)
    return f"{hours:02d}:{minutes:02d}:{secs:02d}"


class RealTimeTracker:
    """Live elapsed-time tracker that runs in a background thread.

    - On an interactive terminal it updates a single line every `interval` seconds.
    - When output is redirected (log file, CI), it prints a new line every
      `log_every` seconds instead, so logs don't fill with carriage returns.
    """

    _SPINNER = "|/-\\"

    def __init__(self, label: str = "Running F1 analysis", interval: float = 1.0,
                 log_every: float = 30.0):
        self.label = label
        self.interval = interval
        self.log_every = log_every
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._start_time = 0.0
        self._is_tty = sys.stdout.isatty()

    @property
    def elapsed(self) -> float:
        return time.perf_counter() - self._start_time

    def start(self) -> None:
        self._start_time = time.perf_counter()
        print(f"Started at {datetime.now():%Y-%m-%d %H:%M:%S}")
        self._thread.start()

    def stop(self) -> float:
        self._stop.set()
        self._thread.join()
        if self._is_tty:
            sys.stdout.write("\r" + " " * 80 + "\r")
            sys.stdout.flush()
        total = self.elapsed
        print(f"Finished at {datetime.now():%Y-%m-%d %H:%M:%S}")
        print(f"Total elapsed time: {format_elapsed(total)} ({total:.1f}s)")
        return total

    def _run(self) -> None:
        tick = 0
        last_log = 0.0
        while not self._stop.wait(self.interval):
            elapsed = self.elapsed
            if self._is_tty:
                spin = self._SPINNER[tick % len(self._SPINNER)]
                sys.stdout.write(f"\r{spin} {self.label}... elapsed {format_elapsed(elapsed)}")
                sys.stdout.flush()
            elif elapsed - last_log >= self.log_every:
                print(f"[tracker] {self.label}... elapsed {format_elapsed(elapsed)}", flush=True)
                last_log = elapsed
            tick += 1


def main() -> int:
    root = Path(__file__).resolve().parents[1]

    tracker = RealTimeTracker()
    tracker.start()
    try:
        result = run_f1_analysis(root)
    finally:
        # Always stop the tracker, even if the analysis raises.
        tracker.stop()

    manifest = result["manifest"]
    print(f"Status: {manifest['status']}")
    print(f"Completed model candidates: {manifest['evaluated_complete_model_candidates']}")
    print(f"OOF predictions: {manifest['oof_prediction_count']}")
    print(f"F1 analysis: {result['output_dir']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

