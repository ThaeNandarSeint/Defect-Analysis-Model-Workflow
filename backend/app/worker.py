"""Worker entrypoint: `python -m app.worker [--queues cpu,gpu]`.

Without --queues it runs one thread per configured lane (default: cpu+api, and gpu), so a long training run never
blocks frame extraction, annotation or exports. Run natively (not in Docker) on macOS so training can use MPS.
"""
import argparse
import signal
import threading

from app.core.config import get_settings
from app.core.logging import configure_logging
from app.jobs.worker import Worker


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--queues", default=None, help="comma separated, e.g. cpu,gpu (one lane)")
    args = p.parse_args()
    s = get_settings()
    configure_logging(s.log_level, s.log_json)
    lanes = [args.queues.split(",")] if args.queues else s.worker_lanes
    workers = [Worker(q) for q in lanes]

    def stop(*_):
        for w in workers:
            w.stop()
    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    threads = [threading.Thread(target=w.run_forever, name="lane-" + "+".join(w.queues)) for w in workers]
    for t in threads:
        t.start()
    for t in threads:
        while t.is_alive():
            t.join(0.5)


if __name__ == "__main__":
    main()
