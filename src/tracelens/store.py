"""Run directories: manifest.json + traces.jsonl (write-once, hash-sealed) + eval_results.json."""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

from .schema import Trace


class IntegrityError(Exception):
    """traces.jsonl no longer matches the hash recorded when the run was written."""


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


class RunStore:
    def __init__(self, root: str | Path = "runs") -> None:
        self.root = Path(root)

    def run_dir(self, run_id: str) -> Path:
        return self.root / run_id

    def write_run(self, run_id: str, system_config: dict[str, Any], traces: Iterable[Trace]) -> Path:
        traces = list(traces)
        d = self.run_dir(run_id)
        if (d / "traces.jsonl").exists():
            raise FileExistsError(f"run {run_id!r} already exists; traces are immutable")
        d.mkdir(parents=True, exist_ok=True)
        with open(d / "traces.jsonl", "w", encoding="utf-8") as fh:
            for t in traces:
                fh.write(json.dumps(t.to_dict(), ensure_ascii=False) + "\n")
        manifest = {
            "run_id": run_id,
            "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "system_config": system_config,
            "n_traces": len(traces),
            "traces_sha256": _sha256(d / "traces.jsonl"),
        }
        (d / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        return d

    def load_manifest(self, run_id: str) -> dict[str, Any]:
        return json.loads((self.run_dir(run_id) / "manifest.json").read_text("utf-8"))

    def verify_run(self, run_id: str) -> bool:
        """True when traces.jsonl still hashes to the value sealed in the manifest."""
        d = self.run_dir(run_id)
        return _sha256(d / "traces.jsonl") == self.load_manifest(run_id).get("traces_sha256")

    def load_traces(self, run_id: str, verify: bool = True) -> list[Trace]:
        if verify and not self.verify_run(run_id):
            raise IntegrityError(f"run {run_id!r}: traces.jsonl was modified after it was written")
        out: list[Trace] = []
        with open(self.run_dir(run_id) / "traces.jsonl", encoding="utf-8") as fh:
            for line in fh:
                if line.strip():
                    out.append(Trace.from_dict(json.loads(line)))
        return out

    def write_eval(self, run_id: str, results: dict[str, Any], name: str = "eval_results.json") -> Path:
        """Store derived results with provenance: which exact trace set they were computed from."""
        from . import __version__

        results = dict(results)
        results["provenance"] = {
            "traces_sha256": self.load_manifest(run_id).get("traces_sha256"),
            "tracelens_version": __version__,
        }
        path = self.run_dir(run_id) / name
        path.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
        return path

    def load_eval(self, run_id: str, name: str = "eval_results.json") -> dict[str, Any]:
        return json.loads((self.run_dir(run_id) / name).read_text("utf-8"))
