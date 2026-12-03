"""Durable response journals and checkpoints. This module needs no GPU libraries."""

from __future__ import annotations

import csv
import hashlib
import json
import os
from pathlib import Path


def atomic_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def atomic_csv(path, rows):
    rows = list(rows)
    if not rows:
        return
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def file_hash(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_journal(path, repair=True):
    """Recover only a torn last line; malformed earlier records are an error."""
    path = Path(path)
    if not path.exists():
        return []
    raw = path.read_bytes()
    lines = raw.splitlines(keepends=True)
    rows, offset = [], 0
    for index, line in enumerate(lines):
        try:
            row = json.loads(line)
        except (ValueError, UnicodeDecodeError):
            if index != len(lines) - 1 or line.endswith(b"\n"):
                raise RuntimeError(f"Corrupt journal record {index + 1}: {path}") from None
            if not repair:
                break
            backup = path.with_suffix(".torn_tail.bin")
            if backup.exists() and backup.read_bytes() != raw[offset:]:
                raise RuntimeError("An earlier recovery tail already exists. Review it before repairing another tail.")
            backup.write_bytes(raw[offset:])
            with path.open("r+b") as stream:
                stream.truncate(offset)
                stream.flush()
                os.fsync(stream.fileno())
            break
        if not isinstance(row, dict) or "record_id" not in row:
            raise RuntimeError(f"Invalid response schema in {path}")
        rows.append(row)
        offset += len(line)
    if repair and rows and raw and not raw.endswith(b"\n") and offset == len(raw):
        with path.open("ab") as stream:
            stream.write(b"\n")
            stream.flush()
            os.fsync(stream.fileno())
    if len({r["record_id"] for r in rows}) != len(rows):
        raise RuntimeError(f"Duplicate record IDs in {path}")
    return rows


class Journal:
    """Save every batch; publish an immutable data shard at each 1,000 rows."""

    def __init__(self, directory, phase, signature, checkpoint_every=1000, on_checkpoint=None):
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.phase = phase
        self.path = self.directory / f"{phase}.jsonl"
        self.interval = checkpoint_every
        self.on_checkpoint = on_checkpoint
        self.signature = signature
        manifest = self.directory / f"{phase}_manifest.json"
        expected = {"signature": signature, "checkpoint_every": checkpoint_every}
        if manifest.exists() and json.loads(manifest.read_text()) != expected:
            raise RuntimeError(f"{phase}: configuration or batch schedule changed. Existing results were left untouched.")
        if not manifest.exists():
            if self.path.exists() and self.path.stat().st_size:
                raise RuntimeError(f"{phase}: journal exists without its manifest.")
            atomic_json(manifest, expected)
        if not self.path.exists():
            recovered = []
            for checkpoint in sorted(self.directory.glob(f"{phase}_checkpoint_*.json")):
                metadata = json.loads(checkpoint.read_text())
                if metadata["signature"] != signature:
                    raise RuntimeError("Checkpoint signature differs from the run manifest.")
                shard = self.directory / Path(metadata["shard"]).name
                if file_hash(shard) != metadata["shard_sha256"]:
                    raise RuntimeError(f"Checkpoint checksum failed: {shard}")
                recovered.extend(read_journal(shard, repair=False))
            with self.path.open("w") as stream:
                for row in recovered:
                    stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
                stream.flush()
                os.fsync(stream.fileno())
        self.rows = read_journal(self.path)
        self.ids = {row["record_id"] for row in self.rows}
        self.by_id = {row["record_id"]: row for row in self.rows}
        # Recreate a checkpoint if a process ended after flushing its 1,000th row.
        for end in range(self.interval, len(self.rows) + 1, self.interval):
            if not (self.directory / f"{phase}_checkpoint_{end:06d}.json").exists():
                self.checkpoint(end)

    def append(self, records):
        with self.path.open("a") as stream:
            for row in records:
                if row["record_id"] in self.ids:
                    existing = self.by_id[row["record_id"]]
                    for field in ("token_ids", "raw_response", "canonical_action", "parser_letter", "p_action1_given_AB"):
                        if field in existing and field in row and existing[field] != row[field]:
                            raise RuntimeError("A regenerated record differs from its saved version. Stop rather than mixing a nonreproducible partial batch.")
                    continue
                stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
                self.rows.append(row)
                self.ids.add(row["record_id"])
                self.by_id[row["record_id"]] = row
                if len(self.rows) % self.interval == 0:
                    stream.flush()
                    os.fsync(stream.fileno())
                    self.checkpoint(len(self.rows))
            stream.flush()
            os.fsync(stream.fileno())
        atomic_json(self.directory / f"{self.phase}_progress.json", {
            "saved_records": len(self.rows), "signature": self.signature,
            "last_record_id": self.rows[-1]["record_id"] if self.rows else None,
        })

    def checkpoint(self, end):
        start = ((end - 1) // self.interval) * self.interval
        shard = self.directory / f"{self.phase}_records_{start + 1:06d}_{end:06d}.jsonl"
        payload = "".join(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n" for row in self.rows[start:end])
        if shard.exists() and shard.read_text() != payload:
            raise RuntimeError(f"Checkpoint shard differs from the response journal: {shard}")
        temporary = shard.with_suffix(".tmp")
        with temporary.open("w") as stream:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, shard)
        atomic_json(self.directory / f"{self.phase}_checkpoint_{end:06d}.json", {
            "saved_records": end, "signature": self.signature,
            "shard": shard.name, "shard_sha256": file_hash(shard),
            "resume": f"Run the same {self.phase} phase with the unchanged code, config, and batch size.",
        })
        if self.on_checkpoint:
            self.on_checkpoint(self.rows[:end])

    def finish(self, expected_count):
        if len(self.rows) != expected_count:
            raise RuntimeError(f"{self.phase}: expected {expected_count} records, found {len(self.rows)}.")
        if self.rows and len(self.rows) % self.interval:
            self.checkpoint(len(self.rows))
        atomic_json(self.directory / f"{self.phase}_complete.json", {
            "records": len(self.rows), "journal": self.path.name,
            "journal_sha256": file_hash(self.path), "signature": self.signature,
        })
