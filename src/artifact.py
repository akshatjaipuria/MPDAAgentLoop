from __future__ import annotations

import hashlib
import json
import logging
import os
import threading
from pathlib import Path
from typing import Any

try:
    from schemas import Artifact
except ImportError:
    from .schemas import Artifact

logger = logging.getLogger(__name__)

ARTIFACTS_DIR = Path(__file__).parent / "state" / "artifacts"
_lock = threading.Lock()


class ArtifactStore:
    """
    Content-addressable artifact storage backend.
    Maintains raw binary payloads (.bin) and associated metadata (.json) separately.
    Supports automatic deduplication of identical binary blobs and assigns incremental IDs ("1", "2", ...).
    """

    def __init__(self, storage_dir: Path = ARTIFACTS_DIR):
        self.storage_dir = storage_dir

    def _ensure_dir(self) -> None:
        self.storage_dir.mkdir(parents=True, exist_ok=True)

    def put(self, blob: bytes, *, content_type: str, source: str, descriptor: str) -> str:
        """
        Store a raw binary blob if it does not already exist.
        Deduplicates based on SHA-256 digest of the content.
        Returns the incremental artifact ID string (e.g., "1", "2").
        """
        blob_sha = hashlib.sha256(blob).hexdigest()

        with _lock:
            self._ensure_dir()

            # Check existing artifacts for content deduplication and find max ID
            max_id = 0
            for meta_file in self.storage_dir.glob("*.json"):
                try:
                    data = json.loads(meta_file.read_text(encoding="utf-8"))
                    if data.get("sha256") == blob_sha:
                        logger.debug("Artifact deduplicated based on SHA-256 match: %s", data["id"])
                        return str(data["id"])

                    # Track highest existing incremental ID
                    item_id = int(data["id"])
                    if item_id > max_id:
                        max_id = item_id
                except (json.JSONDecodeError, ValueError, KeyError, OSError) as e:
                    logger.warning("Corrupt or unparseable artifact metadata file: %s (%s)", meta_file, e)
                    continue

            # Assign next incremental ID
            next_id = str(max_id + 1)

            # Write binary payload
            bin_path = self.storage_dir / f"{next_id}.bin"
            bin_path.write_bytes(blob)

            # Write metadata payload
            meta_path = self.storage_dir / f"{next_id}.json"
            meta_data = {
                "id": next_id,
                "content_type": content_type,
                "size_bytes": len(blob),
                "source": source,
                "descriptor": descriptor,
                "sha256": blob_sha,
            }
            meta_path.write_text(json.dumps(meta_data, indent=2), encoding="utf-8")

            logger.info("Stored new artifact %s (%d bytes, %s)", next_id, len(blob), content_type)
            return next_id

    def get_bytes(self, artifact_id: str) -> bytes:
        """Retrieve the raw binary payload for a given artifact ID."""
        bin_path = self.storage_dir / f"{artifact_id}.bin"
        with _lock:
            if not bin_path.exists():
                raise FileNotFoundError(f"Artifact binary payload not found for ID: {artifact_id}")
            return bin_path.read_bytes()

    def get_meta(self, artifact_id: str) -> Artifact:
        """Retrieve and validate the Pyd. metadata schema for a given artifact ID."""
        meta_path = self.storage_dir / f"{artifact_id}.json"
        with _lock:
            if not meta_path.exists():
                raise FileNotFoundError(f"Artifact metadata not found for ID: {artifact_id}")
            try:
                content = meta_path.read_text(encoding="utf-8")
                return Artifact.model_validate_json(content)
            except Exception as e:
                raise RuntimeError(f"Failed to parse or validate artifact metadata for ID {artifact_id}") from e

    def exists(self, artifact_id: str) -> bool:
        """Verify whether an artifact exists in the storage backend."""
        meta_path = self.storage_dir / f"{artifact_id}.json"
        bin_path = self.storage_dir / f"{artifact_id}.bin"
        with _lock:
            return meta_path.exists() and bin_path.exists()

    def clear(self) -> None:
        """Purge all stored artifacts and metadata from the storage backend."""
        with _lock:
            if not self.storage_dir.exists():
                return
            for file_path in self.storage_dir.iterdir():
                try:
                    file_path.unlink()
                except OSError as e:
                    logger.warning("Failed to unlink artifact file %s (%s)", file_path, e)


# Singleton store instance
_store = ArtifactStore()

# Module-level proxy functions to support direct functional imports (e.g. artifacts.exists)
def put(blob: bytes, *, content_type: str, source: str, descriptor: str) -> str:
    return _store.put(blob, content_type=content_type, source=source, descriptor=descriptor)


def get_bytes(artifact_id: str) -> bytes:
    return _store.get_bytes(artifact_id)


def get_meta(artifact_id: str) -> Artifact:
    return _store.get_meta(artifact_id)


def exists(artifact_id: str) -> bool:
    return _store.exists(artifact_id)


def clear() -> None:
    return _store.clear()
