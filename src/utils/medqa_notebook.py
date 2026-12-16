"""MedQA notebook transfers and subprocess execution; no credentials are persisted."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import subprocess
import tarfile
import tempfile
import time
import urllib.request
import zipfile

QAGNN_URL = "https://nlp.stanford.edu/projects/myasu/QAGNN/data_preprocessed_biomed.zip"
DRIVE_SCOPE = "https://www.googleapis.com/auth/drive"


def gpu_profile(gpu_names):
    """Conservative starting points, not measured maximum batch sizes."""
    l4 = len(gpu_names) == 1 and re.search(r"\bL4\b", gpu_names[0], re.IGNORECASE) is not None
    return {
        "name": "l4" if l4 else "standard",
        "batch_size": 2 if l4 else 1, "grad_steps": 2 if l4 else 4,
        "eval_batch_size": 2 if l4 else 1, "embedding_batch_size": 16 if l4 else 8,
        "attn_implementation": "sdpa" if l4 else "auto", "tf32": l4,
    }


def checksum(path, algorithm="sha256"):
    value = hashlib.new(algorithm)
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            value.update(chunk)
    return value.hexdigest()


def safe_relative(name):
    path = PurePosixPath(name)
    if not name or path.is_absolute() or ".." in path.parts or "\\" in name or ":" in name:
        raise ValueError(f"Unsafe archive path: {name}")
    return Path(*path.parts)


def atomic_json(value, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as handle:
        temporary = Path(handle.name)
        try:
            json.dump(value, handle, sort_keys=True, indent=2)
            handle.flush()
            os.fsync(handle.fileno())
            os.replace(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)


def find_remote(service, name, parent):
    escaped = name.replace("\\", "\\\\").replace("'", "\\'")
    if not re.fullmatch(r"[A-Za-z0-9_-]+", parent):
        raise ValueError("Use a Drive folder ID, not a URL.")
    response = service.files().list(
        q=f"name = '{escaped}' and '{parent}' in parents and trashed = false",
        fields="files(id,name,mimeType,md5Checksum,size),nextPageToken", pageSize=2,
        supportsAllDrives=True, includeItemsFromAllDrives=True,
    ).execute()
    matches = response.get("files", [])
    if len(matches) > 1 or response.get("nextPageToken"):
        raise ValueError(f"Duplicate Drive entries named {name}; resolve duplicates first.")
    return matches[0] if matches else None


def ensure_folder(service, name, parent):
    existing = find_remote(service, name, parent)
    if existing:
        if existing["mimeType"] != "application/vnd.google-apps.folder":
            raise ValueError(f"Drive entry {name} is not a folder.")
        return existing["id"]
    return service.files().create(
        body={"name": name, "parents": [parent], "mimeType": "application/vnd.google-apps.folder"},
        fields="id", supportsAllDrives=True,
    ).execute()["id"]


def resolve_folder(service, name, folder_id=None):
    if folder_id is None:
        existing = find_remote(service, name, "root")
        if existing is None:
            raise FileNotFoundError(f"Create/share the existing Drive root folder '{name}' first.")
        folder_id = existing["id"]
    seen = set()
    while folder_id not in seen:
        if not re.fullmatch(r"[A-Za-z0-9_-]+", folder_id):
            raise ValueError("Use a Drive folder or shortcut ID, not a URL.")
        seen.add(folder_id)
        info = service.files().get(
            fileId=folder_id, supportsAllDrives=True,
            fields="id,name,mimeType,trashed,capabilities(canAddChildren),shortcutDetails(targetId)",
        ).execute()
        if info.get("trashed"):
            raise ValueError(f"Drive root '{name}' is trashed.")
        if info["mimeType"] == "application/vnd.google-apps.shortcut":
            folder_id = info.get("shortcutDetails", {}).get("targetId")
            if not folder_id:
                raise ValueError(f"Drive shortcut '{name}' has no accessible target.")
            continue
        if (info["name"] != name or info["mimeType"] != "application/vnd.google-apps.folder"
                or not info.get("capabilities", {}).get("canAddChildren")):
            raise ValueError(f"Expected an existing writable Drive folder named '{name}'.")
        return info["id"]
    raise ValueError(f"Drive shortcut cycle resolving '{name}'.")


def connect_drive(get_secret):
    from google.auth.exceptions import RefreshError
    from google.auth.transport.requests import Request
    from google.oauth2.credentials import Credentials
    from googleapiclient.discovery import build

    credentials = Credentials(
        token=None, token_uri="https://oauth2.googleapis.com/token",
        client_id=get_secret("GDRIVE_CLIENT_ID"), client_secret=get_secret("GDRIVE_CLIENT_SECRET"),
        refresh_token=get_secret("GDRIVE_REFRESH_TOKEN"), scopes=[DRIVE_SCOPE],
    )
    try:
        credentials.refresh(Request())
    except RefreshError:
        raise RuntimeError(
            "Drive OAuth refresh failed. Renew full-Drive offline consent using the matching "
            "desktop client and refresh token; old drive.file-only consent is insufficient."
        ) from None
    if credentials.granted_scopes is not None and DRIVE_SCOPE not in credentials.granted_scopes:
        raise RuntimeError("Full Drive scope was not granted.")
    return build("drive", "v3", credentials=credentials, cache_discovery=False)


class DriveFolder:
    def __init__(self, service, folder_id):
        self.service, self.folder_id = service, folder_id

    def download(self, name, destination):
        from googleapiclient.http import MediaIoBaseDownload

        destination = Path(destination)
        remote = find_remote(self.service, name, self.folder_id)
        if remote is None:
            return False
        if not remote.get("md5Checksum") or "size" not in remote:
            raise ValueError(f"Drive entry is not a checksummed binary file: {name}")
        destination.parent.mkdir(parents=True, exist_ok=True)
        if destination.is_symlink():
            raise ValueError("Refusing a symlink download destination.")
        if destination.exists():
            if (destination.stat().st_size != int(remote["size"])
                    or checksum(destination, "md5") != remote["md5Checksum"]):
                raise ValueError(f"Local and Drive {name} differ; choose a fresh run/cache.")
            return True
        if shutil.disk_usage(destination.parent).free < int(remote["size"]) + 2**30:
            raise OSError("Insufficient disk space for Drive download plus a 1 GiB reserve.")
        with tempfile.NamedTemporaryFile(dir=destination.parent, delete=False) as handle:
            temporary = Path(handle.name)
            try:
                request = self.service.files().get_media(fileId=remote["id"], supportsAllDrives=True)
                downloader = MediaIoBaseDownload(handle, request, chunksize=8 * 1024 * 1024)
                done = False
                while not done:
                    _, done = downloader.next_chunk(num_retries=5)
                handle.flush()
                os.fsync(handle.fileno())
                if (temporary.stat().st_size != int(remote["size"])
                        or checksum(temporary, "md5") != remote["md5Checksum"]):
                    raise OSError(f"Drive download checksum/size mismatch: {name}")
                os.replace(temporary, destination)
            finally:
                temporary.unlink(missing_ok=True)
        print(f"Drive downloaded and verified: {name}", flush=True)
        return True

    def upload(self, path):
        from googleapiclient.http import MediaFileUpload

        path = Path(path)
        if path.is_symlink() or not path.is_file():
            raise ValueError("Only regular artifact files may be uploaded.")
        # Training replaces checkpoints atomically; upload an immutable copy of the opened version.
        with tempfile.TemporaryDirectory(prefix=".drive-transfer-", dir=path.parent) as directory:
            snapshot = Path(directory) / path.name
            with path.open("rb") as source, snapshot.open("wb") as dest:
                before = os.fstat(source.fileno())
                shutil.copyfileobj(source, dest)
                after = os.fstat(source.fileno())
            if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
                raise OSError(f"Artifact changed in-place during backup: {path.name}")
            digest = checksum(snapshot, "md5")
            existing = find_remote(self.service, path.name, self.folder_id)
            if existing is not None and existing.get("md5Checksum") == digest:
                return
            media = MediaFileUpload(str(snapshot), chunksize=8 * 1024 * 1024, resumable=True)
            if existing is None:
                request = self.service.files().create(
                    body={"name": path.name, "parents": [self.folder_id]}, media_body=media,
                    fields="id", supportsAllDrives=True,
                )
            else:
                request = self.service.files().update(
                    fileId=existing["id"], media_body=media, fields="id", supportsAllDrives=True,
                )
            response = None
            while response is None:
                _, response = request.next_chunk(num_retries=5)
            remote = self.service.files().get(
                fileId=response["id"], fields="size,md5Checksum,parents", supportsAllDrives=True,
            ).execute()
            if (remote.get("md5Checksum") != digest or int(remote["size"]) != snapshot.stat().st_size
                    or self.folder_id not in remote["parents"]):
                raise OSError(f"Drive upload verification failed: {path.name}; local files retained.")
        print(f"Drive uploaded and verified: {path.name}", flush=True)


def obtain_raw(archive, destination, local_archive=None, drive=None):
    archive, destination = Path(archive), Path(destination)
    archive.parent.mkdir(parents=True, exist_ok=True)
    if local_archive is not None and not archive.exists():
        shutil.copyfile(local_archive, archive)
    if not archive.exists() and not (drive and drive.download(archive.name, archive)):
        temporary = archive.with_suffix(".part")
        try:
            with urllib.request.urlopen(QAGNN_URL, timeout=60) as response, temporary.open("wb") as handle:
                shutil.copyfileobj(response, handle)
            if not zipfile.is_zipfile(temporary):
                raise ValueError("Official download is not a ZIP file.")
            os.replace(temporary, archive)
        finally:
            temporary.unlink(missing_ok=True)
    with zipfile.ZipFile(archive) as bundle:
        for item in bundle.infolist():
            safe_relative(item.filename)
            if (item.external_attr >> 16) & 0o170000 == 0o120000:
                raise ValueError("Raw archive contains a symbolic link.")
        if destination.is_symlink() or (destination.exists() and any(destination.iterdir())):
            raise ValueError("Raw archive extraction requires a fresh, empty destination.")
        destination.mkdir(parents=True, exist_ok=True)
        required = sum(item.file_size for item in bundle.infolist())
        if shutil.disk_usage(destination).free < required + 2**30:
            raise OSError("Insufficient disk space to extract MedQA-USMLE archive.")
        bundle.extractall(destination)
    if drive:
        drive.upload(archive)
    return destination


def write_snapshot(prepared, archive):
    from src.dataset.preprocess.medqa_usmle import validate_prepared

    prepared, archive = Path(prepared), Path(archive)
    metadata = validate_prepared(prepared)
    archive.parent.mkdir(parents=True, exist_ok=True)
    required = sum((prepared / name).stat().st_size for name in metadata["files"])
    if shutil.disk_usage(archive.parent).free < int(required * 1.01) + 2**30:
        raise OSError("Insufficient disk space for a snapshot plus a 1 GiB reserve.")
    temporary = archive.with_suffix(".tmp")
    try:
        with tarfile.open(temporary, "w:gz", compresslevel=1) as bundle:
            for name in ["prepared.json", *sorted(metadata["files"])]:
                bundle.add(prepared / name, arcname=name, recursive=False)
        os.replace(temporary, archive)
    finally:
        temporary.unlink(missing_ok=True)


def restore_snapshot(archive, prepared):
    prepared = Path(prepared)
    if prepared.is_symlink() or (prepared.exists() and any(prepared.iterdir())):
        raise ValueError("Snapshot restore requires an empty destination.")
    prepared.mkdir(parents=True, exist_ok=True)
    with tarfile.open(archive, "r:gz") as bundle:
        members = bundle.getmembers()
        names = set()
        for member in members:
            relative = safe_relative(member.name)
            if not member.isfile() or relative.as_posix() in names:
                raise ValueError("Snapshot must contain unique regular files only.")
            names.add(relative.as_posix())
        if shutil.disk_usage(prepared).free < sum(m.size for m in members) + 2**30:
            raise OSError("Insufficient disk space to restore MedQA snapshot.")
        for member in members:
            target = prepared / safe_relative(member.name)
            target.parent.mkdir(parents=True, exist_ok=True)
            with bundle.extractfile(member) as source, target.open("wb") as dest:
                shutil.copyfileobj(source, dest)
    from src.dataset.preprocess.medqa_usmle import validate_prepared
    return validate_prepared(prepared)


def initialize_run(output, settings, drive=None, resume=True, legacy_checkpoint_names=None):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    legacy_checkpoint_names = legacy_checkpoint_names or {}
    checkpoint_names = settings["checkpoint_names"]
    remote_names = set(checkpoint_names.values()) | set(legacy_checkpoint_names.values())
    has_checkpoints = any(output.glob("*.pth")) or any(output.glob("*.pt"))
    manifest = output / "run.json"
    if drive and resume:
        drive.download("run.json", manifest)
    if drive and not resume and any(
        find_remote(drive.service, name, drive.folder_id) for name in remote_names
    ):
        raise ValueError("Remote checkpoints require RESUME=True or a new run name.")
    if manifest.exists():
        saved = json.loads(manifest.read_text())
        renamed_only = (
            bool(legacy_checkpoint_names)
            and saved.get("checkpoint_names") == legacy_checkpoint_names
            and {**saved, "checkpoint_names": checkpoint_names} == settings
        )
        if saved != settings and not renamed_only:
            raise ValueError("Run settings/data changed; choose a new RUN_OWNER or restore original settings.")
        if not resume and has_checkpoints:
            raise ValueError("Existing checkpoints require RESUME=True or a new run name.")
    else:
        if has_checkpoints:
            raise ValueError("Existing checkpoints are missing run.json.")
        if drive:
            for name in remote_names:
                if find_remote(drive.service, name, drive.folder_id):
                    raise ValueError("Remote checkpoints exist; restore their run.json before continuing.")
    for suffix, old_name in legacy_checkpoint_names.items():
        old_path, new_path = output / old_name, output / checkpoint_names[suffix]
        if old_path != new_path and old_path.exists():
            if new_path.exists():
                raise ValueError(f"Both legacy and renamed checkpoints exist: {old_name}, {new_path.name}. Resolve them first.")
            os.replace(old_path, new_path)
            print(f"Renamed legacy checkpoint: {old_name} -> {new_path.name}", flush=True)
    if drive and resume:
        for suffix, name in checkpoint_names.items():
            if not drive.download(name, output / name) and suffix in legacy_checkpoint_names:
                drive.download(legacy_checkpoint_names[suffix], output / name)
    atomic_json(settings, manifest)
    if drive:
        drive.upload(manifest)


def run_training(command, output, drive=None, interval=120):
    if interval <= 0:
        raise ValueError("Drive sync interval must be positive.")
    output = Path(output)
    synced = {}

    def sync(final=False):
        if drive:
            for pattern in ("*.pt", "*.pth", "*.csv", "*.metrics.json"):
                for path in sorted(output.glob(pattern)):
                    stamp = (path.stat().st_mtime_ns, path.stat().st_size)
                    if synced.get(path.name) != stamp:
                        try:
                            drive.upload(path)
                            synced[path.name] = stamp
                        except Exception as exc:
                            kind = "Final Drive sync" if final else "Drive sync"
                            print(f"WARNING: {kind} failed for {path.name}: {exc}", flush=True)

    log = output / "training.log"
    with log.open("a") as writer, log.open() as reader:
        reader.seek(0, os.SEEK_END)
        process = subprocess.Popen(command, stdout=writer, stderr=subprocess.STDOUT)
        last_sync = time.monotonic()
        try:
            while process.poll() is None:
                print(reader.read(), end="", flush=True)
                if time.monotonic() - last_sync >= interval:
                    sync(final=False)
                    last_sync = time.monotonic()
                time.sleep(1)
            print(reader.read(), end="", flush=True)
            sync(final=True)
            if process.returncode != 0:
                raise RuntimeError(f"train.py exited with code {process.returncode}; inspect {log}.")
        finally:
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()
