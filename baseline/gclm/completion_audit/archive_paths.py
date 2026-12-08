"""Resolve the release's placeholders against an explicitly supplied archive."""

from pathlib import Path


def pbs_job_id(value, server):
    return value.replace("<pbs-server>", server) if server else value


def archive_path(value, archive_root, server):
    value = pbs_job_id(value, server)
    if value.startswith("<scratch>/"):
        if archive_root is None:
            raise ValueError(f"Pass --archive-root to resolve {value}")
        return archive_root / value.removeprefix("<scratch>/")
    return Path(value)
