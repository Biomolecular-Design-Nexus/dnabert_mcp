#!/usr/bin/env python3
"""Job management for long-running DNABERT tasks."""

import json
import os
import signal
import subprocess
import threading
import time
import uuid
from datetime import datetime
from enum import Enum
from pathlib import Path
from typing import Any, Dict, Optional

from loguru import logger

try:
    from common import (
        configured_output_roots,
        resolve_py36_interpreter,
        validate_job_id,
        validate_output_directory,
    )
except ImportError:  # pragma: no cover - package import fallback
    from ..common import (
        configured_output_roots,
        resolve_py36_interpreter,
        validate_job_id,
        validate_output_directory,
    )


class JobStatus(Enum):
    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"


TERMINAL_STATUSES = {
    JobStatus.COMPLETED.value,
    JobStatus.FAILED.value,
    JobStatus.CANCELLED.value,
}


class JobManager:
    """Manage asynchronous jobs with persisted process identity and safe paths."""

    def __init__(
        self,
        jobs_dir: Path = None,
        python_executable=None,
        output_roots=None,
        reconcile=True,
    ):
        configured_jobs_dir = os.environ.get("DNABERT_MCP_JOBS_DIR")
        if jobs_dir is None:
            jobs_dir = (
                Path(configured_jobs_dir)
                if configured_jobs_dir
                else Path(__file__).parent.parent.parent / "jobs"
            )
        self.jobs_dir = Path(jobs_dir).expanduser().resolve(strict=False)
        self.jobs_dir.mkdir(parents=True, exist_ok=True)
        self.python_executable = (
            Path(python_executable).expanduser().resolve(strict=False)
            if python_executable
            else None
        )
        self.output_roots = (
            [Path(root).expanduser().resolve(strict=False) for root in output_roots]
            if output_roots
            else configured_output_roots([self.jobs_dir])
        )
        self._running_jobs: Dict[str, subprocess.Popen] = {}
        self._metadata_lock = threading.RLock()
        if reconcile:
            self.reconcile_stale_jobs()

    def _resolve_interpreter(self):
        if self.python_executable is not None:
            candidate = self.python_executable
            if not candidate.is_file() or not os.access(str(candidate), os.X_OK):
                raise RuntimeError(f"Python interpreter not found: {candidate}")
            return candidate
        return resolve_py36_interpreter()

    def _job_dir(self, job_id):
        validate_job_id(job_id)
        job_dir = (self.jobs_dir / job_id).resolve(strict=False)
        try:
            job_dir.relative_to(self.jobs_dir)
        except ValueError as exc:
            raise ValueError(f"Invalid job_id path: {job_id}") from exc
        return job_dir

    def _build_command(self, script_path, args, output_dir):
        command = [
            str(self._resolve_interpreter()),
            str(Path(script_path).resolve()),
        ]
        for key, value in args.items():
            flag = "--" + key.replace("_", "-")
            if value is None:
                continue
            if isinstance(value, bool):
                command.append(flag if value else "--no-" + key.replace("_", "-"))
            elif isinstance(value, (list, tuple)):
                command.extend([flag, json.dumps(list(value))])
            else:
                command.extend([flag, str(value)])
        command.extend(["--output", str(output_dir)])
        return command

    def submit_job(
        self,
        script_path: str,
        args: Dict[str, Any],
        job_name: str = None,
        output_dir: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Submit a job after validating interpreter and output path."""
        script = Path(script_path).expanduser().resolve(strict=False)
        if not script.is_file():
            return {"status": "error", "error": f"Script not found: {script}"}

        job_id = uuid.uuid4().hex[:8]
        try:
            interpreter = self._resolve_interpreter()
            job_dir = self._job_dir(job_id)
            job_dir.mkdir(parents=True, exist_ok=False)
            if output_dir is None:
                resolved_output = job_dir / "output"
            else:
                resolved_output = validate_output_directory(
                    output_dir, self.output_roots, must_be_new=True
                )
            resolved_output.mkdir(parents=True, exist_ok=False)
        except (OSError, ValueError, RuntimeError) as exc:
            if "job_dir" in locals() and job_dir.is_dir() and not any(job_dir.iterdir()):
                job_dir.rmdir()
            return {"status": "error", "error": str(exc)}

        metadata = {
            "job_id": job_id,
            "job_name": job_name or f"job_{job_id}",
            "script": str(script),
            "interpreter": str(interpreter),
            "args": args,
            "output_dir": str(resolved_output),
            "status": JobStatus.PENDING.value,
            "pid": None,
            "pgid": None,
            "submitted_at": datetime.now().isoformat(),
            "started_at": None,
            "completed_at": None,
            "error": None,
        }
        self._save_metadata(job_id, metadata)
        self._start_job(job_id, script, args, job_dir, resolved_output)
        return {
            "status": "submitted",
            "job_id": job_id,
            "message": f"Job submitted. Use get_job_status('{job_id}') to check progress.",
        }

    def _start_job(self, job_id, script_path, args, job_dir, output_dir):
        def run_job():
            metadata = self._load_metadata(job_id)
            if metadata is None:
                return
            metadata["status"] = JobStatus.RUNNING.value
            metadata["started_at"] = datetime.now().isoformat()
            self._save_metadata(job_id, metadata)

            try:
                command = self._build_command(script_path, args, output_dir)
                logger.info(f"Starting job {job_id}: {' '.join(command)}")
                log_file = job_dir / "job.log"
                with log_file.open("w") as log:
                    process = subprocess.Popen(
                        command,
                        stdout=log,
                        stderr=subprocess.STDOUT,
                        cwd=str(Path(script_path).parent.parent),
                        start_new_session=True,
                    )
                    metadata["pid"] = process.pid
                    metadata["pgid"] = os.getpgid(process.pid)
                    self._save_metadata(job_id, metadata)
                    self._running_jobs[job_id] = process
                    process.wait()

                with self._metadata_lock:
                    latest = self._load_metadata(job_id)
                    if latest.get("status") != JobStatus.CANCELLED.value:
                        if process.returncode == 0:
                            latest["status"] = JobStatus.COMPLETED.value
                            logger.info(f"Job {job_id} completed successfully")
                        else:
                            latest["status"] = JobStatus.FAILED.value
                            latest["error"] = (
                                f"Process exited with code {process.returncode}"
                            )
                            logger.error(
                                f"Job {job_id} failed with return code "
                                f"{process.returncode}"
                            )
                        self._save_metadata(job_id, latest)
            except Exception as exc:
                with self._metadata_lock:
                    latest = self._load_metadata(job_id)
                    if latest.get("status") != JobStatus.CANCELLED.value:
                        latest["status"] = JobStatus.FAILED.value
                        latest["error"] = str(exc)
                        self._save_metadata(job_id, latest)
                logger.error(f"Job {job_id} failed: {exc}")
            finally:
                with self._metadata_lock:
                    latest = self._load_metadata(job_id)
                    latest["completed_at"] = datetime.now().isoformat()
                    self._save_metadata(job_id, latest)
                self._running_jobs.pop(job_id, None)

        thread = threading.Thread(target=run_job, daemon=True)
        thread.start()

    def reconcile_stale_jobs(self):
        """Terminate jobs left running by a previous server process."""
        for job_dir in self.jobs_dir.iterdir():
            if not job_dir.is_dir():
                continue
            try:
                validate_job_id(job_dir.name)
            except ValueError:
                continue
            metadata = self._load_metadata(job_dir.name)
            if not metadata or metadata.get("status") not in {
                JobStatus.PENDING.value,
                JobStatus.RUNNING.value,
            }:
                continue

            pid = metadata.get("pid")
            pgid = metadata.get("pgid")
            terminated = False
            if isinstance(pid, int) and isinstance(pgid, int) and pid != os.getpid():
                try:
                    process_group = os.getpgid(pid)
                    cmdline = Path(f"/proc/{pid}/cmdline").read_bytes().replace(
                        b"\0", b" "
                    ).decode("utf-8", "replace")
                except OSError:
                    pass
                else:
                    script_path = str(metadata.get("script", ""))
                    if process_group == pgid and script_path in cmdline:
                        os.killpg(pgid, signal.SIGTERM)
                        terminated = True
                        deadline = time.monotonic() + 3
                        while time.monotonic() < deadline:
                            try:
                                os.kill(pid, 0)
                            except ProcessLookupError:
                                break
                            time.sleep(0.05)
                        else:
                            os.killpg(pgid, signal.SIGKILL)

            metadata["status"] = JobStatus.FAILED.value
            metadata["completed_at"] = datetime.now().isoformat()
            if terminated:
                metadata["error"] = (
                    "Server restarted; stale job process was terminated"
                )
            else:
                metadata["error"] = (
                    "Server restarted; stale process was not running or "
                    "did not match the recorded script"
                )
            self._save_metadata(job_dir.name, metadata)

    def get_job_status(self, job_id: str) -> Dict[str, Any]:
        try:
            self._job_dir(job_id)
        except ValueError as exc:
            return {"status": "error", "error": str(exc)}
        metadata = self._load_metadata(job_id)
        if not metadata:
            return {"status": "error", "error": f"Job {job_id} not found"}
        result = {
            "job_id": job_id,
            "job_name": metadata.get("job_name"),
            "status": metadata["status"],
            "submitted_at": metadata.get("submitted_at"),
            "started_at": metadata.get("started_at"),
            "completed_at": metadata.get("completed_at"),
        }
        if metadata["status"] == JobStatus.FAILED.value:
            result["error"] = metadata.get("error")
        return result

    def get_job_result(self, job_id: str) -> Dict[str, Any]:
        try:
            job_dir = self._job_dir(job_id)
        except ValueError as exc:
            return {"status": "error", "error": str(exc)}
        metadata = self._load_metadata(job_id)
        if not metadata:
            return {"status": "error", "error": f"Job {job_id} not found"}
        if metadata["status"] != JobStatus.COMPLETED.value:
            return {
                "status": "error",
                "error": f"Job not completed. Current status: {metadata['status']}",
            }
        output_dir = Path(metadata.get("output_dir", job_dir / "output"))
        try:
            validate_output_directory(
                output_dir, self.output_roots, must_be_new=False
            )
        except ValueError as exc:
            return {"status": "error", "error": str(exc)}
        if not output_dir.is_dir():
            return {"status": "error", "error": "Output directory not found"}
        result_files = {}
        for file in output_dir.rglob("*"):
            if file.is_file():
                result_files[file.relative_to(output_dir).as_posix()] = str(file)
        return {
            "status": "success",
            "result": {
                "output_directory": str(output_dir),
                "files": result_files,
                "job_info": metadata,
            },
        }

    def get_job_log(self, job_id: str, tail: int = 50) -> Dict[str, Any]:
        try:
            job_dir = self._job_dir(job_id)
        except ValueError as exc:
            return {"status": "error", "error": str(exc)}
        log_file = job_dir / "job.log"
        if not log_file.exists():
            return {"status": "error", "error": f"Log not found for job {job_id}"}
        with log_file.open("r", encoding="utf-8", errors="replace") as handle:
            lines = handle.readlines()
        total_lines = len(lines)
        selected = lines[-tail:] if tail > 0 else lines
        return {
            "status": "success",
            "job_id": job_id,
            "log_lines": selected,
            "total_lines": total_lines,
        }

    def cancel_job(self, job_id: str) -> Dict[str, Any]:
        try:
            self._job_dir(job_id)
        except ValueError as exc:
            return {"status": "error", "error": str(exc)}
        metadata = self._load_metadata(job_id)
        if not metadata:
            return {"status": "error", "error": f"Job {job_id} not found"}
        if metadata["status"] in TERMINAL_STATUSES:
            return {
                "status": "error",
                "error": f"Job {job_id} is not running (status: {metadata['status']})",
            }
        process = self._running_jobs.get(job_id)
        if process is None:
            return {
                "status": "error",
                "error": f"Job {job_id} not found in running jobs",
            }

        with self._metadata_lock:
            latest = self._load_metadata(job_id)
            latest["status"] = JobStatus.CANCELLED.value
            latest["completed_at"] = datetime.now().isoformat()
            latest["error"] = "Job cancelled by user"
            self._save_metadata(job_id, latest)

        try:
            pgid = os.getpgid(process.pid)
            os.killpg(pgid, signal.SIGTERM)
            process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            os.killpg(pgid, signal.SIGKILL)
            process.wait(timeout=5)
        except ProcessLookupError:
            pass
        return {"status": "success", "message": f"Job {job_id} cancelled"}

    def list_jobs(self, status: Optional[str] = None) -> Dict[str, Any]:
        jobs = []
        for job_dir in self.jobs_dir.iterdir():
            if not job_dir.is_dir():
                continue
            try:
                validate_job_id(job_dir.name)
            except ValueError:
                continue
            metadata = self._load_metadata(job_dir.name)
            if not metadata:
                continue
            if status is None or metadata["status"] == status:
                jobs.append(
                    {
                        "job_id": metadata["job_id"],
                        "job_name": metadata.get("job_name"),
                        "status": metadata["status"],
                        "submitted_at": metadata.get("submitted_at"),
                        "script": metadata.get("script", "unknown"),
                    }
                )
        jobs.sort(key=lambda item: item.get("submitted_at", ""), reverse=True)
        return {"status": "success", "jobs": jobs, "total": len(jobs)}

    def _save_metadata(self, job_id: str, metadata: Dict):
        validate_job_id(job_id)
        meta_file = self._job_dir(job_id) / "metadata.json"
        meta_file.parent.mkdir(parents=True, exist_ok=True)
        temporary = meta_file.with_suffix(".tmp")
        with self._metadata_lock:
            temporary.write_text(json.dumps(metadata, indent=2))
            temporary.replace(meta_file)

    def _load_metadata(self, job_id: str) -> Optional[Dict]:
        try:
            meta_file = self._job_dir(job_id) / "metadata.json"
            if not meta_file.exists():
                return None
            with meta_file.open("r") as handle:
                return json.load(handle)
        except (OSError, ValueError, json.JSONDecodeError) as exc:
            logger.error(f"Failed to load metadata for job {job_id}: {exc}")
            return None


job_manager = JobManager()
