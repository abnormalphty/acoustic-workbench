"""Single-worker queue with process-level cancellation for Gmsh and sparse LU."""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
import json
import logging
import multiprocessing as mp
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
from threading import Event, RLock
from uuid import uuid4

from .tasks import worker

_TERMINAL = {"completed", "failed", "cancelled"}
_RETAIN = 14
_QUEUE_LIMIT = 8


@dataclass
class Job:
    id: str
    directory: Path
    kind: str
    status: str = "queued"
    progress: float = 0.0
    message: str = "排队中"
    error: str | None = None
    cancel: Event = field(default_factory=Event)


class Jobs:
    def __init__(self):
        self._temp = TemporaryDirectory(prefix="acoustic-workbench-")
        self._lock = RLock()
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="acoustic-job")
        self._context = mp.get_context("spawn")
        self._jobs = {}

    def submit(self, kind, config, frequency):
        with self._lock:
            if sum(job.status not in _TERMINAL for job in self._jobs.values()) >= _QUEUE_LIMIT:
                raise OverflowError("任务队列已满，请等待或取消已有任务。")
            while len(self._jobs) >= _RETAIN:
                old = next(job for job in self._jobs.values() if job.status in _TERMINAL)
                del self._jobs[old.id]
                shutil.rmtree(old.directory, ignore_errors=True)
            job_id = uuid4().hex
            directory = Path(self._temp.name) / job_id
            directory.mkdir()
            job = self._jobs[job_id] = Job(job_id, directory, kind)
            self._executor.submit(self._execute, job, config, frequency)
            return self.get(job_id)

    def get(self, job_id):
        with self._lock:
            job = self._jobs[job_id]
            result = None
            if job.status == "completed":
                result = json.loads((job.directory / "result.json").read_text(encoding="utf-8"))
            return {
                "id": job.id, "kind": job.kind, "status": job.status, "progress": job.progress,
                "message": job.message, "result": result, "error": job.error,
            }

    def cancel(self, job_id):
        with self._lock:
            job = self._jobs[job_id]
            if job.status not in _TERMINAL:
                job.cancel.set()
                if job.status == "queued":
                    self._end(job, "cancelled")
                else:
                    job.message = "正在停止计算进程"
            return self.get(job_id)

    def file(self, job_id, name):
        with self._lock:
            job = self._jobs[job_id]
            if job.status != "completed":
                raise FileNotFoundError(name)
            path = job.directory / name
            if not path.is_file():
                raise FileNotFoundError(name)
            return path

    def close(self):
        with self._lock:
            for job in self._jobs.values():
                if job.status not in _TERMINAL:
                    job.cancel.set()
        self._executor.shutdown(wait=True)
        self._temp.cleanup()

    def _end(self, job, status, error=None):
        with self._lock:
            job.status, job.error = status, error
            job.message = {"completed": "计算完成", "failed": "计算失败", "cancelled": "已取消"}[status]
            if status == "completed":
                job.progress = 1.0
            else:
                for path in job.directory.iterdir():
                    path.unlink(missing_ok=True)

    @staticmethod
    def _terminate(process):
        if process.is_alive():
            process.terminate()
            process.join(timeout=1.5)
            if process.is_alive():
                process.kill()
                process.join()

    def _execute(self, job, config, frequency):
        with self._lock:
            if job.cancel.is_set():
                # A cancelled queued job may have been evicted by a later submission.
                if job.status != "cancelled":
                    self._end(job, "cancelled")
                return
            job.status, job.message = "running", "启动计算进程"
        read, write = self._context.Pipe(duplex=False)
        process = self._context.Process(
            target=worker,
            args=(job.directory, job.kind, config, frequency, write),
            daemon=True,
        )
        status, error = "failed", None
        started = False
        try:
            process.start()
            started = True
            write.close()
            while True:
                if job.cancel.is_set():
                    status = "cancelled"
                    break
                if not read.poll(0.08):
                    if not process.is_alive():
                        break
                    continue
                try:
                    message = read.recv()
                except EOFError:
                    break
                if message[0] == "progress":
                    with self._lock:
                        if not job.cancel.is_set():
                            job.progress, job.message = message[1:]
                elif message[0] == "completed":
                    status = "completed"
                    break
                else:
                    error = message[1]
                    break
            if status == "failed" and not error:
                process.join(timeout=0.25)
                error = f"计算进程异常退出（状态 {process.exitcode}），请检查网格规模和可用内存。"
        except Exception as exc:
            logging.exception("Failed to supervise acoustic study")
            error = str(exc)
        finally:
            if started:
                if status != "cancelled":
                    process.join(timeout=0.5)
                self._terminate(process)
                process.close()
            read.close()
            write.close()
            with self._lock:
                if job.cancel.is_set():
                    status, error = "cancelled", None
                self._end(job, status, error)
