"""Selective rerender dependencies, artifact-bound review, and the M3 auto-QA loop."""

from __future__ import annotations

import json
import shutil
import time
import uuid
from pathlib import Path

from m3_pipeline.config import write_json
from m3_pipeline.dance_quality import approved, sha256, sample_video_frames, _verdict_dict

INCOMPLETE_STATUSES = {"planned", "running", "failed", "interrupted"}


def _flagged_indices(sections) -> list[int]:
    """Sections needing rerender: unapproved flagged renders plus incomplete ones."""
    flagged = []
    for section in sections:
        if section.get("status") in INCOMPLETE_STATUSES:
            flagged.append(section["index"])
        elif (section.get("status") == "completed"
              and section.get("quality", {}).get("status") == "flagged"
              and not approved(section)):
            flagged.append(section["index"])
    return flagged


def selected_sections(report, selected):
    if not isinstance(selected, list) or any(isinstance(i, bool) or not isinstance(i, int) for i in selected):
        raise ValueError("sections must be an array of integer section indices")
    entries = {s["index"]: s for s in report["sections"]}
    if set(selected) - entries.keys():
        raise ValueError("Unknown section index")
    if not selected:
        selected = [s["index"] for s in entries.values()
                    if s.get("status") != "completed"
                    or (s.get("quality", {}).get("status") == "flagged" and not approved(s))]
    chosen = set(selected)
    # Same-outfit chunks carry generated future-context poses. Regenerate the
    # downstream chunks of THAT outfit, not unrelated outfits.
    for s in entries.values():
        if s.get("kind") == "transition":
            if s["left_section"] in chosen or s["right_section"] in chosen:
                chosen.add(s["index"])
        elif any(entries[i].get("kind") != "transition" and entries[i]["outfit_index"] == s["outfit_index"] and i < s["index"] for i in chosen):
            chosen.add(s["index"])
        if s["index"] not in chosen and not Path(s.get("video_path", "")).is_file():
            chosen.add(s["index"])
    return chosen


def archive_section(work, index):
    work = Path(work).resolve()
    section = work / f"section-{index}"
    if not section.is_dir() or not section.resolve().is_relative_to(work):
        raise ValueError("Missing section directory")
    archive = section / "attempts" / (time.strftime("%Y%m%d-%H%M%S", time.gmtime()) + "-" + uuid.uuid4().hex[:8])
    archive.mkdir(parents=True)
    for file in section.iterdir():
        if file.name == "attempts":
            continue
        if file.is_dir():
            shutil.copytree(file, archive / file.name)
        else:
            shutil.copy2(file, archive / file.name)
    shutil.copy2(work / "report.json", archive / "job-report.json")
    return archive


def archive_job(work):
    work = Path(work)
    archive = work / "attempts" / (time.strftime("%Y%m%d-%H%M%S", time.gmtime()) + "-" + uuid.uuid4().hex[:8])
    archive.mkdir(parents=True)
    for name in ("report.json", "generated.mp4", "review.mp4", "review.html", "quality.json", "expanded-workflow-api.json", "resume-workflow-api.json"):
        if (work / name).is_file():
            shutil.copy2(work / name, archive / name)
    return archive


def approve_sections(report_path, indices, note):
    if not note.strip():
        raise ValueError("A review note is required to approve a section")
    report_path = Path(report_path)
    report = json.loads(report_path.read_text())
    if report["status"] in {"planned", "running"}:
        raise ValueError("Wait until the active job finishes before reviewing")
    entries = {s["index"]: s for s in report["sections"]}
    if not indices or set(indices) - entries.keys():
        raise ValueError("Select existing section indices to approve")
    for index in indices:
        section = entries[index]
        if section.get("status") != "completed":
            raise ValueError(f"Section {index} did not finish rendering")
        section["approval"] = {"accepted": True, "note": note, "sha256": sha256(section["video_path"]),
                               "reviewed_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    write_json(report_path, report)
    return report


class AutoRerenderController:
    """Closed-loop M3 auto-QA: rerender flagged sections until clean or capped."""

    def __init__(self, comfy_client, judge=None, max_rounds: int = 2):
        self.client = comfy_client
        self.judge = judge
        if isinstance(max_rounds, bool) or not isinstance(max_rounds, int) or max_rounds < 1:
            raise ValueError("max_rounds must be a positive integer")
        self.max_rounds = max_rounds

    def _apply_judge(self, report_path: Path) -> None:
        """Judge completed sections that have a preview but no M3 verdict yet."""
        if self.judge is None:
            return
        report = json.loads(report_path.read_text())
        changed = False
        for section in report["sections"]:
            quality = section.get("quality") or {}
            preview = section.get("review_video") or (
                Path(section["video_path"]).parent / "review.mp4"
                if section.get("video_path") else None
            )
            if (section.get("status") == "completed" and preview
                    and Path(preview).is_file() and "m3_verdict" not in quality):
                frames = sample_video_frames(preview, Path(preview).parent / "m3-frames", max_frames=6)
                verdict = self.judge.evaluate(frames, motion_report=quality.get("motion"))
                quality["m3_verdict"] = _verdict_dict(verdict)
                if verdict.recommend_rerender:
                    quality["status"] = "flagged"
                section["quality"] = quality
                changed = True
        if changed:
            write_json(report_path, report)

    def run(self, report_path, job_directory: str, base_seed: int = 100000, timeout: float = 21600) -> dict:
        report_path = Path(report_path)
        info = self.client.check()
        if "H3DanceResume" not in info:
            raise RuntimeError("Restart ComfyUI after updating the dance custom nodes")
        history: list[dict] = []
        rounds = 0
        while rounds < self.max_rounds:
            self._apply_judge(report_path)
            report = json.loads(report_path.read_text())
            flagged = _flagged_indices(report["sections"])
            if not flagged:
                break
            rounds += 1
            seed = base_seed + rounds
            graph = {"1": {"class_type": "H3DanceResume", "inputs": {
                "job_directory": job_directory,
                "sections": json.dumps(flagged),
                "seed": seed,
            }}}
            self.client.execute(graph, timeout=timeout)
            history.append({"round": rounds, "sections": flagged, "seed": seed})
        report = json.loads(report_path.read_text())
        report["auto_qa_history"] = history
        write_json(report_path, report)
        remaining = _flagged_indices(report["sections"])
        return {"rounds_executed": rounds, "remaining_flagged": remaining, "history": history}
