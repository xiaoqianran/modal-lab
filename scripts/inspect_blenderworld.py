"""Inspect Qwen/BlenderWorld remotely using a CPU-only Modal container."""
import collections
import json
from pathlib import Path

import modal

app = modal.App("blenderworld-dataset-inspection")
image = modal.Image.debian_slim(python_version="3.11").pip_install("huggingface_hub>=0.30")


@app.function(image=image, cpu=2, memory=2048, timeout=300)
def inspect():
    from huggingface_hub import HfApi, hf_hub_download

    repo = "Qwen/BlenderWorld"
    api = HfApi()
    info = api.dataset_info(repo, files_metadata=True)
    files = info.siblings or []
    print("REPO_FILES", len(files))
    print("TOTAL_BYTES", sum(f.size or 0 for f in files))
    print("TOP_LEVEL", json.dumps(collections.Counter(f.rfilename.split("/")[0] for f in files).most_common(25), ensure_ascii=False))
    print("EXTENSIONS", json.dumps(collections.Counter(Path(f.rfilename).suffix or "(none)" for f in files).most_common(), ensure_ascii=False))
    print("FIRST_FILES", json.dumps([{"path": f.rfilename, "bytes": f.size} for f in files[:25]], ensure_ascii=False))

    path = hf_hub_download(repo_id=repo, repo_type="dataset", filename="dataset.jsonl")
    with Path(path).open(encoding="utf-8") as lines:
        summarize = summarize_rows(json.loads(line) for line in lines if line.strip())
    for key, value in summarize.items():
        if key.startswith("RESOURCE_"):
            print(key, value["total"], "tasks_with_resources", value["tasks"])
        elif key == "TASKS":
            print(key, value)
        else:
            print(key, json.dumps(value, ensure_ascii=False, default=str))


def summarize_rows(rows):
    """Summarize a JSONL stream without retaining every task in memory."""
    fields = ("modality", "category", "subcategory")
    resources = ("reference_images", "reference_videos", "attachments", "supplemental_attachments")
    counts = {field: collections.Counter() for field in fields}
    totals = {field: {"total": 0, "tasks": 0} for field in resources}
    samples, first_fields, count = [], [], 0
    for row in rows:
        if count == 0:
            first_fields = list(row)
        count += 1
        metadata = row.get("metadata") or {}
        if not isinstance(metadata, dict):
            metadata = {}
        for field in fields:
            counts[field][str(row.get(field, metadata.get(field, "missing")))] += 1
        for field in resources:
            entries = row.get(field) or []
            totals[field]["total"] += len(entries)
            totals[field]["tasks"] += bool(entries)
        if len(samples) < 6:
            samples.append({
                "task_id": row.get("task_id"), "modality": row.get("modality"),
                "query": str(row.get("query", ""))[:350],
                "rubric_count": row.get("rubric_count"), "metadata": row.get("metadata"),
            })
    return {
        "TASKS": count, "FIELDS": first_fields,
        **{"COUNT_" + field.upper(): counts[field].most_common(30) for field in fields},
        **{"RESOURCE_" + field: totals[field] for field in resources},
        "SAMPLES": samples,
    }


@app.local_entrypoint()
def main():
    inspect.remote()
