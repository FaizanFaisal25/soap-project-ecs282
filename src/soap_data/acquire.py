from __future__ import annotations

import hashlib
import shutil
import tempfile
import urllib.request
import zipfile
from pathlib import Path

from .source_pins import (
    ACI_DATASET,
    ACI_REVISION,
    OMI_REVISION,
    PRIMOCK57_REVISION,
    SOURCE_REVISIONS,
)

SOURCES = {
    "primock57": (
        "https://codeload.github.com/babylonhealth/primock57/zip/cd2ac707ad03cb4d2531f4ec6b90c659bf4357c5",
        "primock57-cd2ac707ad03cb4d2531f4ec6b90c659bf4357c5.zip",
    ),
    "omi_test": (
        f"https://huggingface.co/datasets/omi-health/medical-dialogue-to-soap-summary/resolve/{OMI_REVISION}/test.json",
        "test.json",
    ),
    "omi_validation": (
        f"https://huggingface.co/datasets/omi-health/medical-dialogue-to-soap-summary/resolve/{OMI_REVISION}/validation.json",
        "validation.json",
    ),
}
ACI_SUBSETS = ("aci", "virtassist", "virtscribe")
ACI_SPLITS = ("train", "valid", "test1", "test2", "test3")


def _download(url: str, destination: Path) -> str:
    destination.parent.mkdir(parents=True, exist_ok=True)
    request = urllib.request.Request(url, headers={"User-Agent": "soap-data-pipeline/0.1"})
    temporary = destination.with_suffix(destination.suffix + ".part")
    digest = hashlib.sha256()
    try:
        with (
            urllib.request.urlopen(request, timeout=60) as response,
            temporary.open("wb") as output,
        ):
            while block := response.read(1024 * 1024):
                digest.update(block)
                output.write(block)
        if temporary.stat().st_size == 0:
            raise OSError(f"Dataset server returned an empty response for {url}")
        temporary.replace(destination)
    except Exception:
        temporary.unlink(missing_ok=True)
        raise
    return digest.hexdigest()


def _safe_extract(archive: Path, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="primock57-extract-", dir=destination.parent) as stage:
        staging = Path(stage)
        with zipfile.ZipFile(archive) as zip_file:
            base = staging.resolve()
            for member in zip_file.infolist():
                target = (staging / member.filename).resolve()
                if base not in target.parents and target != base:
                    raise ValueError(f"Unsafe path in archive: {member.filename}")
            zip_file.extractall(staging)
        if destination.exists():
            shutil.rmtree(destination)
        staging.rename(destination)


def acquire(raw_root: Path) -> dict:
    downloads = raw_root / "downloads"
    checksums: dict[str, object] = {}
    aci_urls = {}
    mirror_files = {}
    for subset in ACI_SUBSETS:
        for split in ACI_SPLITS:
            relative = Path(subset) / f"{split}.parquet"
            url = f"https://huggingface.co/datasets/{ACI_DATASET}/resolve/{ACI_REVISION}/{relative.as_posix()}"
            mirror_files[str(relative)] = _download(url, raw_root / "aci_bench" / relative)
            aci_urls[str(relative)] = url
    checksums["aci_bench_huggingface_mirror"] = mirror_files
    aci_source = {
        "method": "huggingface_mirror",
        "dataset": ACI_DATASET,
        "revision": ACI_REVISION,
        "urls": aci_urls,
    }
    for key, (url, filename) in SOURCES.items():
        checksums[key] = _download(url, downloads / filename)
    _safe_extract(downloads / f"primock57-{PRIMOCK57_REVISION}.zip", raw_root / "primock57")
    omi = raw_root / "omi_health"
    omi.mkdir(parents=True, exist_ok=True)
    shutil.copy2(downloads / "test.json", omi / "test.json")
    shutil.copy2(downloads / "validation.json", omi / "validation.json")
    manifest = {
        "manifest_version": 1,
        "sources": checksums,
        "source_revisions": dict(SOURCE_REVISIONS),
        "aci_bench_source": aci_source,
        "source_urls": {key: url for key, (url, _) in SOURCES.items()},
    }
    from .io import write_json

    write_json(raw_root / "acquisition_manifest.json", manifest)
    return manifest
