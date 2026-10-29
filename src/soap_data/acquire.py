from __future__ import annotations

import hashlib
import shutil
import urllib.request
import zipfile
from pathlib import Path

SOURCES = {
    "primock57": ("https://codeload.github.com/babylonhealth/primock57/zip/refs/heads/main", "primock57-main.zip"),
    "omi_test": ("https://huggingface.co/datasets/omi-health/medical-dialogue-to-soap-summary/resolve/9d5d625/test.json", "test.json"),
    "omi_validation": ("https://huggingface.co/datasets/omi-health/medical-dialogue-to-soap-summary/resolve/9d5d625/validation.json", "validation.json"),
}
ACI_SUBSETS = ("aci", "virtassist", "virtscribe")
ACI_SPLITS = ("train", "valid", "test1", "test2", "test3")


def _download(url: str, destination: Path) -> str:
    destination.parent.mkdir(parents=True, exist_ok=True)
    request = urllib.request.Request(url, headers={"User-Agent": "soap-data-pipeline/0.1"})
    temporary = destination.with_suffix(destination.suffix + ".part")
    digest = hashlib.sha256()
    try:
        with urllib.request.urlopen(request, timeout=60) as response, temporary.open("wb") as output:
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
    destination.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive) as zip_file:
        base = destination.resolve()
        for member in zip_file.infolist():
            target = (destination / member.filename).resolve()
            if base not in target.parents and target != base:
                raise ValueError(f"Unsafe path in archive: {member.filename}")
        zip_file.extractall(destination)


def acquire(raw_root: Path) -> dict:
    downloads = raw_root / "downloads"
    checksums = {}
    aci_archive_url = "https://figshare.com/ndownloader/files/41498793"
    aci_archive = downloads / "aci-bench-corpus.zip"
    try:
        checksums["aci_bench_figshare_archive"] = _download(aci_archive_url, aci_archive)
        _safe_extract(aci_archive, raw_root / "aci_bench")
        aci_source = {"method": "official_figshare_archive", "url": aci_archive_url}
    except Exception as figshare_error:
        aci_archive.unlink(missing_ok=True)
        # Figshare's official download endpoint may reject automated downloads; the paper-linked
        # Hugging Face mirror republishes the original 207 rows and all five official splits.
        mirror_files = {}
        for subset in ACI_SUBSETS:
            for split in ACI_SPLITS:
                relative = Path(subset) / f"{split}.parquet"
                url = f"https://huggingface.co/datasets/mkieffer/ACI-Bench/resolve/main/{subset}/{split}.parquet"
                mirror_files[str(relative)] = _download(url, raw_root / "aci_bench" / relative)
        checksums["aci_bench_huggingface_mirror"] = mirror_files
        aci_source = {"method": "huggingface_mirror_fallback", "dataset": "mkieffer/ACI-Bench", "revision": "main",
                      "figshare_error": str(figshare_error)}
    for key, (url, filename) in SOURCES.items():
        checksums[key] = _download(url, downloads / filename)
    _safe_extract(downloads / "primock57-main.zip", raw_root / "primock57")
    omi = raw_root / "omi_health"
    omi.mkdir(parents=True, exist_ok=True)
    shutil.copy2(downloads / "test.json", omi / "test.json")
    shutil.copy2(downloads / "validation.json", omi / "validation.json")
    manifest = {"sources": checksums, "aci_bench_source": aci_source, "download_directory": str(downloads)}
    from .io import write_json
    write_json(raw_root / "acquisition_manifest.json", manifest)
    return manifest
