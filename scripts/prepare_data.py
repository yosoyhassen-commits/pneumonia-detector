"""Télécharge et organise le dataset Kaggle « chest-xray-Pneumonia ».

Prérequis : `pip install kaggle` et un fichier %USERPROFILE%\\.kaggle\\kaggle.json
(https://www.kaggle.com/account → Create New API Token).

Usage :
    python scripts/prepare_data.py
    python scripts/prepare_data.py --zip /chemin/chest-xray-pneumonia.zip
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

DATASET = "emlm1998/chestxraypneumonia"
CLASS_NAMES = ("NORMAL", "PNEUMONIA")


def download_kaggle_dataset(dest: Path) -> Path:
    try:
        import kaggle  # noqa: F401  — vérifie que le paquet est installé
    except ImportError as exc:
        raise RuntimeError(
            "Le paquet `kaggle` est introuvable. Installez-le avec `pip install kaggle` "
            "et configurez %USERPROFILE%\\.kaggle\\kaggle.json."
        ) from exc
    subprocess.run(
        [sys.executable, "-m", "kaggle", "datasets", "download", "-d", DATASET, "-p", str(dest), "--force"],
        check=True,
    )
    zips = sorted(dest.glob("*.zip"))
    if not zips:
        raise RuntimeError("Aucun fichier .zip téléchargé")
    return zips[-1]


def extract_and_organize(zip_path: Path, target: Path, keep_zip: bool = False) -> None:
    extracted = target / "_extracted"
    with zipfile.ZipFile(zip_path) as zf:
        zf.extractall(extracted)

    # Le zip contient directement chest_xray/train/val/test/{NORMAL,PNEUMONIA}
    candidates = [extracted, *[p for p in extracted.iterdir() if p.is_dir()]]
    found = False
    for candidate in candidates:
        if all(
            (candidate / split / cls).is_dir()
            for split in ("train", "val", "test")
            for cls in CLASS_NAMES
        ):
            shutil.copytree(candidate, target / "chest_xray", dirs_exist_ok=True)
            found = True
            break
    if not found:
        flat = target / "chest_xray"
        for cls in CLASS_NAMES:
            (flat / cls).mkdir(parents=True, exist_ok=True)
        for image in extracted.rglob("*"):
            if image.is_file() and image.suffix.lower() in {".jpeg", ".jpg", ".png"}:
                for cls in CLASS_NAMES:
                    if cls in image.parent.name.upper():
                        shutil.copy2(image, flat / cls / image.name)
                        break
    shutil.rmtree(extracted, ignore_errors=True)

    count = sum(
        1
        for p in (target / "chest_xray").rglob("*")
        if p.is_file() and p.suffix.lower() in {".jpeg", ".jpg", ".png"}
    )
    print(f"Dataset prêt : {target / 'chest_xray'} ({count} images)")
    if not keep_zip:
        zip_path.unlink(missing_ok=True)
        print(f"Archive supprimée pour économiser ~1,2 Go : {zip_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Préparation du dataset Kaggle pneumonie")
    parser.add_argument("--output", type=Path, default=Path("data"))
    parser.add_argument("--zip", type=Path, default=None, help="Utiliser un zip déjà téléchargé")
    parser.add_argument("--keep-zip", action="store_true", help="Conserver l'archive après extraction")
    args = parser.parse_args()

    args.output.mkdir(parents=True, exist_ok=True)
    downloaded = args.zip is None
    zip_path = args.zip or download_kaggle_dataset(args.output)
    extract_and_organize(zip_path, args.output, keep_zip=args.keep_zip or not downloaded)


if __name__ == "__main__":
    main()
