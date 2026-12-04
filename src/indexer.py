import hashlib
from pathlib import Path

from PIL import Image, ImageOps

from src.config import BATCH_SIZE, THUMBNAIL_SIZE, VALID_EXTENSIONS
from src.database import PhotoVectorStore
from src.encoders import MultimodalEncoder
from src.metadata import IMAGE_READ_ERRORS, extract_photo_metadata


def _compute_sha256(file_path: Path) -> str:
    hasher = hashlib.sha256()
    with file_path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def _file_signature(file_path: Path) -> tuple[int, int]:
    stat = file_path.stat()
    return stat.st_size, stat.st_mtime_ns


def index_directory(
    directory: Path,
    db: PhotoVectorStore,
    encoder: MultimodalEncoder,
) -> int:
    stored = db.get_all_metadatas()

    # 1. Eliminar de la BD fotos borradas o movidas de su ruta original
    missing_ids = [
        photo_id
        for photo_id, meta in stored.items()
        if not Path(str(meta.get("path", ""))).is_file()
    ]
    if missing_ids:
        db.delete_photos(missing_ids)
        print(f"Registros obsoletos eliminados: {len(missing_ids)}")
        for photo_id in missing_ids:
            del stored[photo_id]

    # 2. Escanear fotos actuales en la carpeta
    candidate_files = [
        path
        for path in sorted(directory.rglob("*"))
        if path.is_file() and path.suffix.lower() in VALID_EXTENSIONS
    ]

    if not candidate_files:
        raise ValueError(f"No encontré fotos compatibles en {directory}")

    # 3. Filtrar las que ya están indexadas. Si la ruta, el tamaño y la fecha de
    #    modificación coinciden con lo guardado, se evita recalcular el SHA-256.
    id_by_path = {str(meta["path"]): photo_id for photo_id, meta in stored.items() if "path" in meta}
    seen_hashes: set[str] = set()
    pending_files: list[tuple[str, Path, tuple[int, int]]] = []
    refresh_ids: list[str] = []
    refresh_metadatas: list[dict[str, str | int]] = []
    outdated_ids: list[str] = []

    for path in candidate_files:
        try:
            resolved = str(path.resolve())
            signature = _file_signature(path)
            stored_id = id_by_path.get(resolved)
            if stored_id is not None:
                stored_meta = stored[stored_id]
                if (stored_meta.get("file_size"), stored_meta.get("mtime_ns")) == signature:
                    continue

            file_hash = _compute_sha256(path)
        except OSError as error:
            print(f"No se pudo leer {path}: {error}")
            continue

        if stored_id is not None and stored_id != file_hash:
            # El contenido del archivo cambió: el registro antiguo ya no es válido
            outdated_ids.append(stored_id)

        if file_hash in stored:
            if stored_id == file_hash:
                # Registro sin firma (o archivo tocado sin cambiar el contenido): se guarda la firma
                refresh_ids.append(file_hash)
                refresh_metadatas.append(
                    {**stored[file_hash], "file_size": signature[0], "mtime_ns": signature[1]}
                )
            continue
        if file_hash in seen_hashes:
            continue
        seen_hashes.add(file_hash)
        pending_files.append((file_hash, path, signature))

    if outdated_ids:
        db.delete_photos(outdated_ids)
    db.update_metadatas(refresh_ids, refresh_metadatas)

    if not pending_files:
        return 0

    total_new = len(pending_files)
    indexed_count = 0
    print(f"Indexando {total_new} fotos nuevas...")

    for start in range(0, total_new, BATCH_SIZE):
        batch = pending_files[start : start + BATCH_SIZE]
        batch_ids: list[str] = []
        batch_images: list[Image.Image] = []
        batch_metadatas: list[dict[str, str | int]] = []

        for file_hash, path, (file_size, mtime_ns) in batch:
            try:
                with Image.open(path) as img:
                    meta = extract_photo_metadata(img, path)
                    photo = ImageOps.exif_transpose(img).convert("RGB")
                    photo.thumbnail(THUMBNAIL_SIZE)
            except IMAGE_READ_ERRORS as error:
                print(f"No se pudo abrir {path}: {error}")
                continue

            batch_ids.append(file_hash)
            batch_images.append(photo)
            meta["file_size"] = file_size
            meta["mtime_ns"] = mtime_ns
            batch_metadatas.append(meta)

        if not batch_images:
            continue

        embeddings = encoder.encode_images(batch_images)
        db.add_photos(batch_ids, embeddings, batch_metadatas)
        indexed_count += len(batch_images)
        print(f"Progreso: {indexed_count}/{total_new}")

    return indexed_count