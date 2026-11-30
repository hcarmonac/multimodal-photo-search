import base64
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path

import numpy as np
import plotly.graph_objects as go
from PIL import Image, ImageOps
from umap import UMAP

import src.metadata  # noqa: F401  # Registra soporte HEIC en Pillow
from src.config import MAP_OUTPUT_PATH, MAP_THUMBNAIL_SIZE
from src.database import PhotoVectorStore


@dataclass(slots=True)
class GalleryPoint:
    path: Path
    filename: str
    x: float
    y: float
    group: str
    date_iso: str | None = None


def _encode_thumbnail_base64(image_path: Path) -> str:
    try:
        with Image.open(image_path) as img:
            thumb = ImageOps.exif_transpose(img).convert("RGB")
            thumb.thumbnail(MAP_THUMBNAIL_SIZE)
            buffer = BytesIO()
            thumb.save(buffer, format="JPEG", quality=75)
            encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
            return f"data:image/jpeg;base64,{encoded}"
    except OSError:
        return ""


def project_embeddings_2d(embeddings: list[list[float]]) -> np.ndarray:
    matrix = np.asarray(embeddings, dtype=np.float32)
    n_samples = matrix.shape[0]

    if n_samples < 2:
        raise ValueError("Se necesitan al menos 2 fotos indexadas para generar el mapa 2D.")

    if n_samples < 4:
        centered = matrix - matrix.mean(axis=0, keepdims=True)
        _, _, vt = np.linalg.svd(centered, full_matrices=False)
        return centered @ vt[:2].T

    n_neighbors = max(2, min(15, n_samples - 1))
    reducer = UMAP(
        n_components=2,
        n_neighbors=n_neighbors,
        min_dist=0.15,
        metric="cosine",
        init="random" if n_samples < 15 else "spectral",
        random_state=42,
        n_jobs=1,
        compatibility_layout=False,
    )
    return reducer.fit_transform(matrix)


def build_gallery_map(
    db: PhotoVectorStore,
    output_path: Path = MAP_OUTPUT_PATH,
    labels: list[str] | None = None,
    coords_2d: np.ndarray | None = None,
) -> Path:
    _, embeddings, metadatas = db.get_all_embeddings()
    if coords_2d is None:
        coords_2d = project_embeddings_2d(embeddings)

    points: list[GalleryPoint] = []
    for idx, (meta, (x, y)) in enumerate(zip(metadatas, coords_2d)):
        date_iso = str(meta["date_iso"]) if "date_iso" in meta else None
        if labels is not None:
            group = labels[idx]
        else:
            group = date_iso[:4] if date_iso else "Sin fecha"

        path = Path(str(meta["path"]))
        points.append(
            GalleryPoint(
                path=path,
                filename=str(meta.get("filename", path.name)),
                x=float(x),
                y=float(y),
                group=group,
                date_iso=date_iso,
            )
        )

    grouped: dict[str, list[GalleryPoint]] = {}
    for pt in points:
        grouped.setdefault(pt.group, []).append(pt)

    fig = go.Figure()
    for group_name in sorted(grouped.keys()):
        items = grouped[group_name]
        customdata = [
            [_encode_thumbnail_base64(p.path), p.filename, p.group, p.date_iso or ""]
            for p in items
        ]
        fig.add_trace(
            go.Scatter(
                x=[p.x for p in items],
                y=[p.y for p in items],
                mode="markers",
                name=f"{group_name} ({len(items)})",
                marker=dict(size=11, opacity=0.9, line=dict(width=1.2, color="#ffffff")),
                customdata=customdata,
                hoverinfo="none",
            )
        )

    axis_style = dict(
        showgrid=True,
        gridcolor="#e2e8f0",
        zeroline=True,
        zerolinecolor="#cbd5e1",
        showline=True,
        linecolor="#94a3b8",
        showticklabels=True,
    )

    fig.update_layout(
        title="Mapa Semántico de la Galería (Proyección UMAP 2D)",
        template="plotly_white",
        xaxis=dict(title="UMAP 1", **axis_style),
        yaxis=dict(title="UMAP 2", **axis_style),
        legend=dict(title="Categoría / Año"),
        margin=dict(l=50, r=20, t=60, b=50),
        dragmode="pan",
    )

    hover_script = """
    const gd = document.getElementById('{plot_id}');
    const tooltip = document.createElement('div');
    tooltip.style.cssText = [
        'position:fixed',
        'display:none',
        'pointer-events:none',
        'background:rgba(255,255,255,0.97)',
        'color:#0f172a',
        'padding:8px',
        'border:1px solid #cbd5e1',
        'border-radius:8px',
        'box-shadow:0 10px 25px rgba(15,23,42,0.15)',
        'z-index:9999',
        'font-family:system-ui,sans-serif',
        'font-size:12px',
        'max-width:170px',
        'text-align:center'
    ].join(';');
    document.body.appendChild(tooltip);

    gd.on('plotly_hover', function(data) {
        const pt = data.points[0];
        if (!pt || !pt.customdata) return;
        const [imgSrc, filename, groupName, dateStr] = pt.customdata;
        const imgHtml = imgSrc
            ? `<img src="${imgSrc}" style="width:120px;height:120px;object-fit:cover;border-radius:4px;display:block;margin:0 auto 6px;">`
            : '';
        const groupHtml = `<div style="color:#0284c7;font-size:11px;font-weight:500;margin-top:3px;">${groupName}</div>`;
        const dateHtml = dateStr
            ? `<div style="color:#64748b;font-size:11px;margin-top:2px;">${dateStr}</div>`
            : '';
        tooltip.innerHTML = `${imgHtml}<div style="font-weight:600;word-break:break-word;">${filename}</div>${groupHtml}${dateHtml}`;
        tooltip.style.display = 'block';
    });

    gd.on('plotly_unhover', function() {
        tooltip.style.display = 'none';
    });

    gd.addEventListener('mousemove', function(e) {
        if (tooltip.style.display === 'block') {
            tooltip.style.left = (e.clientX + 16) + 'px';
            tooltip.style.top = (e.clientY + 16) + 'px';
        }
    });
    """

    fig.write_html(
        str(output_path),
        include_plotlyjs="cdn",
        post_script=hover_script,
        config={"scrollZoom": True},
    )
    return output_path