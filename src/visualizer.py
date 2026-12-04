import base64
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
from typing import Sequence

import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from PIL import Image, ImageOps
from umap import UMAP

from src.metadata import IMAGE_READ_ERRORS  # Importarlo también registra el soporte HEIC en Pillow
from src.clustering import NOISE_LABEL, find_clusters, name_clusters
from src.config import MAP_OUTPUT_PATH, MAP_THUMBNAIL_SIZE
from src.database import PhotoVectorStore, SearchResult
from src.encoders import MultimodalEncoder

NO_GROUP_LABELS = {NOISE_LABEL, "Sin fecha"}
NO_GROUP_COLOR = "#94a3b8"


@dataclass(slots=True)
class GalleryPoint:
    path: Path
    filename: str
    x: float
    y: float
    group: str
    date_iso: str | None = None
    rank_info: str = ""
    thumbnail: str = ""


def _encode_thumbnail_base64(image_path: Path) -> str:
    try:
        with Image.open(image_path) as img:
            thumb = ImageOps.exif_transpose(img).convert("RGB")
            thumb.thumbnail(MAP_THUMBNAIL_SIZE)
            buffer = BytesIO()
            thumb.save(buffer, format="JPEG", quality=75)
            encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
            return f"data:image/jpeg;base64,{encoded}"
    except IMAGE_READ_ERRORS:
        return ""


def project_embeddings_2d(
    embeddings: list[list[float]],
    query_embedding: np.ndarray | list[float] | None = None,
) -> tuple[np.ndarray, tuple[float, float] | None]:
    matrix = np.asarray(embeddings, dtype=np.float32)
    n_samples = matrix.shape[0]

    if n_samples < 2:
        raise ValueError("Se necesitan al menos 2 fotos indexadas para generar el mapa 2D.")

    if n_samples < 4:
        mean_vec = matrix.mean(axis=0, keepdims=True)
        centered = matrix - mean_vec
        _, _, vt = np.linalg.svd(centered, full_matrices=False)
        coords = centered @ vt[:2].T
        query_coord = None
        if query_embedding is not None:
            q_vec = np.asarray(query_embedding, dtype=np.float32).reshape(1, -1)
            q_2d = ((q_vec - mean_vec) @ vt[:2].T)[0]
            query_coord = (float(q_2d[0]), float(q_2d[1]))
        return coords, query_coord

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
    coords = reducer.fit_transform(matrix)

    query_coord = None
    if query_embedding is not None:
        q_vec = np.asarray(query_embedding, dtype=np.float32).reshape(1, -1)
        q_2d = reducer.transform(q_vec)[0]
        query_coord = (float(q_2d[0]), float(q_2d[1]))

    return coords, query_coord


def build_gallery_map(
    db: PhotoVectorStore,
    output_path: Path = MAP_OUTPUT_PATH,
    cluster_encoder: MultimodalEncoder | None = None,
    query_text: str | None = None,
    query_embedding: np.ndarray | list[float] | None = None,
    top_results: Sequence[SearchResult] | None = None,
    has_temporal_filter: bool = False,
) -> Path:
    _, embeddings, metadatas = db.get_all_embeddings()
    coords_2d, query_coord = project_embeddings_2d(embeddings, query_embedding=query_embedding)

    # Si se pasa un encoder, los puntos se agrupan por clúster en lugar de por año
    labels = None
    if cluster_encoder is not None:
        labels = name_clusters(find_clusters(coords_2d), embeddings, cluster_encoder)

    top_lookup: dict[Path, tuple[int, str]] = {}
    if top_results:
        for rank, item in enumerate(top_results, start=1):
            item_path = item.path.resolve()
            if has_temporal_filter:
                info = (
                    f"Top #{rank} · score {item.final_score:.3f} "
                    f"(sem {item.similarity:.2f} | temp {item.temporal_score:.2f})"
                )
            else:
                info = f"Top #{rank} · sim {item.similarity:.3f}"
            top_lookup[item_path] = (rank, info)

    points: list[GalleryPoint] = []
    highlighted_points: list[tuple[int, GalleryPoint]] = []

    for idx, (meta, (x, y)) in enumerate(zip(metadatas, coords_2d)):
        date_iso = str(meta["date_iso"]) if "date_iso" in meta else None
        if labels is not None:
            group = labels[idx]
        else:
            group = date_iso[:4] if date_iso else "Sin fecha"

        path = Path(str(meta["path"]))
        resolved = path.resolve()
        rank_tuple = top_lookup.get(resolved)

        pt = GalleryPoint(
            path=path,
            filename=str(meta.get("filename", path.name)),
            x=float(x),
            y=float(y),
            group=group,
            date_iso=date_iso,
            rank_info=rank_tuple[1] if rank_tuple else "",
            thumbnail=_encode_thumbnail_base64(path),
        )
        points.append(pt)
        if rank_tuple is not None:
            highlighted_points.append((rank_tuple[0], pt))

    highlighted_points.sort(key=lambda pair: pair[0])

    grouped: dict[str, list[GalleryPoint]] = {}
    for pt in points:
        grouped.setdefault(pt.group, []).append(pt)

    fig = go.Figure()
    palette = px.colors.qualitative.Plotly + px.colors.qualitative.Pastel

    # Capa 1: Todos los puntos de la galería ("Sin fecha" / "Sin clúster" al final y en gris)
    group_names = sorted(grouped.keys(), key=lambda name: (name in NO_GROUP_LABELS, name))
    for color_idx, group_name in enumerate(group_names):
        items = grouped[group_name]
        color = NO_GROUP_COLOR if group_name in NO_GROUP_LABELS else palette[color_idx % len(palette)]
        customdata = [
            [p.thumbnail, p.filename, p.group, p.date_iso or "", p.rank_info]
            for p in items
        ]
        fig.add_trace(
            go.Scatter(
                x=[p.x for p in items],
                y=[p.y for p in items],
                mode="markers",
                name=f"{group_name} ({len(items)})",
                marker=dict(size=11, opacity=0.88, color=color, line=dict(width=1.2, color="#ffffff")),
                customdata=customdata,
                hoverinfo="none",
            )
        )

    # Capa 2: Líneas discontinuas entre la consulta proyectada y el Top-K
    if query_coord is not None and highlighted_points:
        qx, qy = query_coord
        line_x: list[float | None] = []
        line_y: list[float | None] = []
        for _, pt in highlighted_points:
            line_x.extend([qx, pt.x, None])
            line_y.extend([qy, pt.y, None])

        fig.add_trace(
            go.Scatter(
                x=line_x,
                y=line_y,
                mode="lines",
                name="Conexión Top-K",
                line=dict(color="rgba(225, 29, 72, 0.35)", width=1.6, dash="dot"),
                hoverinfo="skip",
            )
        )

    # Capa 3: Anillos de resaltado alrededor del Top-K recuperado
    if highlighted_points:
        top_pts = [pt for _, pt in highlighted_points]
        top_customdata = [
            [p.thumbnail, p.filename, p.group, p.date_iso or "", p.rank_info]
            for p in top_pts
        ]
        fig.add_trace(
            go.Scatter(
                x=[p.x for p in top_pts],
                y=[p.y for p in top_pts],
                mode="markers+text",
                name=f"Top-{len(top_pts)} recuperados",
                text=[f"#{rank}" for rank, _ in highlighted_points],
                textposition="bottom center",
                textfont=dict(size=11, color="#be123c"),
                marker=dict(
                    size=18,
                    color="rgba(225, 29, 72, 0.14)",
                    line=dict(width=2.5, color="#e11d48"),
                ),
                customdata=top_customdata,
                hoverinfo="none",
            )
        )

    # Capa 4: Vector de la consulta proyectado en UMAP
    if query_coord is not None and query_text:
        qx, qy = query_coord
        mode_label = "Híbrida (semántica + temporal)" if has_temporal_filter else "Semántica pura"
        fig.add_trace(
            go.Scatter(
                x=[qx],
                y=[qy],
                mode="markers",
                name="Consulta (UMAP transform)",
                marker=dict(
                    symbol="star",
                    size=20,
                    color="#e11d48",
                    line=dict(width=1.5, color="#ffffff"),
                ),
                customdata=[["", f'Consulta: "{query_text}"', mode_label, "", "Proyección UMAP 2D"]],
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

    title = (
        f'Mapa Semántico 2D · Consulta: "{query_text}"'
        if query_text
        else "Mapa Semántico de la Galería (Proyección UMAP 2D)"
    )

    fig.update_layout(
        title=title,
        template="plotly_white",
        xaxis=dict(title="UMAP 1", **axis_style),
        yaxis=dict(title="UMAP 2", **axis_style),
        legend=dict(title="Capas / Clúster" if labels is not None else "Capas / Año"),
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
        'max-width:190px',
        'text-align:center'
    ].join(';');
    document.body.appendChild(tooltip);

    gd.on('plotly_hover', function(data) {
        const pt = data.points[0];
        if (!pt || !pt.customdata) return;
        const [imgSrc, filename, groupName, dateStr, rankInfo] = pt.customdata;
        const imgHtml = imgSrc
            ? `<img src="${imgSrc}" style="width:120px;height:120px;object-fit:cover;border-radius:4px;display:block;margin:0 auto 6px;">`
            : '';
        const rankHtml = rankInfo
            ? `<div style="color:#e11d48;font-size:11px;font-weight:700;margin-top:3px;">${rankInfo}</div>`
            : '';
        const groupHtml = `<div style="color:#0284c7;font-size:11px;font-weight:500;margin-top:2px;">${groupName}</div>`;
        const dateHtml = dateStr
            ? `<div style="color:#64748b;font-size:11px;margin-top:2px;">${dateStr}</div>`
            : '';
        tooltip.innerHTML = `${imgHtml}<div style="font-weight:600;word-break:break-word;">${filename}</div>${rankHtml}${groupHtml}${dateHtml}`;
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