import argparse
import webbrowser
from pathlib import Path
from typing import Sequence

from src.database import PhotoVectorStore, SearchResult
from src.encoders import MultimodalEncoder
from src.indexer import index_directory
from src.search import parse_temporal_query, search_photos
from src.visualizer import build_gallery_map


def print_search_results(resultados: Sequence[SearchResult], tiene_fecha: bool) -> None:
    if not resultados:
        print("No hay fotos indexadas en la base de datos.")
        return

    for posicion, item in enumerate(resultados, start=1):
        if tiene_fecha:
            detalles = (
                f"score: {item.final_score:.3f} "
                f"[sem: {item.similarity:.3f} | temp: {item.temporal_score:.2f}]"
            )
        else:
            detalles = f"similitud: {item.similarity:.3f}"

        if item.date_iso:
            detalles += f" | fecha: {item.date_iso}"

        print(f"{posicion}. {item.path.name} ({detalles})")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Busca fotos localmente a partir de una descripción en lenguaje natural."
    )
    parser.add_argument(
        "carpeta",
        nargs="?",
        help="Ruta a la carpeta con fotos para indexar (opcional si ya existen fotos en la BD)",
    )
    parser.add_argument(
        "--mapa",
        action="store_true",
        help="Genera el mapa interactivo 2D (UMAP) de la galería y lo abre en el navegador",
    )
    parser.add_argument(
        "--clusters",
        action="store_true",
        help="Genera el mapa 2D coloreando las fotos por clústeres automáticos (HDBSCAN) en lugar de por año",
    )
    parser.add_argument(
        "-q",
        "--query",
        type=str,
        default=None,
        help="Proyecta una consulta en el mapa 2D UMAP y resalta los resultados Top-K",
    )
    args = parser.parse_args()

    db = PhotoVectorStore()
    encoder = MultimodalEncoder()

    ruta_carpeta = args.carpeta
    if ruta_carpeta is None and db.count() == 0:
        ruta_carpeta = input("La base de datos está vacía. ¿Qué carpeta quieres indexar? ").strip()
        if not ruta_carpeta:
            parser.error("Indica una carpeta con fotos para inicializar la base de datos.")

    if ruta_carpeta is not None:
        carpeta = Path(ruta_carpeta).expanduser()
        if not carpeta.is_dir():
            parser.error(f"La carpeta no existe: {carpeta}")

        try:
            nuevas = index_directory(carpeta, db, encoder)
            print(f"Fotos nuevas indexadas: {nuevas}")
        except ValueError as error:
            if db.count() == 0:
                parser.exit(1, f"{error}\n")
            print(error)

    if args.mapa or args.query or args.clusters:
        try:
            query_text = args.query.strip() if args.query else None
            query_embedding = None
            top_results = None
            tiene_fecha = False

            if query_text:
                print(f'\nResultados para "{query_text}":')
                top_results, tiene_fecha = search_photos(query_text, db, encoder)
                print_search_results(top_results, tiene_fecha)
                # Proyectar la misma consulta semántica que usa el buscador (sin la fecha)
                semantic_query, _, _ = parse_temporal_query(query_text)
                query_embedding = encoder.encode_text(semantic_query)

            print("\nGenerando mapa 2D de embeddings con UMAP...")
            ruta_mapa = build_gallery_map(
                db,
                query_text=query_text,
                query_embedding=query_embedding,
                top_results=top_results,
                has_temporal_filter=tiene_fecha,
                cluster_encoder=encoder if args.clusters else None,
            )
            print(f"Mapa guardado en: {ruta_mapa}")
            webbrowser.open(ruta_mapa.as_uri())
        except ValueError as error:
            print(error)

    print(f"\nTotal de fotos disponibles en base de datos: {db.count()}")
    print("Pulsa Intro sin escribir nada para salir.")

    while True:
        descripcion = input("\n¿Qué foto buscas? ").strip()
        if not descripcion:
            break

        resultados, tiene_fecha = search_photos(descripcion, db, encoder)
        print_search_results(resultados, tiene_fecha)


if __name__ == "__main__":
    main()