# Multimodal Photo Search

Motor de búsqueda semántica e híbrida de imágenes ejecutado en local. Permite localizar fotografías dentro de directorios locales describiendo su contenido y contexto temporal en español (objetos, escenas, acciones o fechas aproximadas) sin necesidad de etiquetado manual previo, además de explorar la colección mediante un mapa 2D interactivo.

## Cómo funciona

El sistema combina recuperación densa en un **espacio latente multimodal compartido**, un esquema de **re-ranking temporal en dos etapas** y proyección dimensional para visualización:

1. **Encoder visual con carga diferida (`clip-ViT-B-32`):** Extrae embeddings normalizados tras corregir la orientación EXIF y redimensionar las imágenes (incluyendo soporte nativo para archivos `.heic`/`.heif` mediante `pillow-heif`). Solo se carga en memoria cuando existen fotografías nuevas por indexar.
2. **Encoder textual multilingüe (`clip-ViT-B-32-multilingual-v1`):** Proyecta consultas en español al mismo espacio vectorial que el modelo visual.
3. **Persistencia y sincronización incremental (`ChromaDB`):** Almacena los vectores en disco usando métrica de similitud coseno junto con el hash SHA-256 y la fecha original de captura extraída de las cabeceras EXIF (`DateTimeOriginal`). Al sincronizar una carpeta, evita recalcular embeddings existentes y purga automáticamente los registros huérfanos de fotografías borradas, movidas o renombradas en disco.
4. **Re-ranking híbrido con decaimiento temporal:** Cuando la consulta incluye una referencia temporal en español (ej. *"en verano de 2024"*, *"septiembre del 2026"*), el analizador separa la fecha del concepto visual para no introducir ruido en CLIP, recupera un conjunto amplio de candidatos desde el índice HNSW y reordena los resultados combinando la similitud coseno con un impulso exponencial según la cercanía a la fecha solicitada (sin excluir imágenes que carezcan de metadatos EXIF).
5. **Mapa semántico 2D interactivo (`UMAP` + `Plotly`):** Proyecta los embeddings almacenados de $\mathbb{R}^{512}$ a $\mathbb{R}^2$ empleando distancia coseno y exporta un gráfico HTML autocontenido (`gallery_map.html`) con miniaturas incrustadas en base64 al pasar el cursor sobre cada punto.

## Estructura del proyecto

```text
multimodal-photo-search/
├── src/
│   ├── __init__.py
│   ├── config.py           # Constantes, modelos, rutas y parámetros de re-ranking y mapa
│   ├── encoders.py         # Carga diferida de modelos CLIP y generación de embeddings
│   ├── metadata.py         # Decodificación HEIC y extracción de fechas EXIF reales
│   ├── database.py         # Wrapper de ChromaDB (persistencia, lectura en bloque y búsqueda coseno)
│   ├── indexer.py          # Escaneo recursivo, hashes SHA-256, indexación y limpieza de huérfanos
│   ├── search.py           # Parsing temporal en español y re-ranking en dos etapas
│   └── visualizer.py       # Proyección UMAP 2D y generación de mapa HTML interactivo con Plotly
├── main.py                 # Interfaz CLI
├── requirements.txt
└── README.md
```

## Instalación y uso

```bash
git clone [https://github.com/hcarmonac/multimodal-photo-search.git](https://github.com/hcarmonac/multimodal-photo-search.git)
cd multimodal-photo-search
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

*(Opcional)* Crea un archivo `.env` en la raíz con tu token de lectura de Hugging Face (`HF_TOKEN=hf_...`) para evitar límites de descarga anónima al bajar los modelos por primera vez.

### Ejecución

Sincronizando una carpeta (indexa fotos nuevas en `.chroma_db/` y elimina registros de archivos borrados o movidos):

```bash
python main.py ruta/a/tus/fotos
```

Arranque rápido (consulta directamente sobre la base de datos persistente sin escanear el directorio):

```bash
python main.py
```

Generar y abrir el mapa semántico 2D de la galería en el navegador:

```bash
python main.py --mapa
```

Ejemplos de consultas soportadas:
- `perro corriendo en el parque` (búsqueda semántica pura)
- `fotos en la playa en verano de 2024` (búsqueda híbrida con re-ranking temporal)

---

## Hoja de ruta (Próximas mejoras)

- [x] **Persistencia y sincronización con base de datos vectorial local (ChromaDB):** Almacenar los embeddings en disco junto con un identificador único de cada archivo para habilitar indexación incremental y limpieza automática de registros obsoletos.
- [x] **Búsqueda híbrida por metadatos temporales (EXIF / HEIC):** Extraer fechas de captura reales de los metadatos EXIF (incluyendo formato `.heic` de iCloud) y aplicar re-ranking con decaimiento temporal exponencial ante consultas con fechas en lenguaje natural.
- [x] **Mapa semántico 2D interactivo de la galería (UMAP + Plotly):** Proyectar los embeddings de 512 dimensiones a un espacio bidimensional mediante UMAP (métrica coseno) y exportar un gráfico HTML interactivo (`--mapa`) con previsualización de miniaturas al pasar el cursor.
- [ ] **Proyección de consultas en el mapa 2D:** Proyectar el vector de la búsqueda textual en el espacio UMAP (`transform`) y resaltar los resultados recuperados (Top-K) para visualizar la cercanía semántica y el impacto del re-ranking temporal.
- [ ] **Clustering automático de álbumes temáticos (HDBSCAN):** Aplicar agrupamiento no supervisado sobre las coordenadas proyectadas para descubrir álbumes sin prefijar el número de clústeres y etiquetarlos automáticamente mediante similitud semántica con el encoder textual de CLIP.
- [ ] **Búsqueda *Image-to-Image*:** Permitir usar una fotografía de referencia como consulta para encontrar imágenes visualmente o semánticamente similares dentro de la galería.
- [ ] **Carga en streaming por lotes:** Refactorizar la lectura de imágenes mediante generadores por lotes para procesar colecciones masivas sin saturar la memoria RAM.