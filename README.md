# Multimodal Photo Search

Motor de búsqueda semántica e híbrida de imágenes ejecutado en local. Permite localizar fotografías dentro de directorios locales describiendo su contenido y contexto temporal en español (objetos, escenas, acciones o fechas aproximadas) sin necesidad de etiquetado manual previo, además de explorar la colección y las consultas mediante un mapa 2D interactivo.

## Cómo funciona

El sistema combina recuperación densa en un **espacio latente multimodal compartido**, un esquema de **re-ranking temporal en dos etapas** y proyección dimensional para visualización:

1. **Encoder visual con carga diferida (`clip-ViT-B-32`):** Extrae embeddings normalizados tras corregir la orientación EXIF y redimensionar las imágenes (incluyendo soporte nativo para archivos `.heic`/`.heif` mediante `pillow-heif`). Solo se carga en memoria cuando existen fotografías nuevas por indexar.
2. **Encoder textual multilingüe (`clip-ViT-B-32-multilingual-v1`):** Proyecta consultas en español al mismo espacio vectorial que el modelo visual.
3. **Persistencia y sincronización incremental (`ChromaDB`):** Almacena los vectores en disco usando métrica de similitud coseno junto con el hash SHA-256 y la fecha original de captura extraída de las cabeceras EXIF (`DateTimeOriginal`). Al sincronizar una carpeta, evita recalcular embeddings existentes (y también el hash de los archivos cuyo tamaño y fecha de modificación no han cambiado) y purga automáticamente los registros huérfanos de fotografías borradas, movidas o renombradas en disco.
4. **Re-ranking híbrido con decaimiento temporal:** Cuando la consulta incluye una referencia temporal en español (ej. *"en verano de 2024"*, *"septiembre del 2026"*), el analizador separa la fecha del concepto visual para no introducir ruido en CLIP, recupera un conjunto amplio de candidatos desde el índice HNSW y reordena los resultados combinando la similitud coseno con un impulso exponencial según la cercanía a la fecha solicitada (sin excluir imágenes que carezcan de metadatos EXIF).
5. **Mapa semántico 2D y proyección de consultas (`UMAP` + `Plotly`):** Proyecta los embeddings de $\mathbb{R}^{512}$ a $\mathbb{R}^2$ empleando distancia coseno y exporta un gráfico HTML autocontenido (`gallery_map.html`) con miniaturas incrustadas en base64. Al pasar una consulta con `-q`, la proyecta mediante `UMAP.transform()` y resalta el Top-K recuperado *(nota: por el modality gap entre texto e imagen en CLIP y la interpolación fuera de muestra en 2D, es normal que la consulta no caiga justo en el centro del Top-K; el ranking real se calcula siempre en las 512 dimensiones originales)*.
6. **Clustering automático de álbumes (`HDBSCAN`):** El mapa 2D agrupa los puntos en álbumes temáticos sin fijar de antemano el número de grupos y colorea cada foto según su álbum. Cada clúster se nombra automáticamente comparando su embedding medio con una lista de etiquetas genéricas en español (*comida*, *selfie*, *grupo de amigos*, *apuntes y documentos*...) mediante el encoder textual de CLIP. Las fotos que no encajan en ningún grupo aparecen como *Sin clúster*.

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
│   ├── clustering.py       # Clústeres HDBSCAN sobre el mapa 2D y nombres automáticos con CLIP
│   └── visualizer.py       # Proyección UMAP 2D, proyección de consultas y mapa HTML con Plotly
├── main.py                 # Interfaz CLI
├── requirements.txt
└── README.md
```

## Instalación y uso

```bash
git clone https://github.com/hcarmonac/multimodal-photo-search.git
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

Generar el mapa semántico 2D de la galería agrupado en álbumes temáticos (opcionalmente proyectando una búsqueda y resaltando su Top-K):

```bash
python main.py --mapa
python main.py --mapa -q "perro corriendo en el parque"
```

![Mapa semántico 2D de la galería para la consulta "grupo de amigos en una cascada en 2026"](docs/mapa-semantico.png)

*Mapa semántico 2D generado con `--mapa -q "grupo de amigos en una cascada en 2026"`: cada color es un álbum descubierto por HDBSCAN, la estrella marca la posición proyectada de la consulta y los círculos rojos su Top-5. Al pasar el cursor por un punto se ve su miniatura, su puntuación (semántica y temporal), su álbum y su fecha EXIF.*

Ejemplos de consultas soportadas:
- `perro corriendo en el parque` (búsqueda semántica pura)
- `fotos en la playa en verano de 2024` (búsqueda híbrida con re-ranking temporal)

---

## Hoja de ruta (Próximas mejoras)

- [x] **Persistencia y sincronización con base de datos vectorial local (ChromaDB):** Almacenar los embeddings en disco junto con un identificador único de cada archivo para habilitar indexación incremental y limpieza automática de registros obsoletos.
- [x] **Búsqueda híbrida por metadatos temporales (EXIF / HEIC):** Extraer fechas de captura reales de los metadatos EXIF (incluyendo formato `.heic` de iCloud) y aplicar re-ranking con decaimiento temporal exponencial ante consultas con fechas en lenguaje natural.
- [x] **Mapa semántico 2D interactivo de la galería (UMAP + Plotly):** Proyectar los embeddings de 512 dimensiones a un espacio bidimensional mediante UMAP (métrica coseno) y exportar un gráfico HTML interactivo (`--mapa`) con previsualización de miniaturas al pasar el cursor.
- [x] **Proyección de consultas en el mapa 2D:** Proyectar el vector de la búsqueda textual en el espacio UMAP (`transform`) y resaltar los resultados recuperados (Top-K) para visualizar la cercanía semántica y el impacto del re-ranking temporal.
- [x] **Clustering automático de álbumes temáticos (HDBSCAN):** Aplicar agrupamiento no supervisado sobre las coordenadas proyectadas para descubrir álbumes sin prefijar el número de clústeres y etiquetarlos automáticamente mediante similitud semántica con el encoder textual de CLIP.
- [ ] **Búsqueda *Image-to-Image*:** Permitir usar una fotografía de referencia como consulta para encontrar imágenes visualmente o semánticamente similares dentro de la galería.
- [ ] **Carga en streaming por lotes:** Refactorizar la lectura de imágenes mediante generadores por lotes para procesar colecciones masivas sin saturar la memoria RAM.
- [ ] **Interfaz web interactiva:** Desarrollar una aplicación visual local (con Streamlit o Gradio) para explorar los resultados en cuadrícula, lanzar búsquedas por texto o imagen de referencia e incrustar directamente el mapa 2D interactivo sin depender de la terminal.