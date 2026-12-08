# Transformer decoder: Multi-Query Attention y caché KV

[Español](#español) · [English](#english)

---

## Español

### Qué problema resuelve

Partiendo de un modelo de lengua tipo *decoder-only* (estilo GPT) implementado en PyTorch, el proyecto estudia dos técnicas que se usan en los LLM actuales para abaratar la inferencia:

- **Multi-Query Attention (MQA)**: todas las cabezas de atención comparten una única proyección de claves (K) y valores (V); cada cabeza mantiene su propia consulta (Q). Reduce parámetros y memoria.
- **Caché KV**: durante la generación autorregresiva se guardan las K y V de los tokens ya procesados, de modo que en cada paso solo se calcula el token nuevo.

Se comparan tres variantes del mismo modelo (una cabeza, *multi-head* y *multi-query*) en calidad (pérdida, perplejidad, probabilidad de una frase) y en tiempo de generación con y sin caché KV.

### Datos

- **Tiny Shakespeare** ([karpathy/char-rnn](https://github.com/karpathy/char-rnn/tree/master/data/tinyshakespeare)). El notebook lo descarga automáticamente y usa solo los primeros 10 000 caracteres.
- Tokenización por palabras separadas por espacios: vocabulario de 862 tokens, más `[PAD]` y `[UNK]`.

### Enfoque

1. **Código base.** El transformer de partida (`HeadAttention`, `MultiHeadAttentionEfficient`, `Block`, `AbstractTransformer`, `DecoderTransformer`, `make_batch`) procede de los materiales de la asignatura *Minería de Textos* ([jaspock.github.io/mtextos2526](https://jaspock.github.io/mtextos2526/)).
2. **Aportación propia.** Todas las modificaciones propias están marcadas en el código con `# ===== CAMBIO =====`:
   - nueva clase `MultiQueryAttention`, cuya proyección `c_attn` genera `n_embd + 2·head_dim` salidas (Q completa y K/V compartidas);
   - soporte de caché KV en las capas de atención, en `Block`, en `AbstractTransformer` y en `DecoderTransformer`, con el desplazamiento de las posiciones (`past_len`) y una máscara causal de tamaño `T × (T + past_len)`;
   - función `generate_text(..., use_cache=True)`, que procesa el prompt una vez y después solo el último token;
   - experimentos comparativos: probabilidad y perplejidad de una frase, generación y tiempos.
3. **Configuración común.** `n_layer=32`, `n_embd=64`, `max_len=32`, `batch_size=4`, 1000 pasos, Adam (`lr=1e-3`) con `LinearLR`, *dropout* 0.1. Las variantes difieren solo en la atención: 1 cabeza, 8 cabezas (MHA) u 8 cabezas de consulta con K/V compartidas (MQA).

### Resultados

Todos los valores proceden de las salidas guardadas en el notebook. Son una única ejecución en Google Colab y no está documentado el hardware.

| Modelo | Parámetros | Loss final (entrenamiento) | Perplejidad final (entrenamiento) | Tiempo de entrenamiento |
|---|---:|---:|---:|---:|
| 1 cabeza | 1.52 M | 4.8679 | 130.05 | 106.58 s |
| Multi-head (8) | 1.66 M | 2.2313 | 9.31 | 132.98 s |
| Multi-query (8) | 1.42 M | 3.5324 | 34.21 | 109.93 s |

Frase de evaluación: *"Before we proceed any further, hear me speak."* Pertenece al corpus de entrenamiento.

| Modelo | Probabilidad de la frase | Perplejidad |
|---|---:|---:|
| 1 cabeza | 2.18 × 10⁻¹⁸ | 333.54 |
| Multi-head | 8.42 × 10⁻⁹ | 14.24 |
| Multi-query | 2.59 × 10⁻⁹ | 16.85 |

Generación de texto (prompt *"O God, that robot is out of control! I tell you, friends"*):

| Modelo | Sin caché KV | Con caché KV | ¿Mismo texto? |
|---|---:|---:|---|
| Multi-head | 0.26 s | 0.20 s | Sí |
| Multi-query | 0.32 s | 0.25 s | Sí |

Lectura de los resultados:

- MQA usa un 14 % menos de parámetros que MHA. Su calidad queda cerca de MHA en la frase de evaluación (perplejidad 16.85 frente a 14.24), aunque su pérdida final de entrenamiento es más alta.
- La caché KV produce exactamente el mismo texto que la generación sin caché, y en esta ejecución reduce el tiempo de generación en torno a un 20–25 %.
- El modelo de una cabeza tiende a repetir secuencias (*"the you. the you. …"*).

### Cómo reproducirlo

Requisitos: Python 3.12. No necesita GPU; en CPU tarda varios minutos por modelo.

```bash
git clone https://github.com/lvs42/transformer-mqa-kv-cache.git
cd transformer-mqa-kv-cache
python -m venv .venv
# Windows: .venv\Scripts\activate    ·    Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
pip install jupyter
jupyter notebook transformer_mqa_kv_cache.ipynb
```

En Linux, si no quieres descargar la versión de PyTorch con CUDA, instala antes `pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu`.

Ejecuta las celdas en orden. La primera celda fija la semilla (`set_seed(42)`) y activa algoritmos deterministas. Aun así, los tiempos y algunos valores pueden variar según el hardware.

### Limitaciones

- Es un experimento de juguete: un corpus de 10 000 caracteres, tokenización por espacios y 1000 pasos de entrenamiento.
- Las métricas proceden de **una sola ejecución**, sin repeticiones ni intervalos de confianza. En una re-ejecución de verificación (CPU, versiones de `requirements.txt`) los valores cambiaron bastante: perplejidad de la frase de 179.28 / 21.69 / 14.39 para 1 cabeza / MHA / MQA. Por tanto, el orden entre MHA y MQA no es concluyente. Lo que sí se mantuvo es que la caché KV genera exactamente el mismo texto.
- La frase de evaluación forma parte del conjunto de entrenamiento, así que no mide generalización.
- Los tiempos son de una sola medición sobre secuencias muy cortas (`max_len=32`), y con valores tan pequeños pesa mucho el ruido.
- La caché KV está limitada por `max_len`, porque las posiciones se codifican con una tabla de *embeddings* aprendida de tamaño fijo.
- El notebook redefine las clases en tres celdas, una por variante, así que hay que ejecutarlo en orden.

### Autoría

**Lucila Vázquez Soriano**.

Trabajo realizado en pareja para la asignatura *Minería de Textos* del Máster Universitario en Ciencia de Datos (Universidad de Alicante), curso 2025/26. El código base del transformer procede de los materiales de la asignatura; las modificaciones propias están marcadas con `# ===== CAMBIO =====`.

### Licencia

Código bajo licencia [MIT](LICENSE). El código base del transformer procede de los materiales de la asignatura y pertenece a sus autores; la licencia cubre las modificaciones propias.

---

## English

### Problem

Starting from a decoder-only (GPT-style) language model implemented in PyTorch, this project studies two techniques that modern LLMs use to make inference cheaper:

- **Multi-Query Attention (MQA)**: all attention heads share a single key (K) and value (V) projection, while each head keeps its own query (Q). This reduces parameters and memory.
- **KV cache**: during autoregressive generation, the keys and values of already-processed tokens are stored, so each step only computes the new token.

Three variants of the same model (single-head, multi-head and multi-query) are compared on quality (loss, perplexity, sentence probability) and on generation time with and without a KV cache.

### Data

- **Tiny Shakespeare** ([karpathy/char-rnn](https://github.com/karpathy/char-rnn/tree/master/data/tinyshakespeare)). The notebook downloads it automatically and only uses the first 10,000 characters.
- Whitespace word tokenization: a vocabulary of 862 tokens, plus `[PAD]` and `[UNK]`.

### Approach

1. **Base code.** The starting transformer (`HeadAttention`, `MultiHeadAttentionEfficient`, `Block`, `AbstractTransformer`, `DecoderTransformer`, `make_batch`) comes from the course materials of *Text Mining* ([jaspock.github.io/mtextos2526](https://jaspock.github.io/mtextos2526/)).
2. **Own contribution.** Every change made by the authors is marked in the code with `# ===== CAMBIO =====`:
   - a new `MultiQueryAttention` class whose `c_attn` projection outputs `n_embd + 2·head_dim` features (full Q, shared K/V);
   - KV-cache support in the attention layers, `Block`, `AbstractTransformer` and `DecoderTransformer`, including the position offset (`past_len`) and a `T × (T + past_len)` causal mask;
   - `generate_text(..., use_cache=True)`, which processes the prompt once and then only the last token;
   - comparison experiments: sentence probability and perplexity, text generation and timings.
3. **Shared setup.** `n_layer=32`, `n_embd=64`, `max_len=32`, `batch_size=4`, 1000 steps, Adam (`lr=1e-3`) with `LinearLR`, dropout 0.1. The variants differ only in attention: 1 head, 8 heads (MHA), or 8 query heads with shared K/V (MQA).

### Results

All values come from the outputs saved in the notebook. They are a single run on Google Colab, and the hardware is not documented.

| Model | Parameters | Final train loss | Final train perplexity | Training time |
|---|---:|---:|---:|---:|
| Single head | 1.52 M | 4.8679 | 130.05 | 106.58 s |
| Multi-head (8) | 1.66 M | 2.2313 | 9.31 | 132.98 s |
| Multi-query (8) | 1.42 M | 3.5324 | 34.21 | 109.93 s |

Evaluation sentence: *"Before we proceed any further, hear me speak."* It is part of the training corpus.

| Model | Sentence probability | Perplexity |
|---|---:|---:|
| Single head | 2.18 × 10⁻¹⁸ | 333.54 |
| Multi-head | 8.42 × 10⁻⁹ | 14.24 |
| Multi-query | 2.59 × 10⁻⁹ | 16.85 |

Text generation (prompt *"O God, that robot is out of control! I tell you, friends"*):

| Model | Without KV cache | With KV cache | Same text? |
|---|---:|---:|---|
| Multi-head | 0.26 s | 0.20 s | Yes |
| Multi-query | 0.32 s | 0.25 s | Yes |

How to read these results:

- MQA uses 14% fewer parameters than MHA. Its quality stays close to MHA on the evaluation sentence (perplexity 16.85 vs 14.24), although its final training loss is higher.
- The KV cache produces exactly the same text as generation without it, and in this run it cuts generation time by about 20–25%.
- The single-head model tends to repeat sequences (*"the you. the you. …"*).

### How to reproduce

Requirements: Python 3.12. No GPU is needed; on CPU it takes several minutes per model.

```bash
git clone https://github.com/lvs42/transformer-mqa-kv-cache.git
cd transformer-mqa-kv-cache
python -m venv .venv
# Windows: .venv\Scripts\activate    ·    Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
pip install jupyter
jupyter notebook transformer_mqa_kv_cache.ipynb
```

On Linux, to avoid downloading the CUDA build of PyTorch, first run `pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu`.

Run the cells in order. The first cell sets the seed (`set_seed(42)`) and enables deterministic algorithms. Timings and some values may still vary across hardware.

### Limitations

- This is a toy-scale experiment: a 10,000-character corpus, whitespace tokenization and 1000 training steps.
- The metrics come from **a single run**, with no repetitions or confidence intervals. In a verification re-run (CPU, `requirements.txt` versions) the values changed considerably: sentence perplexity was 179.28 / 21.69 / 14.39 for single-head / MHA / MQA. The ranking between MHA and MQA is therefore not conclusive. What did hold is that the KV cache produces exactly the same text.
- The evaluation sentence is part of the training data, so it does not measure generalization.
- Timings are a single measurement on very short sequences (`max_len=32`), where noise matters a lot.
- The KV cache is bounded by `max_len`, because positions use a fixed-size learned embedding table.
- The notebook redefines the classes in three cells (one per variant), so it must be run in order.

### Authors

**Lucila Vázquez Soriano**.

Pair project for the *Text Mining* course of the MSc in Data Science (University of Alicante), 2025/26. The base transformer code comes from the course materials; the authors' changes are marked with `# ===== CAMBIO =====`.

### License

Code released under the [MIT License](LICENSE). The base transformer code comes from the course materials and belongs to its authors; the license covers the authors' own changes.
