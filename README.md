# Research Agent — LangGraph + Gemma 4

Agente de investigación autónomo construido con [LangGraph](https://github.com/langchain-ai/langgraph) y modelos locales vía [Ollama](https://ollama.com). Implementa un grafo cíclico con auto-corrección: si la calidad de la investigación no es suficiente, el agente re-planifica y vuelve a buscar.

```
planner → researcher → evaluator ──(calidad < 70%)──► planner (loop)
                                 └─(calidad ≥ 70%)──► reporter → END
```

## Requisitos

- [Ollama](https://ollama.com) instalado y corriendo localmente
- Python 3.10+

## Instalación

```bash
# Instalar el modelo
ollama pull gemma4:e4b   # o gemma4:e2b si tienes menos de 8GB de RAM

# Instalar dependencias Python
pip install -r requirements.txt
```

## Uso

```bash
# Pregunta por defecto
python research_agent.py

# Pregunta personalizada
python research_agent.py "¿Cuáles son los frameworks más usados para IA agéntica?"
```

## Arquitectura

El agente está compuesto por cuatro nodos:

| Nodo | Rol |
|------|-----|
| `planner` | Descompone la pregunta en 2-3 queries de búsqueda. Si hay feedback del evaluador, genera queries más específicas. |
| `researcher` | Ejecuta las búsquedas vía DuckDuckGo. Si no hay conexión, usa datos simulados como fallback. |
| `evaluator` | Puntúa la calidad de los hallazgos (0–1). Decide si el grafo hace loop o termina. |
| `reporter` | Sintetiza todos los hallazgos en un reporte final estructurado. |

**`ResearchState`** es el estado compartido entre nodos. El campo `findings` usa `operator.add` como reducer, por lo que cada iteración acumula resultados en lugar de reemplazarlos.

## Configuración

En la parte superior de `research_agent.py`:

```python
OLLAMA_MODEL = "gemma4:e4b"   # modelo a usar
MAX_ITERATIONS = 3             # máximo de ciclos del loop
QUALITY_THRESHOLD = 0.7        # umbral de calidad para terminar (0–1)
```

## Dependencias

- [LangGraph](https://github.com/langchain-ai/langgraph) — orquestación del grafo de agentes
- [langchain-ollama](https://github.com/langchain-ai/langchain-ollama) — integración con Ollama
- [duckduckgo-search](https://github.com/deedy5/duckduckgo_search) — búsqueda web sin API key
- [rich](https://github.com/Textualize/rich) — salida en terminal

## Licencia

MIT
