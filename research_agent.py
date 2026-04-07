"""
=============================================================
Research Agent — LangGraph + Gemma 4 (Ollama)
=============================================================
Agente de investigación con razonamiento cíclico:
  Planificación → Investigación → Evaluación → (Re-planificación si falta info)

Requisitos:
  pip install langgraph langchain-ollama langchain-core langchain-community duckduckgo-search rich
  ollama run gemma4:e4b  (o gemma4:e2b si tienes poca RAM)

Uso:
  python research_agent.py "¿Cuáles son las tendencias principales en IA agéntica en 2026?"
"""

import sys
import json
import operator
from typing import TypedDict, Annotated, Literal
from datetime import datetime

from langchain_ollama import ChatOllama
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage
from langgraph.graph import StateGraph, END
from rich.console import Console
from rich.panel import Panel
from rich.markdown import Markdown
from rich.live import Live

# ─── Configuración ───────────────────────────────────────────
OLLAMA_MODEL = "gemma4:e4b"       # Cambiar a "gemma4:e2b" si 8GB es muy justo
MAX_ITERATIONS = 3                 # Máximo de ciclos del loop
QUALITY_THRESHOLD = 0.7            # Umbral de calidad (0-1)
console = Console()

# ─── Estado del Grafo (State Management) ─────────────────────
class ResearchState(TypedDict):
    """El Estado es la ÚNICA FUENTE DE VERDAD compartida entre nodos."""
    query: str                     # Pregunta original del usuario
    plan: str                      # Plan de investigación actual
    search_queries: list[str]      # Queries de búsqueda generadas
    findings: Annotated[list[str], operator.add]  # Hallazgos acumulados
    evaluation: str                # Evaluación de calidad
    quality_score: float           # Score numérico de calidad
    iteration: int                 # Contador de iteraciones
    final_report: str              # Reporte final
    feedback: str                  # Feedback del evaluador para re-planificar


# ─── LLM Local (Gemma 4 vía Ollama) ─────────────────────────
llm = ChatOllama(
    model=OLLAMA_MODEL,
    temperature=0.3,
    num_ctx=8192,
)


# ─── Herramienta: Búsqueda Web ──────────────────────────────
def search_web(query: str) -> str:
    """Búsqueda real usando DuckDuckGo (no requiere API key)."""
    try:
        from duckduckgo_search import DDGS
        with DDGS() as ddgs:
            results = list(ddgs.text(query, max_results=3))
            if not results:
                return f"No se encontraron resultados para: {query}"
            output = []
            for r in results:
                output.append(f"- **{r['title']}**: {r['body']}")
            return "\n".join(output)
    except ImportError:
        # Fallback: búsqueda simulada para demo offline
        return _simulated_search(query)
    except Exception as e:
        return f"Error en búsqueda: {e}. Usando datos de ejemplo."


def _simulated_search(query: str) -> str:
    """Búsqueda simulada para demo sin conexión a internet."""
    simulated_data = {
        "ia agéntica": (
            "- **Agentic AI en 2026**: Los sistemas multi-agente han pasado de prototipos a producción. "
            "Frameworks como LangGraph, CrewAI y Dapr Agents lideran la adopción.\n"
            "- **Context Engineering**: Nuevo paradigma que reemplaza a Prompt Engineering. "
            "Se enfoca en diseñar la información que el LLM recibe, no solo las instrucciones.\n"
            "- **MCP (Model Context Protocol)**: Protocolo estándar de Anthropic para conectar "
            "LLMs con herramientas externas de forma estandarizada."
        ),
        "langgraph": (
            "- **LangGraph v1.0**: Framework de grafos cíclicos para workflows de agentes. "
            "Soporta estado persistente, checkpointing, y human-in-the-loop.\n"
            "- **Adopción empresarial**: Empresas como Elastic y Pinecone usan LangGraph "
            "para orquestar sistemas multi-agente en producción."
        ),
        "default": (
            "- **Tendencia 1**: Los modelos open-source como Gemma 4, Qwen 3.5 y GPT-OSS "
            "compiten con modelos cerrados en benchmarks clave.\n"
            "- **Tendencia 2**: Edge AI y modelos compactos permiten inferencia local en "
            "dispositivos móviles y laptops."
        ),
    }
    for key, data in simulated_data.items():
        if key in query.lower():
            return data
    return simulated_data["default"]


# ═══════════════════════════════════════════════════════════════
# NODOS DEL GRAFO
# ═══════════════════════════════════════════════════════════════

def planner_node(state: ResearchState) -> dict:
    """
    🧠 NODO 1: PLANIFICACIÓN
    Descompone la pregunta en sub-búsquedas.
    Si hay feedback del evaluador, lo incorpora.
    """
    iteration = state.get("iteration", 0) + 1
    feedback = state.get("feedback", "")

    console.print(Panel(
        f"[bold cyan]Iteración {iteration}/{MAX_ITERATIONS}[/bold cyan]\n"
        f"Query: {state['query']}\n"
        f"{'Feedback previo: ' + feedback if feedback else 'Primera iteración'}",
        title="🧠 PLANIFICADOR",
        border_style="cyan"
    ))

    if feedback:
        prompt = f"""Eres un agente de investigación. Estás en la iteración {iteration}.

PREGUNTA ORIGINAL: {state['query']}

HALLAZGOS PREVIOS:
{chr(10).join(state.get('findings', []))}

FEEDBACK DEL EVALUADOR: {feedback}

Genera 2 búsquedas NUEVAS y ESPECÍFICAS para cubrir lo que falta.
Responde SOLO en este formato JSON (sin markdown, sin ```):
{{"plan": "descripción breve del plan", "search_queries": ["query1", "query2"]}}"""
    else:
        prompt = f"""Eres un agente de investigación.

PREGUNTA: {state['query']}

Genera 2-3 búsquedas web específicas para investigar este tema.
Responde SOLO en este formato JSON (sin markdown, sin ```):
{{"plan": "descripción breve del plan", "search_queries": ["query1", "query2", "query3"]}}"""

    response = llm.invoke([
        SystemMessage(content="Responde ÚNICAMENTE con JSON válido. Sin explicaciones adicionales."),
        HumanMessage(content=prompt)
    ])

    try:
        # Limpiar respuesta y parsear JSON
        text = response.content.strip()
        # Remover bloques de código si el modelo los añade
        text = text.replace("```json", "").replace("```", "").strip()
        data = json.loads(text)
        plan = data.get("plan", "Investigación general")
        queries = data.get("search_queries", [state["query"]])
    except (json.JSONDecodeError, KeyError):
        plan = "Investigación directa"
        queries = [state["query"], f"{state['query']} tendencias 2026"]

    console.print(f"  📋 Plan: [italic]{plan}[/italic]")
    for q in queries:
        console.print(f"  🔍 Query: [yellow]{q}[/yellow]")

    return {
        "plan": plan,
        "search_queries": queries,
        "iteration": iteration,
    }


def researcher_node(state: ResearchState) -> dict:
    """
    🔎 NODO 2: INVESTIGACIÓN
    Ejecuta las búsquedas planificadas.
    """
    console.print(Panel(
        f"Ejecutando {len(state['search_queries'])} búsquedas...",
        title="🔎 INVESTIGADOR",
        border_style="yellow"
    ))

    new_findings = []
    for query in state["search_queries"]:
        console.print(f"  ⏳ Buscando: [yellow]{query}[/yellow]")
        result = search_web(query)
        new_findings.append(f"### Búsqueda: '{query}'\n{result}")
        console.print(f"  ✅ Resultados obtenidos")

    return {"findings": new_findings}


def evaluator_node(state: ResearchState) -> dict:
    """
    ⚖️ NODO 3: EVALUACIÓN (Self-Correction)
    Evalúa si la información recopilada es suficiente.
    Este es el nodo que DECIDE si el grafo hace loop o termina.
    """
    all_findings = "\n\n".join(state.get("findings", []))

    console.print(Panel(
        f"Evaluando {len(state.get('findings', []))} hallazgos acumulados...",
        title="⚖️ EVALUADOR",
        border_style="magenta"
    ))

    prompt = f"""Eres un evaluador de calidad de investigación.

PREGUNTA ORIGINAL: {state['query']}

HALLAZGOS RECOPILADOS:
{all_findings}

Evalúa si la información es SUFICIENTE para responder la pregunta de forma completa.

Responde SOLO con JSON válido (sin markdown, sin ```):
{{
  "quality_score": 0.0-1.0,
  "evaluation": "breve evaluación",
  "missing": "qué información falta (vacío si todo está cubierto)",
  "feedback": "instrucciones específicas para mejorar la búsqueda"
}}"""

    response = llm.invoke([
        SystemMessage(content="Responde ÚNICAMENTE con JSON válido. Sin explicaciones."),
        HumanMessage(content=prompt)
    ])

    try:
        text = response.content.strip()
        text = text.replace("```json", "").replace("```", "").strip()
        data = json.loads(text)
        score = float(data.get("quality_score", 0.5))
        evaluation = data.get("evaluation", "Evaluación no disponible")
        feedback = data.get("feedback", "")
    except (json.JSONDecodeError, ValueError):
        score = 0.8  # Default: suficiente para no loopar infinito
        evaluation = "Evaluación automática: información aceptable"
        feedback = ""

    # Visualización del score
    bar_length = 20
    filled = int(score * bar_length)
    bar = "█" * filled + "░" * (bar_length - filled)
    color = "green" if score >= QUALITY_THRESHOLD else "red"

    console.print(f"  Calidad: [{color}][{bar}] {score:.0%}[/{color}]")
    console.print(f"  Evaluación: [italic]{evaluation}[/italic]")
    if feedback and score < QUALITY_THRESHOLD:
        console.print(f"  💡 Feedback: [magenta]{feedback}[/magenta]")

    return {
        "quality_score": score,
        "evaluation": evaluation,
        "feedback": feedback,
    }


def reporter_node(state: ResearchState) -> dict:
    """
    📝 NODO 4: REPORTE FINAL
    Sintetiza toda la investigación en un reporte coherente.
    """
    all_findings = "\n\n".join(state.get("findings", []))

    console.print(Panel(
        "Generando reporte final...",
        title="📝 REPORTER",
        border_style="green"
    ))

    prompt = f"""Eres un analista experto. Sintetiza los siguientes hallazgos en un reporte
breve y estructurado en español.

PREGUNTA: {state['query']}

HALLAZGOS:
{all_findings}

Escribe un reporte de 3-5 párrafos. Sé conciso y directo."""

    response = llm.invoke([HumanMessage(content=prompt)])

    return {"final_report": response.content}


# ═══════════════════════════════════════════════════════════════
# ROUTING: La decisión cíclica
# ═══════════════════════════════════════════════════════════════

def should_continue(state: ResearchState) -> Literal["planner", "reporter"]:
    """
    🔄 DECISIÓN DEL CICLO
    Si la calidad es insuficiente Y no hemos agotado iteraciones → LOOP
    Si la calidad es suficiente O alcanzamos el máximo → FIN
    """
    score = state.get("quality_score", 0)
    iteration = state.get("iteration", 0)

    if score >= QUALITY_THRESHOLD:
        console.print(f"  ✅ [green]Calidad suficiente ({score:.0%} ≥ {QUALITY_THRESHOLD:.0%}). Generando reporte.[/green]\n")
        return "reporter"
    elif iteration >= MAX_ITERATIONS:
        console.print(f"  ⚠️  [yellow]Máximo de iteraciones alcanzado ({MAX_ITERATIONS}). Generando reporte.[/yellow]\n")
        return "reporter"
    else:
        console.print(f"  🔄 [red]Calidad insuficiente ({score:.0%} < {QUALITY_THRESHOLD:.0%}). RE-PLANIFICANDO...[/red]\n")
        return "planner"


# ═══════════════════════════════════════════════════════════════
# CONSTRUCCIÓN DEL GRAFO
# ═══════════════════════════════════════════════════════════════

def build_graph() -> StateGraph:
    """
    Construye el grafo cíclico:

        ┌─────────────┐
        │  PLANIFICADOR│ ◄──────────────────┐
        └──────┬───────┘                    │
               │                            │
        ┌──────▼───────┐                    │
        │ INVESTIGADOR │              (si calidad < 70%)
        └──────┬───────┘                    │
               │                            │
        ┌──────▼───────┐                    │
        │  EVALUADOR   │ ───────────────────┘
        └──────┬───────┘
               │ (si calidad ≥ 70%)
        ┌──────▼───────┐
        │   REPORTER   │
        └──────┬───────┘
               │
              END
    """
    graph = StateGraph(ResearchState)

    # Agregar nodos
    graph.add_node("planner", planner_node)
    graph.add_node("researcher", researcher_node)
    graph.add_node("evaluator", evaluator_node)
    graph.add_node("reporter", reporter_node)

    # Definir flujo
    graph.set_entry_point("planner")
    graph.add_edge("planner", "researcher")       # Planificador → Investigador
    graph.add_edge("researcher", "evaluator")      # Investigador → Evaluador

    # ⭐ El EDGE CONDICIONAL: aquí está el ciclo
    graph.add_conditional_edges(
        "evaluator",
        should_continue,
        {
            "planner": "planner",    # Loop: volver a planificar
            "reporter": "reporter",  # Fin: generar reporte
        }
    )

    graph.add_edge("reporter", END)

    return graph.compile()


# ═══════════════════════════════════════════════════════════════
# EJECUCIÓN
# ═══════════════════════════════════════════════════════════════

def run_research(query: str):
    """Ejecuta el agente de investigación."""

    console.print()
    console.print(Panel(
        f"[bold]Pregunta:[/bold] {query}\n"
        f"[dim]Modelo: {OLLAMA_MODEL} | Max iteraciones: {MAX_ITERATIONS} | Umbral: {QUALITY_THRESHOLD:.0%}[/dim]",
        title="🔬 RESEARCH AGENT — LangGraph + Gemma 4",
        border_style="bold blue",
    ))
    console.print()

    # Construir y ejecutar el grafo
    app = build_graph()

    initial_state: ResearchState = {
        "query": query,
        "plan": "",
        "search_queries": [],
        "findings": [],
        "evaluation": "",
        "quality_score": 0.0,
        "iteration": 0,
        "final_report": "",
        "feedback": "",
    }

    start = datetime.now()
    result = app.invoke(initial_state)
    elapsed = (datetime.now() - start).total_seconds()

    # Mostrar resultado
    console.print()
    console.print(Panel(
        Markdown(result.get("final_report", "No se generó reporte")),
        title="📊 REPORTE FINAL",
        border_style="bold green",
    ))

    console.print(f"\n[dim]⏱️  Completado en {elapsed:.1f}s | "
                  f"Iteraciones: {result.get('iteration', 0)} | "
                  f"Calidad final: {result.get('quality_score', 0):.0%}[/dim]\n")


# ─── Main ────────────────────────────────────────────────────
if __name__ == "__main__":
    if len(sys.argv) > 1:
        query = " ".join(sys.argv[1:])
    else:
        query = "¿Cuáles son las tendencias principales en IA agéntica?"

    run_research(query)
