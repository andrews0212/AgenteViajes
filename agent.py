import os
import asyncio
import warnings
from dotenv import load_dotenv
from typing import Annotated, Literal

load_dotenv()

warnings.filterwarnings('ignore', category=UserWarning, module='pydantic')

from typing_extensions import TypedDict
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel

# ==========================================
# 1. El Estado (Solo define la estructura)
# ==========================================
class AgentState(TypedDict):
    messages: Annotated[list, add_messages]
    next_step: str
    agents_called: list

# ==========================================
# 2. Configuración General (Fuera de la clase)
# ==========================================
# Configurar Azure AI Foundry (endpoint v1 compatible con OpenAI)
# Acepta tanto el endpoint base (https://recurso.openai.azure.com/)
# como el completo (https://recurso.services.ai.azure.com/openai/v1/)
_endpoint = os.environ.get("AZURE_OPENAI_ENDPOINT", "").rstrip("/")
if not _endpoint.endswith("/openai/v1"):
    _endpoint += "/openai/v1"

llm = ChatOpenAI(
    api_key=os.environ.get("AZURE_OPENAI_API_KEY"),
    base_url=_endpoint,
    model=os.environ.get("AZURE_OPENAI_DEPLOYMENT_NAME"),
    temperature=0,
    timeout=600,
    max_retries=2
)

# ==========================================
# 3. Los Nodos (Funciones independientes)
# ==========================================
def _extract_text(response):
    content = response.content
    if isinstance(content, list):
        for item in content:
            if isinstance(item, dict) and item.get('type') == 'text':
                return item.get('text', '')
    return str(content)

async def hospedaje_node(state: AgentState):
    messages = [SystemMessage(content="Eres una persona especializada en buscar hospedajes.")] + state["messages"]
    response = await llm.ainvoke(messages)
    return {"messages": [HumanMessage(content=_extract_text(response), name="AgenteHospedaje")]}

async def restaurantes_node(state: AgentState):
    messages = [SystemMessage(content="Eres un experto en encontrar restaurantes.")] + state["messages"]
    response = await llm.ainvoke(messages)
    return {"messages": [HumanMessage(content=_extract_text(response), name="AgenteRestaurantes")]}

async def presupuesto_node(state: AgentState):
    messages = [SystemMessage(content="Eres un experto en gestionar presupuestos.")] + state["messages"]
    response = await llm.ainvoke(messages)
    return {"messages": [HumanMessage(content=_extract_text(response), name="AgentePresupuesto")]}

async def atracciones_node(state: AgentState):
    messages = [SystemMessage(content="Eres un experto en encontrar atracciones turísticas.")] + state["messages"]
    response = await llm.ainvoke(messages)
    return {"messages": [HumanMessage(content=_extract_text(response), name="AgenteAtracciones")]}

async def clima_node(state: AgentState):
    messages = [SystemMessage(content="Eres un experto en predecir el clima.")] + state["messages"]
    response = await llm.ainvoke(messages)
    return {"messages": [HumanMessage(content=_extract_text(response), name="AgenteClima")]}

async def ejecutar_todos_agentes(state: AgentState):
    """Ejecuta todos los agentes pendientes en paralelo"""
    all_agents = ["Hospedaje", "Restaurantes", "Presupuesto", "Atracciones", "Clima"]
    agents_called = state.get("agents_called", [])

    # Agentes que aún no han sido llamados
    agents_pending = [agent for agent in all_agents if agent not in agents_called]

    if not agents_pending:
        return {"messages": []}

    print(f"\n🚀 Ejecutando {len(agents_pending)} agentes en paralelo: {', '.join(agents_pending)}", flush=True)

    tasks = []
    agent_map = {
        "Hospedaje": hospedaje_node,
        "Restaurantes": restaurantes_node,
        "Presupuesto": presupuesto_node,
        "Atracciones": atracciones_node,
        "Clima": clima_node
    }

    for agent_name in agents_pending:
        tasks.append(agent_map[agent_name](state))

    # Ejecutar todos en paralelo
    results = await asyncio.gather(*tasks)

    # Combinar todos los mensajes
    all_messages = []
    for result in results:
        all_messages.extend(result["messages"])

    # Marcar los agentes como llamados para que el Supervisor pueda terminar
    return {"messages": all_messages, "agents_called": agents_called + agents_pending}

# ==========================================
# 4. El Supervisor
# ==========================================
class Router(BaseModel):
    next_step: Literal["Hospedaje", "Restaurantes", "Presupuesto", "Atracciones", "Clima", "FIN"]

async def supervisor_node(state: AgentState):
    all_agents = ["Hospedaje", "Restaurantes", "Presupuesto", "Atracciones", "Clima"]
    agents_called = state.get("agents_called", [])

    # Agentes que aún no han sido llamados
    agents_pending = [agent for agent in all_agents if agent not in agents_called]

    # Si ya hemos llamado a todos, termina
    if not agents_pending:
        return {"next_step": "FIN"}

    # Si hay agentes pendientes, ejecutarlos todos
    # NO marcamos como llamados aquí, lo hará ejecutar_todos_agentes
    return {"next_step": "EjecutarTodos"}

# ==========================================
# 5. Construir y Conectar el Grafo
# ==========================================
builder = StateGraph(AgentState)

builder.add_node("Supervisor", supervisor_node)
builder.add_node("EjecutarTodos", ejecutar_todos_agentes)

builder.add_edge(START, "Supervisor")

def route_supervisor(state: AgentState):
    step = state["next_step"].upper()
    if step == "FIN":
        return END
    elif step == "EJECUTARTODOS":
        return "EjecutarTodos"
    return END

builder.add_conditional_edges(
    "Supervisor",
    route_supervisor,
    {
        "EjecutarTodos": "EjecutarTodos",
        END: END
    }
)

builder.add_edge("EjecutarTodos", "Supervisor")

travel_agency = builder.compile()

# ==========================================
# 6. Punto de Ejecución (Init)
# ==========================================
async def main():
    # Verificar que las variables de Azure estén configuradas
    required_vars = ["AZURE_OPENAI_API_KEY", "AZURE_OPENAI_ENDPOINT",
                     "AZURE_OPENAI_API_VERSION", "AZURE_OPENAI_DEPLOYMENT_NAME"]
    missing_vars = [var for var in required_vars if not os.environ.get(var)]

    if missing_vars:
        print(f"⚠️ ERROR: Faltan las siguientes variables de entorno: {', '.join(missing_vars)}")
        print("Asegúrate de configurarlas en tu archivo .env")
        exit(1)

    print("========================================")
    print("🌍 Bienvenido a la Agencia de Viajes IA")
    print("========================================\n")

    pregunta_usuario = "hola viajo a paris"
    print(f"Usuario: {pregunta_usuario}\n")

    initial_state = {"messages": [("user", pregunta_usuario)], "agents_called": []}

    print("--- Procesando (ASYNC - Todos los agentes en paralelo) ---\n", flush=True)
    step_count = 0
    async for event in travel_agency.astream(initial_state, {"recursion_limit": 20}):
        step_count += 1
        for node_name, node_state in event.items():
            if node_name == "Supervisor":
                next_step = node_state['next_step'].upper()
                if next_step != "FIN":
                    print(f"👨‍💼 Supervisor -> EjecutarTodos", flush=True)
            elif node_name == "EjecutarTodos":
                messages = node_state.get("messages", [])
                agent_groups = {}
                for msg in messages:
                    agent_name = msg.name if hasattr(msg, 'name') else 'Unknown'
                    if agent_name not in agent_groups:
                        agent_groups[agent_name] = []
                    agent_groups[agent_name].append(msg)

                for agent_name, agent_messages in agent_groups.items():
                    print(f"\n🤖 [{agent_name}] responde:", flush=True)
                    for msg in agent_messages:
                        print(msg.content, flush=True)
                    print("-" * 60, flush=True)

    print("\n✅ Planificación finalizada.", flush=True)

if __name__ == "__main__":
    asyncio.run(main())