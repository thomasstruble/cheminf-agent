from typing import TypedDict, Annotated, Literal
import uuid

from langgraph.graph import StateGraph, END, START
from langgraph.graph.message import add_messages
from langchain_core.messages import BaseMessage, HumanMessage, AIMessage
from langchain_core.callbacks import dispatch_custom_event
from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.memory import MemorySaver

from cix_agent.core.config import settings
from cix_agent.core.supervisor import get_supervisor_chain
from cix_agent.core.agent_general import get_general_agent_chain
from cix_agent.core.agent_chat import get_chat_agent_chain
from cix_agent.data_agent.agent import get_data_agent_node
from cix_agent.chem_analysis_agent.agent import get_chem_analysis_agent_node
from cix_agent.chem_design_agent.agent import get_chem_design_agent_node
from cix_agent.chem_decomposition_agent.agent import get_chem_decomposition_agent_node
from cix_agent.visualization_agent.agent import get_visualization_agent_node
from cix_agent.visualization_agent.tools import set_current_thread_id


# Define State
class AgentState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]
    last_agent: str  # Track which agent was called last
    iteration_count: int  # Track how many agent calls we've made
    completed_tasks: list[str]  # Track what has been accomplished
    successful_commands: list[str]  # User commands that succeeded
    failed_commands: list[str]  # User commands that failed
    thread_id: str  # Current session thread_id for session-scoped file paths


# Define Nodes
def call_supervisor(state: AgentState, config: RunnableConfig):
    chain = get_supervisor_chain()
    # The supervisor sees the whole conversation and decides next step
    # We want to format the output as a AIMessage potentially, or just return the decision
    # But usually supervisor returns a decision, not a message to append.
    # Actually, in LangGraph supervisor pattern, the supervisor returns a Command or simply updates state.
    # Here, our supervisor chain returns a Router(next='...') object.
    # We will map this to the next node in the conditional edge.
    # We don't necessarily need to add a message for the routing decision itself,
    # unless we want the user to see "Ruling: calling X".
    # For now, let's just return the state as is, but we need the output for the conditional edge.
    # The conditional edge function will invoke the supervisor chain.
    # So this node might just be a pass-through or a place to log?
    # Ideally, the 'supervisor' NODE does the thinking and appends a "Router" message?
    # Or, we make 'supervisor' a node that generates the decision.

    # Let's make the supervisor node invoke the chain and store the result in a temporary key or
    # just return the latest message if it generated one?
    # BUT, our supervisor chain returns a Pydantic object, not a Message.

    # Cleanest way: The conditional edge calls the supervisor chain.
    # Node 'supervisor' can be a dummy START point or a place to summarize?
    # Let's simple use a node that adds a "Supervisor thinks..." message? No, too noisy.

    # Let's follow the standard pattern:
    # Node: Supervisor. Run chain. Return updated state (maybe nothing).
    # Edge: Read state -> Decide.
    # BUT, if the chain output isn't saved to state, the edge can't see it.

    # Alternative: The Node RUNS the chain and returns a special "Command" message?
    # Or simpler: The conditional logic IS the supervisor.
    pass


# We will use the Supervisor Chain IN the conditional logic function.
# But we need a node to loop back to.
def supervisor_node(state: AgentState, config: RunnableConfig):
    # This node creates a loop pivot. If the last message was a HumanMessage, 
    # it means this is a new user turn, so reset iteration_count explicitly.
    messages = state.get("messages", [])
    updates = {}
    if messages and isinstance(messages[-1], HumanMessage):
        updates["iteration_count"] = 0
        # Reset per-turn bookkeeping so stale prior-turn state cannot bias routing.
        updates["last_agent"] = ""
        updates["completed_tasks"] = []
        updates["successful_commands"] = []
        updates["failed_commands"] = []
    # Always seed thread_id from config (overrides any stale 'default' in persisted state)
    tid = config.get("configurable", {}).get("thread_id", "default") if config else "default"
    updates["thread_id"] = tid
    return updates


# def call_chat_agent(state: AgentState, config: RunnableConfig):
#     chain = get_chat_agent_chain()
#     # We only pass the last message? Or full history?
#     # Supervisor architecture usually passes full history so agents have context.
#     # But our agents might expect just the last message.
#     # Let's stick to last message for now to minimize changes,
#     # BUT we should verify if agents need context of previous steps (e.g. "analyze the data you just loaded").
#     # The Supervisor sees history, so it knows what happened.
#     # The agents... let's see. data_agent has a shared DATASETS global, so it has "state".
#     # So passing last_message is "okay" for now.
#     last_message = state["messages"][-1].content
#     response = chain.invoke({"messages": [HumanMessage(content=last_message)]}, config)
#     return {"messages": [AIMessage(content=response)]}


def _message_content_to_text(content: object) -> str:
    """Normalize message content variants (str/list/dict) into plain text."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        text_parts: list[str] = []
        for part in content:
            if isinstance(part, str) and part.strip():
                text_parts.append(part.strip())
            elif isinstance(part, dict):
                text = part.get("text")
                if text:
                    text_parts.append(str(text).strip())
        return "\n".join(text_parts)
    if isinstance(content, dict):
        text = content.get("text")
        if text:
            return str(text)
    return str(content) if content is not None else ""


def extract_task_summary(agent_name: str, response_messages: list) -> str:
    """Extract a brief summary of what the agent accomplished from its response."""
    # Get the last AI message content
    for msg in reversed(response_messages):
        if isinstance(msg, AIMessage) and msg.content:
            content = _message_content_to_text(msg.content)
            if not content.strip():
                continue
            # Truncate to first 150 chars for brevity
            summary = content[:150].replace("\n", " ").strip()
            if len(content) > 150:
                summary += "..."
            return f"{agent_name}: {summary}"
    return f"{agent_name}: completed task"


def _last_human_command(messages: list[BaseMessage]) -> str | None:
    """Return the most recent human message content, if any."""
    for msg in reversed(messages):
        if isinstance(msg, HumanMessage) and msg.content:
            content = _message_content_to_text(msg.content)
            if content.strip():
                return content
    return None


def _response_is_failure(response_messages: list[BaseMessage]) -> bool:
    """Heuristic to detect failures from agent responses."""
    failure_tokens = ["error", "failed", "not found", "unable", "could not"]
    for msg in response_messages:
        if isinstance(msg, AIMessage):
            content = _message_content_to_text(msg.content)
            lower = content.lower()
            if any(tok in lower for tok in failure_tokens):
                return True
            if not content.strip() and not getattr(msg, "tool_calls", None):
                return True
    return False


def _ensure_response_messages(
    agent_name: str, response_messages: list[BaseMessage]
) -> list[BaseMessage]:
    """Guarantee a non-empty, non-blank message list for downstream routing."""
    if not response_messages:
        return [
            AIMessage(
                content=f"{agent_name} returned no content.", id=str(uuid.uuid4())
            )
        ]

    meaningful = []
    for msg in response_messages:
        if hasattr(msg, "id") and not msg.id:
            try:
                msg.id = str(uuid.uuid4())
            except Exception:
                pass

        meaningful.append(msg)

    has_text_content = False
    for msg in meaningful:
        if isinstance(msg, AIMessage):
            if _message_content_to_text(msg.content).strip():
                has_text_content = True
                break
        elif _message_content_to_text(getattr(msg, "content", None)).strip():
            has_text_content = True
            break

    if not has_text_content:
        meaningful.append(
            AIMessage(
                content=f"{agent_name} completed actions. Ready for next steps.",
                id=str(uuid.uuid4()),
            )
        )

    return meaningful


def call_general_agent(state: AgentState, config: RunnableConfig):
    provider, model_name = settings.get_agent_model("general_agent")
    chain = get_general_agent_chain(provider=provider, model_name=model_name)
    last_message = state["messages"][-1].content
    response = chain.invoke({"messages": [HumanMessage(content=last_message)]}, config)
    response_msg = AIMessage(content=response, id=str(uuid.uuid4()))

    command_text = _last_human_command(state["messages"])
    successful_commands = list(state.get("successful_commands") or [])
    failed_commands = list(state.get("failed_commands") or [])
    if command_text:
        if _response_is_failure([response_msg]):
            failed_commands.append(command_text)
        else:
            successful_commands.append(command_text)

    completed = state.get("completed_tasks") or []
    completed.append(extract_task_summary("general_agent", [response_msg]))

    return {
        "messages": [response_msg],
        "last_agent": "general_agent",
        "iteration_count": (state.get("iteration_count") or 0) + 1,
        "completed_tasks": completed,
        "successful_commands": successful_commands,
        "failed_commands": failed_commands,
    }


def call_chem_analysis_agent(state: AgentState, config: RunnableConfig):
    provider, model_name = settings.get_agent_model("chem_analysis_agent")
    agent = get_chem_analysis_agent_node(provider=provider, model_name=model_name)
    response = agent.invoke(state, config)
    response_messages = _ensure_response_messages(
        "chem_analysis_agent", response.get("messages", [])
    )

    command_text = _last_human_command(state["messages"])
    successful_commands = list(state.get("successful_commands") or [])
    failed_commands = list(state.get("failed_commands") or [])
    if command_text:
        if _response_is_failure(response_messages):
            failed_commands.append(command_text)
        else:
            successful_commands.append(command_text)

    completed = state.get("completed_tasks") or []
    completed.append(extract_task_summary("chem_analysis_agent", response_messages))

    return {
        "messages": response_messages,
        "last_agent": "chem_analysis_agent",
        "iteration_count": (state.get("iteration_count") or 0) + 1,
        "completed_tasks": completed,
        "successful_commands": successful_commands,
        "failed_commands": failed_commands,
    }


def call_data_agent(state: AgentState, config: RunnableConfig):
    provider, model_name = settings.get_agent_model("data_agent")
    agent = get_data_agent_node(provider=provider, model_name=model_name)
    response = agent.invoke(state, config)
    response_messages = _ensure_response_messages(
        "data_agent", response.get("messages", [])
    )

    command_text = _last_human_command(state["messages"])
    successful_commands = list(state.get("successful_commands") or [])
    failed_commands = list(state.get("failed_commands") or [])
    if command_text:
        if _response_is_failure(response_messages):
            failed_commands.append(command_text)
        else:
            successful_commands.append(command_text)

    completed = state.get("completed_tasks") or []
    completed.append(extract_task_summary("data_agent", response_messages))

    return {
        "messages": response_messages,
        "last_agent": "data_agent",
        "iteration_count": (state.get("iteration_count") or 0) + 1,
        "completed_tasks": completed,
        "successful_commands": successful_commands,
        "failed_commands": failed_commands,
    }


def call_chem_design_agent(state: AgentState, config: RunnableConfig):
    provider, model_name = settings.get_agent_model("chem_design_agent")
    agent = get_chem_design_agent_node(provider=provider, model_name=model_name)
    response = agent.invoke(state, config)
    response_messages = _ensure_response_messages(
        "chem_design_agent", response.get("messages", [])
    )

    command_text = _last_human_command(state["messages"])
    successful_commands = list(state.get("successful_commands") or [])
    failed_commands = list(state.get("failed_commands") or [])
    if command_text:
        if _response_is_failure(response_messages):
            failed_commands.append(command_text)
        else:
            successful_commands.append(command_text)

    completed = state.get("completed_tasks") or []
    completed.append(extract_task_summary("chem_design_agent", response_messages))

    return {
        "messages": response_messages,
        "last_agent": "chem_design_agent",
        "iteration_count": (state.get("iteration_count") or 0) + 1,
        "completed_tasks": completed,
        "successful_commands": successful_commands,
        "failed_commands": failed_commands,
    }


def call_chem_decomposition_agent(state: AgentState, config: RunnableConfig):
    provider, model_name = settings.get_agent_model("chem_decomposition_agent")
    agent = get_chem_decomposition_agent_node(provider=provider, model_name=model_name)
    response = agent.invoke(state, config)
    response_messages = _ensure_response_messages(
        "chem_decomposition_agent", response.get("messages", [])
    )

    command_text = _last_human_command(state["messages"])
    successful_commands = list(state.get("successful_commands") or [])
    failed_commands = list(state.get("failed_commands") or [])
    if command_text:
        if _response_is_failure(response_messages):
            failed_commands.append(command_text)
        else:
            successful_commands.append(command_text)

    completed = state.get("completed_tasks") or []
    completed.append(
        extract_task_summary("chem_decomposition_agent", response_messages)
    )

    return {
        "messages": response_messages,
        "last_agent": "chem_decomposition_agent",
        "iteration_count": (state.get("iteration_count") or 0) + 1,
        "completed_tasks": completed,
        "successful_commands": successful_commands,
        "failed_commands": failed_commands,
    }


def call_visualization_agent(state: AgentState, config: RunnableConfig):
    provider, model_name = settings.get_agent_model("visualization_agent")
    agent = get_visualization_agent_node(provider=provider, model_name=model_name)
    # Set the module-level thread_id so tools use the correct session folder.
    # RunnableConfig is NOT auto-injected into @tool functions, so this is the
    # only reliable way to pass the session ID into tool file-path logic.
    thread_id = state.get("thread_id") or (config or {}).get("configurable", {}).get("thread_id", "default")
    set_current_thread_id(thread_id)
    merged_config = {**(config or {}), "configurable": {**((config or {}).get("configurable", {})), "thread_id": thread_id}}
    response = agent.invoke(state, merged_config)
    response_messages = _ensure_response_messages(
        "visualization_agent", response.get("messages", [])
    )

    command_text = _last_human_command(state["messages"])
    successful_commands = list(state.get("successful_commands") or [])
    failed_commands = list(state.get("failed_commands") or [])
    if command_text:
        if _response_is_failure(response_messages):
            failed_commands.append(command_text)
        else:
            successful_commands.append(command_text)

    completed = state.get("completed_tasks") or []
    completed.append(extract_task_summary("visualization_agent", response_messages))

    return {
        "messages": response_messages,
        "last_agent": "visualization_agent",
        "iteration_count": (state.get("iteration_count") or 0) + 1,
        "completed_tasks": completed,
        "successful_commands": successful_commands,
        "failed_commands": failed_commands,
    }


# Define Conditional Logic
def filter_messages_for_supervisor(
    messages: list[BaseMessage], failed_commands: list[str] | None = None
) -> list[BaseMessage]:
    """
    Filter and clean messages to avoid Vertex AI empty content errors.
    ReAct agents produce ToolMessages and AIMessages with empty/list content.
    """
    from langchain_core.messages import ToolMessage

    filtered = []
    failed_set = set(failed_commands or [])
    for msg in messages:
        # Always keep HumanMessages
        if isinstance(msg, HumanMessage):
            content = _message_content_to_text(msg.content)
            if (
                content.strip() and content not in failed_set
            ):  # drop failed commands and empties
                filtered.append(HumanMessage(content=content))
            continue

        # For AIMessages, check if content is meaningful
        if isinstance(msg, AIMessage):
            content = _message_content_to_text(msg.content)
            if content.strip():
                filtered.append(AIMessage(content=content))
            continue

        # Skip ToolMessages - supervisor doesn't need tool call details
        if isinstance(msg, ToolMessage):
            continue

    # Ensure we have at least one message - fallback to latest non-empty content
    if not filtered:
        for msg in reversed(messages):
            if hasattr(msg, "content") and msg.content:
                content = _message_content_to_text(msg.content)
                if content.strip():
                    filtered.append(HumanMessage(content=f"Context: {content[:500]}"))
                    break
    # Ultimate fallback - should never happen but prevents crash
    if not filtered:
        filtered.append(
            HumanMessage(
                content="Previous message was empty. Please determine the next action based on earlier context."
            )
        )

    return filtered


MAX_ITERATIONS = 10  # Maximum number of agent calls before forcing finish


def supervisor_routing(
    state: AgentState,
) -> Literal[
    "chem_analysis_agent",
    "chem_design_agent",
    "chem_decomposition_agent",
    "data_agent",
    "visualization_agent",
    "general_agent",
    "__end__",
]:
    # Check for loop conditions
    iteration_count = state.get("iteration_count") or 0
    last_agent = state.get("last_agent")
    completed_tasks = state.get("completed_tasks") or []
    failed_commands = state.get("failed_commands") or []

    # Safety: Force finish if we've exceeded max iterations
    if iteration_count >= MAX_ITERATIONS:
        print(f"[supervisor] Max iterations ({MAX_ITERATIONS}) reached, forcing FINISH")
        return END

    # The supervisor chain analyzes the state and picks the next node
    # Pass completed_tasks so the supervisor knows what's been done
    last_completed_task = completed_tasks[-1] if completed_tasks else None
    latest_user_command = (_last_human_command(state["messages"]) or "").lower()
    last_task_text = (last_completed_task or "").lower()
    last_task_failed = any(
        token in last_task_text
        for token in ("error", "failed", "not found", "unable", "could not", "returned no content")
    )
    provider, model_name = settings.get_agent_model("supervisor")
    chain = get_supervisor_chain(
        completed_tasks=completed_tasks,
        provider=provider,
        model_name=model_name,
        last_agent=last_agent,
        last_completed_task=last_completed_task,
        failed_commands=failed_commands,
    )

    # Filter messages to avoid empty content issues with Vertex AI
    filtered_messages = filter_messages_for_supervisor(
        state["messages"], failed_commands=failed_commands
    )
    result = chain.invoke({"messages": filtered_messages})

    # Log the supervisor's reasoning
    print(f"[supervisor] Iteration {iteration_count + 1}: {result.reasoning}")
    print(f"[supervisor] Routing to: {result.next}")
    if completed_tasks:
        print(f"[supervisor] Completed tasks: {completed_tasks}")

    if result.next == "FINISH":
        return END

    # Guardrail: avoid gratuitous visualization turns when user didn't ask for charts.
    if result.next == "visualization_agent":
        viz_keywords = (
            "plot",
            "chart",
            "graph",
            "visual",
            "visualize",
            "visualization",
            "histogram",
            "distribution",
            "scatter",
            "report",
            "figure",
            "molecule card",
            "molecule cards",
        )
        requested_visualization = any(keyword in latest_user_command for keyword in viz_keywords)
        if not requested_visualization:
            print("[supervisor] Visualization not explicitly requested, forcing FINISH")
            return END

    # Guardrail: avoid post-worker generic greeting loops.
    if result.next == "general_agent" and last_agent and last_agent != "general_agent":
        if not last_task_failed:
            print("[supervisor] Last worker already answered, forcing FINISH instead of general_agent")
            return END

    # Guardrail: avoid selecting the same non-failing worker repeatedly.
    if result.next == last_agent and last_agent and not last_task_failed:
        print(f"[supervisor] Loop guard triggered on repeated worker '{last_agent}', forcing FINISH")
        return END

    # Prevent calling the same agent twice in a row (likely a loop)
    # if result.next == last_agent:
    #     print(f"[supervisor] Warning: {last_agent} selected again. Checking if request is complete...")
    #     # Instead of forcing FINISH, let the supervisor reconsider with stronger hint
    #     # For now, we'll still force FINISH but with better logging
    #     print(f"[supervisor] Forcing FINISH to prevent infinite loop.")
    #     return END

    return result.next


# Build Graph
workflow = StateGraph(AgentState)

workflow.add_node("supervisor", supervisor_node)
workflow.add_node("general_agent", call_general_agent)
# workflow.add_node("chat_agent", call_chat_agent)
workflow.add_node("chem_analysis_agent", call_chem_analysis_agent)
workflow.add_node("data_agent", call_data_agent)
workflow.add_node("chem_design_agent", call_chem_design_agent)
workflow.add_node("chem_decomposition_agent", call_chem_decomposition_agent)
workflow.add_node("visualization_agent", call_visualization_agent)

# Start by going to Supervisor
workflow.add_edge(START, "supervisor")

# Supervisor decides where to go
workflow.add_conditional_edges(
    "supervisor",
    supervisor_routing,
    {
        "chem_analysis_agent": "chem_analysis_agent",
        "data_agent": "data_agent",
        "chem_design_agent": "chem_design_agent",
        "chem_decomposition_agent": "chem_decomposition_agent",
        "visualization_agent": "visualization_agent",
        "general_agent": "general_agent",
        # "chat_agent": "chat_agent",
        "__end__": END,
    },
)

# Workers always return to Supervisor
workflow.add_edge("general_agent", "supervisor")
# workflow.add_edge("chat_agent", "supervisor")
workflow.add_edge("chem_analysis_agent", "supervisor")
workflow.add_edge("data_agent", "supervisor")
workflow.add_edge("chem_design_agent", "supervisor")
workflow.add_edge("chem_decomposition_agent", "supervisor")
workflow.add_edge("visualization_agent", "supervisor")

app = workflow.compile()
