"""Step 4: Raw ReAct + tool-calling agent loop (zero frameworks)."""

from __future__ import annotations  # Enable modern union type syntax (e.g. X | None).

import argparse  # Standard-library CLI parser for running this lab directly.
import ast  # Safe abstract-syntax-tree parser so calculator never calls unsafe eval().
import json  # Serialize tool schemas, arguments, and observations into prompt text.
import operator  # Map AST math nodes to explicit Python arithmetic functions.
import time  # High-resolution monotonic clock for per-step latency tracking.
from collections.abc import Callable  # Type annotation for Python tool functions.
from pathlib import Path  # Cross-platform filesystem paths for saving JSON traces.
from typing import Any, Literal  # Literal restricts action to valid loop transitions.

from pydantic import BaseModel, Field, ValidationError  # Strict step schema & error reporting.

from token_lens.client import GenerationOptions, OllamaClient  # Our thin Ollama HTTP wrapper.

# Allowed binary arithmetic operators for the safe calculator tool. Using an explicit
# allow-list guarantees an LLM can never execute arbitrary Python code via tool arguments.
_BINARY_OPS: dict[type[ast.operator], Callable[[float, float], float]] = {
    ast.Add: operator.add,  # +
    ast.Sub: operator.sub,  # -
    ast.Mult: operator.mul,  # *
    ast.Div: operator.truediv,  # /
    ast.Pow: operator.pow,  # **
}

# Allowed unary operators (e.g. negative numbers like "-5").
_UNARY_OPS: dict[type[ast.unaryop], Callable[[float], float]] = {
    ast.UAdd: operator.pos,  # +x
    ast.USub: operator.neg,  # -x
}


# Small deterministic SLO catalog that simulates an internal monitoring API.
# Keeping data local makes every agent run reproducible without network dependencies.
_SERVICE_SLOS: dict[str, dict[str, Any]] = {
    "checkout-api": {"slo_percent": 99.95, "owner": "payments-platform", "tier": 1},
    "auth-gateway": {"slo_percent": 99.99, "owner": "identity-core", "tier": 0},
    "billing-worker": {"slo_percent": 99.5, "owner": "revenue-ops", "tier": 2},
}


# Safe recursive AST evaluator for simple math expressions produced by the LLM.
# This avoids Python's built-in eval(), which is a critical security guardrail in
# real agentic systems whenever model-generated strings are passed to tools.
def _eval_math_node(node: ast.AST) -> float:
    """Recursively evaluate a restricted arithmetic AST node."""
    if isinstance(node, ast.Expression):
        return _eval_math_node(node.body)  # Unwrap top-level Expression node.
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return float(node.value)  # Allow numeric literals only.
    if isinstance(node, ast.BinOp) and type(node.op) in _BINARY_OPS:
        left = _eval_math_node(node.left)  # Evaluate left operand.
        right = _eval_math_node(node.right)  # Evaluate right operand.
        return _BINARY_OPS[type(node.op)](left, right)  # Apply safe binary op.
    if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY_OPS:
        return _UNARY_OPS[type(node.op)](_eval_math_node(node.operand))  # Apply unary op.
    raise ValueError(f"Unsupported expression node: {type(node).__name__}")  # Block everything else.


def tool_calculator(expression: str) -> str:
    """Safely evaluate a basic arithmetic expression (e.g. '30 * 24 * 60 * 0.0005')."""
    tree = ast.parse(expression.strip(), mode="eval")  # Parse without executing code.
    value = _eval_math_node(tree)  # Evaluate allowed arithmetic nodes only.
    return f"{round(value, 6):g}"  # Return clean human-readable number string.


def tool_lookup_service_slo(service: str) -> str:
    """Look up the target SLO percentage and metadata for a known service."""
    key = service.strip().lower()  # Normalize casing/whitespace from LLM output.
    if key not in _SERVICE_SLOS:
        available = ", ".join(sorted(_SERVICE_SLOS))
        raise ValueError(f"Unknown service {service!r}. Known services: {available}")
    return json.dumps(_SERVICE_SLOS[key])  # Return JSON string observation for the model.


# Small LLMs frequently serialize numeric tool arguments as strings (e.g. "99.95"
# instead of 99.95) whenever the outer `tool_args` field is an untyped dict[str, Any].
# Coercing and validating at the tool boundary (just like Pydantic does in production)
# prevents unnecessary TypeError retry loops while still rejecting invalid values.
def tool_minutes_allowed_downtime(slo_percent: float | str, window_days: int | str = 30) -> str:
    """Compute allowed downtime minutes for an SLO percentage over a window of days."""
    slo_value = float(slo_percent)  # Safely coerce numeric strings like "99.95" -> 99.95.
    days_value = int(float(window_days))  # Safely coerce "30" or 30.0 -> 30.
    if not (0.0 < slo_value <= 100.0):
        raise ValueError("slo_percent must be in (0, 100]")  # Validate numeric domain.
    if days_value < 1:
        raise ValueError("window_days must be >= 1")  # Reject non-positive windows.
    total_minutes = days_value * 24 * 60  # Total minutes in the SLO window.
    allowed = total_minutes * (1.0 - slo_value / 100.0)  # Error budget in minutes.
    return f"{round(allowed, 2)}"  # Return rounded minutes as string.


# Describes one callable tool exposed to the agent loop: its name, human description
# (read by the model), parameter schema hint, and the Python function to execute.
class ToolSpec(BaseModel):
    """Metadata and callable binding for a single agent tool."""

    model_config = {"arbitrary_types_allowed": True}  # Allow storing a Python Callable field.

    name: str  # Exact identifier the model must emit in `tool_name`.
    description: str  # Concise guidance explaining when to call this tool.
    parameters: dict[str, str]  # Mapping of arg name -> type/usage description.
    func: Callable[..., str] = Field(exclude=True)  # Exclude Python callable from JSON dumps.


# Default tool registry given to the raw ReAct agent. Every tool returns a string
# observation that gets appended back into the prompt on the next iteration.
def build_default_tools() -> dict[str, ToolSpec]:
    """Return the default registry of safe local tools."""
    specs = [
        ToolSpec(
            name="lookup_service_slo",
            description="Look up SLO percentage, owner, and tier for a service.",
            parameters={"service": "string (e.g. 'checkout-api', 'auth-gateway', 'billing-worker')"},
            func=tool_lookup_service_slo,
        ),
        ToolSpec(
            name="minutes_allowed_downtime",
            description="Calculate allowed downtime in minutes from slo_percent and window_days.",
            parameters={"slo_percent": "float (e.g. 99.95)", "window_days": "int (default 30)"},
            func=tool_minutes_allowed_downtime,
        ),
        ToolSpec(
            name="calculator",
            description="Safely evaluate basic arithmetic expressions (+, -, *, /, **).",
            parameters={"expression": "string math expression"},
            func=tool_calculator,
        ),
    ]
    return {s.name: s for s in specs}  # Key by tool name for O(1) dispatch.


# Defines the exact structured decision the LLM must emit at every loop iteration.
# Reusing Ollama's native JSON Schema decoding from Step 2 keeps the raw ReAct loop
# reliable even on a small 3B local model without needing regex parsing hacks.
class AgentAction(BaseModel):
    """Single ReAct step emitted by the model."""

    thought: str = Field(..., description="Brief reasoning about what to do next.")  # Visible chain-of-thought.
    action: Literal["tool_call", "final_answer"] = Field(
        ...,
        description="Choose 'tool_call' to invoke a tool, or 'final_answer' when done.",
    )
    tool_name: str | None = Field(default=None, description="Tool name when action='tool_call'.")
    tool_args: dict[str, Any] = Field(default_factory=dict, description="Keyword arguments for the tool.")
    final_answer: str | None = Field(default=None, description="Final response when action='final_answer'.")


# Logs one complete turn of the agent loop (thought, action, observation, timing) so
# every decision is auditable in the terminal and in results/agent_step4.json.
class TraceStep(BaseModel):
    """Audit record for one iteration of the raw agent loop."""

    step: int  # 1-indexed iteration counter.
    thought: str  # Model's reasoning string for this step.
    action: str  # "tool_call", "final_answer", or "parse_error".
    tool_name: str | None = None  # Tool invoked (if any).
    tool_args: dict[str, Any] = Field(default_factory=dict)  # Arguments passed to the tool.
    observation: str | None = None  # Tool output or error message fed back into context.
    latency_ms: float  # Wall-clock LLM latency for this step in milliseconds.


# Top-level report summarizing an entire multi-step agent run.
class AgentRunReport(BaseModel):
    """Full execution trace and status for one agent task."""

    model: str  # Ollama model tag executed.
    task: str  # Original user goal.
    completed: bool  # True if the agent emitted a valid final_answer before max_steps.
    final_answer: str | None = None  # Final answer returned to the user.
    steps_taken: int  # Total iterations executed.
    max_steps: int  # Hard loop budget guardrail.
    total_latency_ms: float  # Sum of wall-clock latency across all iterations.
    trace: list[TraceStep] = Field(default_factory=list)  # Ordered step-by-step history.


# Builds the full ReAct prompt for the current iteration. Notice the Step 3 lesson
# applied here: static instructions and tool definitions come FIRST (prefix-cache
# friendly!), and the growing observation trace + step instruction come LAST.
def build_agent_prompt(
    task: str,  # User's goal.
    tools: dict[str, ToolSpec],  # Available tool registry.
    history: list[TraceStep],  # Observations accumulated from previous steps.
) -> str:
    """Assemble a prefix-cache-friendly ReAct prompt containing tool schemas and history."""
    tools_desc = json.dumps(
        [
            {"name": t.name, "description": t.description, "parameters": t.parameters}
            for t in tools.values()
        ],
        indent=2,
    )  # Static JSON description of available tools.

    history_lines: list[str] = []  # Render prior steps cleanly for the model to read.
    for h in history:
        if h.action == "tool_call":
            history_lines.append(
                f"Step {h.step}: thought={h.thought!r} -> called {h.tool_name}({json.dumps(h.tool_args)}) "
                f"-> observation={h.observation!r}"
            )
        else:
            history_lines.append(f"Step {h.step}: error={h.observation!r}")

    history_block = "\n".join(history_lines) if history_lines else "(none yet)"
    return (
        "You are a precise tool-using agent. Solve the user task step by step.\n"
        "You MUST respond with a single JSON object matching the required schema.\n"
        "Rules:\n"
        "- Use 'tool_call' with an exact tool_name from the list below when you need data or math.\n"
        "- Never invent tool results; wait for the observation in the next step.\n"
        "- Once you have verified everything needed, emit action='final_answer' with final_answer filled.\n\n"
        f"Available tools:\n{tools_desc}\n\n"
        f"Task:\n{task}\n\n"
        f"Previous steps and observations:\n{history_block}\n\n"
        "Decide your next single step now."
    )


# Executes a requested tool safely. Any unknown tool name, bad argument name, or
# runtime exception is converted into a readable error observation instead of crashing
# the loop—letting the model inspect the error and recover on the next turn.
def execute_tool(
    tools: dict[str, ToolSpec],  # Registered tools.
    tool_name: str | None,  # Name chosen by the model.
    tool_args: dict[str, Any],  # Keyword args chosen by the model.
) -> str:
    """Dispatch a tool call and return its string observation (or error message)."""
    if not tool_name or tool_name not in tools:
        available = ", ".join(sorted(tools))
        return f"ERROR: Unknown tool {tool_name!r}. Available tools: {available}"
    try:
        return str(tools[tool_name].func(**tool_args))  # Call bound Python function.
    except Exception as exc:  # Broad catch keeps agent loop alive so model can self-correct.
        return f"ERROR calling {tool_name}: {type(exc).__name__}: {exc}"


# The entire "agent" in ~40 readable lines—no frameworks, no hidden prompt magic.
# Loops until the model emits `final_answer` or hits `max_steps` (hard safety cap).
def run_agent(
    client: OllamaClient,  # Active Ollama HTTP client.
    task: str,  # User question/goal to solve.
    *,
    model: str | None = None,  # Optional model override.
    tools: dict[str, ToolSpec] | None = None,  # Custom or default tool registry.
    max_steps: int = 6,  # Guardrail preventing infinite tool-calling loops.
) -> AgentRunReport:
    """Run a raw ReAct + tool-calling loop until final_answer or max_steps."""
    registry = tools if tools is not None else build_default_tools()  # Use defaults if none supplied.
    schema = AgentAction.model_json_schema()  # Native JSON Schema guarantees structured loop output.
    trace: list[TraceStep] = []  # Full audit trail of iterations.
    run_start = time.perf_counter()  # Track total wall-clock time.

    for step_num in range(1, max_steps + 1):
        prompt = build_agent_prompt(task, registry, trace)  # Build prompt with latest observations.
        step_start = time.perf_counter()  # Track single-step latency.
        res = client.generate(
            prompt,
            model=model,
            options=GenerationOptions(temperature=0.0, num_predict=256, seed=42),  # Greedy for reliable tool calls.
            output_format=schema,  # Constrain output to AgentAction JSON Schema (Step 2 technique!).
        )
        step_ms = (time.perf_counter() - step_start) * 1000.0  # Elapsed ms for this turn.

        try:
            data = json.loads(res.response)  # Parse JSON response.
            action = AgentAction.model_validate(data)  # Validate fields & literal action.
        except (json.JSONDecodeError, ValidationError) as exc:
            # Feed schema failure back as an observation instead of aborting immediately.
            trace.append(
                TraceStep(
                    step=step_num,
                    thought="(invalid action output)",
                    action="parse_error",
                    observation=f"ERROR: Invalid AgentAction JSON: {exc}",
                    latency_ms=round(step_ms, 2),
                )
            )
            continue  # Retry on the next loop iteration.

        if action.action == "final_answer":
            answer = (action.final_answer or "").strip()  # Clean final answer text.
            trace.append(
                TraceStep(
                    step=step_num,
                    thought=action.thought,
                    action="final_answer",
                    observation=answer,
                    latency_ms=round(step_ms, 2),
                )
            )
            total_ms = (time.perf_counter() - run_start) * 1000.0
            return AgentRunReport(
                model=model or client.settings.ollama_model,
                task=task,
                completed=True,
                final_answer=answer,
                steps_taken=step_num,
                max_steps=max_steps,
                total_latency_ms=round(total_ms, 2),
                trace=trace,
            )

        # Otherwise execute the requested tool and append its observation for the next turn.
        obs = execute_tool(registry, action.tool_name, action.tool_args)
        trace.append(
            TraceStep(
                step=step_num,
                thought=action.thought,
                action="tool_call",
                tool_name=action.tool_name,
                tool_args=action.tool_args,
                observation=obs,
                latency_ms=round(step_ms, 2),
            )
        )

    total_ms = (time.perf_counter() - run_start) * 1000.0  # Loop budget exhausted.
    return AgentRunReport(
        model=model or client.settings.ollama_model,
        task=task,
        completed=False,
        final_answer=None,
        steps_taken=max_steps,
        max_steps=max_steps,
        total_latency_ms=round(total_ms, 2),
        trace=trace,
    )


def save_report(report: AgentRunReport, output_path: Path) -> Path:
    """Persist the Step 4 agent trace as pretty-printed UTF-8 JSON."""
    output_path.parent.mkdir(parents=True, exist_ok=True)  # Ensure results/ exists.
    output_path.write_text(report.model_dump_json(indent=2), encoding="utf-8")  # Write trace JSON.
    return output_path


def _parse_args() -> argparse.Namespace:
    # Minimal CLI so users can test custom tasks with --task.
    parser = argparse.ArgumentParser(description="Step 4: Raw No-Framework ReAct Agent Loop (Ollama)")
    parser.add_argument("--model", default=None, help="Ollama model tag (defaults to settings)")
    parser.add_argument(
        "--task",
        default=(
            "What is the 30-day allowed downtime in minutes for checkout-api based on its SLO? "
            "Use the tools to look up the SLO and compute the exact value."
        ),
        help="Multi-step task for the agent to solve.",
    )
    parser.add_argument("--max-steps", type=int, default=6, help="Maximum loop iterations allowed.")
    parser.add_argument("--save", action="store_true", help="Save JSON trace to results/agent_step4.json.")
    return parser.parse_args()


def main() -> None:
    args = _parse_args()  # Parse CLI arguments.
    with OllamaClient() as client:  # Ensure sockets close cleanly on exit.
        model = args.model or client.settings.ollama_model  # Resolve model tag.
        print(f"=== Step 4: Raw ReAct Agent Loop ({model}) ===\n")
        print(f"Task: {args.task}\n")

        # Quick warmup call (Step 2/3 lesson) so step 1 timing reflects steady-state speed.
        client.generate("ok", model=model, options=GenerationOptions(temperature=0.0, num_predict=1))

        report = run_agent(client, args.task, model=model, max_steps=args.max_steps)
        for s in report.trace:
            print(f"[step {s.step} | {s.latency_ms:6.1f} ms] action={s.action}")
            print(f"  thought:     {s.thought}")
            if s.action == "tool_call":
                print(f"  call:        {s.tool_name}({s.tool_args})")
                print(f"  observation: {s.observation}")
            elif s.action == "final_answer":
                print(f"  answer:      {s.observation}")
            else:
                print(f"  error:       {s.observation}")

        print(
            f"\nCompleted: {report.completed} | Steps: {report.steps_taken}/{report.max_steps} | "
            f"Total latency: {report.total_latency_ms:.1f} ms"
        )
        if args.save:
            out = save_report(report, Path("results/agent_step4.json"))
            print(f"Saved report to {out}")


if __name__ == "__main__":
    main()
