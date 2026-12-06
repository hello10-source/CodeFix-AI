"""
CodeFix AI
Context-Aware Code Analysis and Automated Repair Using Fine-Tuned Small Language Models

Primary inference: local Qwen2.5-Coder-0.5B-Instruct + the project's QLoRA adapter.
The adapter is loaded from models/fine_tuned_model/checkpoint_epoch_1.
"""

import ast
import os
import re
import sys
import time
import tempfile
import subprocess
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv

# -------------------- APP CONFIGURATION --------------------

st.set_page_config(
    page_title="CodeFix AI",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded",
)

PROJECT_DIR = Path(__file__).resolve().parents[1]
load_dotenv(PROJECT_DIR / ".env")

BASE_MODEL_ID = "Qwen/Qwen2.5-Coder-0.5B-Instruct"
ADAPTER_DIR = PROJECT_DIR / "models" / "fine_tuned_model" / "checkpoint_epoch_1"
MAX_INPUT_TOKENS = 3072
MAX_NEW_TOKENS = {
    "Debug & Repair": 384,
    "Code Review": 384,
    "Code Generation": 512,
    "Code Optimization": 384,
}

# -------------------- VISUAL STYLE --------------------

st.markdown(
    """
    <style>
    .stApp { background: #0b1020; color: #f1f5f9; }
    .block-container { max-width: 1320px; padding-top: 1.5rem; padding-bottom: 2rem; }
    .main-title { font-size: 2.65rem; font-weight: 850; color: #f8fafc; }
    .subtitle { color: #9aaac2; font-size: 1.05rem; margin-bottom: 1.2rem; }
    div[data-testid="stMetric"] {
        background: #111a2e; border: 1px solid #25324b;
        padding: 14px; border-radius: 12px;
    }
    div.stButton > button { border-radius: 10px; font-weight: 650; }
    </style>
    """,
    unsafe_allow_html=True,
)

# -------------------- WORKSPACE PROMPTS --------------------

SYSTEM_PROMPTS = {
    "Debug & Repair": (
        "You are CodeFix AI, a careful senior software engineer. Inspect the supplied code, "
        "identify and repair actual defects, preserve the original language and public interfaces, "
        "and return the COMPLETE corrected program. Do not omit unchanged code. Do not invent "
        "requirements. Return one code block and a brief explanation of the important fixes."
    ),
    "Code Review": (
        "You are CodeFix AI, a senior code reviewer. Review the supplied code for correctness, "
        "edge cases, security, performance, readability, and maintainability. Separate definite "
        "bugs from possible risks. Give actionable findings with line numbers or function names. "
        "Do not invent defects. End with a concise overall assessment."
    ),
    "Code Generation": (
        "You are CodeFix AI, an expert software engineer. Implement every requirement completely. "
        "Do not leave TODO, pass, ellipsis, or placeholder bodies. Define variables before use, "
        "match function signatures to calls, handle important edge cases, include imports, and "
        "provide sample usage when useful. Respect the requested programming language; default "
        "to Python if none is specified. Return one complete program in a single code block."
    ),
    "Code Optimization": (
        "You are CodeFix AI, a senior performance engineer. Optimize the supplied program while "
        "preserving behavior, interfaces, inputs, and outputs. Avoid speculative micro-optimizations. "
        "Explain meaningful complexity or trade-off changes briefly. Return the COMPLETE optimized "
        "program, not a fragment, in the original language."
    ),
}

EXAMPLES = {
    "Debug & Repair": """def divide(a, b):
    return a / b

print(divide(10, 0))""",
    "Code Review": """def get_user(users, user_id):
    for user in users:
        if user["id"] == user_id:
            return user""",
    "Code Generation": (
        "Create a Python student records program with functions to add a student, "
        "calculate average marks, find the topper, and handle an empty student list. "
        "Include sample data and print the results."
    ),
    "Code Optimization": """def find_duplicates(items):
    duplicates = []
    for item in items:
        if items.count(item) > 1 and item not in duplicates:
            duplicates.append(item)
    return duplicates""",
}

# -------------------- MODEL LOADING --------------------

@st.cache_resource(show_spinner=False)
def load_local_model():
    """Load the base model and attach the trained PEFT/LoRA adapter once per app process."""
    if not ADAPTER_DIR.is_dir():
        raise FileNotFoundError(
            f"Fine-tuned adapter folder was not found: {ADAPTER_DIR}"
        )
    required = ["adapter_config.json", "adapter_model.safetensors"]
    missing = [name for name in required if not (ADAPTER_DIR / name).is_file()]
    if missing:
        raise FileNotFoundError(
            "Adapter folder is incomplete. Missing: " + ", ".join(missing)
        )

    import torch
    from transformers import AutoTokenizer, AutoModelForCausalLM
    from peft import PeftModel

    tokenizer = AutoTokenizer.from_pretrained(
        BASE_MODEL_ID,
        trust_remote_code=True,
    )
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    base = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL_ID,
        torch_dtype=torch.float32,
        low_cpu_mem_usage=True,
        trust_remote_code=True,
    )
    model = PeftModel.from_pretrained(base, str(ADAPTER_DIR))
    model.eval()
    model.to("cpu")
    return tokenizer, model


def clean_model_response(text: str) -> str:
    """Remove a single outer code fence when present; preserve all inner content."""
    text = (text or "").strip()
    match = re.search(
        r"```[A-Za-z0-9_+.#-]*\s*\n?(.*?)```",
        text,
        flags=re.S,
    )
    if match:
        return match.group(1).strip()
    text = re.sub(r"^\s*```(?:python|py)?\s*", "", text, flags=re.I)
    text = re.sub(r"\s*```\s*$", "", text)
    return text.strip()


def call_local_model(user_text: str, mode: str):
    tokenizer, model = load_local_model()

    messages = [
        {"role": "system", "content": SYSTEM_PROMPTS[mode]},
        {"role": "user", "content": user_text.strip()},
    ]
    prompt = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )
    inputs = tokenizer(
        prompt,
        return_tensors="pt",
        truncation=True,
        max_length=MAX_INPUT_TOKENS,
    )

    started = time.perf_counter()
    import torch
    with torch.inference_mode():
        output = model.generate(
            **inputs,
            max_new_tokens=MAX_NEW_TOKENS[mode],
            do_sample=False,
            repetition_penalty=1.05,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )
    elapsed = time.perf_counter() - started

    input_length = inputs["input_ids"].shape[1]
    generated_tokens = output[0][input_length:]
    response = tokenizer.decode(generated_tokens, skip_special_tokens=True).strip()
    if not response:
        raise RuntimeError(
            "The local model returned an empty response. Try a shorter prompt."
        )
    return response, elapsed, len(generated_tokens)


# -------------------- CODE EXTRACTION AND VALIDATION --------------------

def extract_code(response: str) -> str:
    """Extract the first fenced code block, or return the full response."""
    response = (response or "").strip()
    match = re.search(
        r"```(?:[A-Za-z0-9_+.#-]*)\s*\n?(.*?)```",
        response,
        flags=re.S,
    )
    if match:
        return match.group(1).strip()
    return response


def validate_python(code: str):
    if not code or not code.strip():
        return False, "No code was generated."
    try:
        tree = ast.parse(code)
        return True, "Python syntax is valid.", tree
    except SyntaxError as exc:
        return False, f"Syntax error on line {exc.lineno}: {exc.msg}", None


def find_incomplete_stubs(code: str):
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return []
    incomplete = []
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            if len(node.body) == 1:
                statement = node.body[0]
                if isinstance(statement, ast.Pass):
                    incomplete.append(node.name)
                elif (
                    isinstance(statement, ast.Expr)
                    and isinstance(statement.value, ast.Constant)
                    and statement.value.value is Ellipsis
                ):
                    incomplete.append(node.name)
    return incomplete


def validate_output(code: str):
    valid, message, _ = validate_python(code)
    if not valid:
        return False, message
    stubs = find_incomplete_stubs(code)
    if stubs:
        return False, "Incomplete function bodies detected: " + ", ".join(stubs)
    return True, "Python syntax is valid; no empty function stubs were detected."


def static_python_review(code: str):
    """Small deterministic checks to supplement, not replace, model review."""
    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        return [f"Syntax error on line {exc.lineno}: {exc.msg}"]

    findings = []

    class Visitor(ast.NodeVisitor):
        def visit_Call(self, node):
            if isinstance(node.func, ast.Name) and node.func.id in {"eval", "exec"}:
                findings.append(
                    f"Line {node.lineno}: {node.func.id}() can execute dynamically supplied code."
                )
            self.generic_visit(node)

        def visit_ExceptHandler(self, node):
            if node.type is None:
                findings.append(
                    f"Line {node.lineno}: bare except may hide unexpected errors."
                )
            self.generic_visit(node)

        def visit_Subscript(self, node):
            if (
                isinstance(node.slice, ast.Constant)
                and node.slice.value == "id"
            ):
                findings.append(
                    f"Line {node.lineno}: direct ['id'] access may raise KeyError."
                )
            self.generic_visit(node)

    Visitor().visit(tree)
    return findings


# -------------------- OPTIONAL PYTHON RUNTIME TEST --------------------

SAFE_IMPORTS = {
    "math", "statistics", "collections", "itertools", "functools",
    "operator", "re", "json", "decimal", "fractions", "datetime",
    "time", "random", "string", "heapq", "bisect", "typing",
}
BLOCKED_CALLS = {"open", "eval", "exec", "compile", "input", "__import__"}
BLOCKED_MODULES = {
    "os", "sys", "subprocess", "socket", "requests", "urllib", "http",
    "pathlib", "shutil", "glob", "tempfile", "ctypes", "multiprocessing",
    "threading",
}


def runtime_safety_check(source: str):
    try:
        tree = ast.parse(source)
    except SyntaxError as exc:
        return False, f"Syntax error on line {exc.lineno}: {exc.msg}"

    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            if isinstance(node, ast.Import):
                modules = [alias.name.split(".")[0] for alias in node.names]
            else:
                modules = [(node.module or "").split(".")[0]]
            for module in modules:
                if module in BLOCKED_MODULES or module not in SAFE_IMPORTS:
                    return False, f"Execution blocked: import of '{module}' is not allowed."
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id in BLOCKED_CALLS:
                return False, f"Execution blocked: call to {node.func.id}() is not allowed."
        elif isinstance(node, ast.Attribute) and node.attr.startswith("__"):
            return False, "Execution blocked: dunder attribute access is not allowed."
        elif isinstance(node, ast.Name) and node.id in {
            "globals", "locals", "vars", "breakpoint"
        }:
            return False, f"Execution blocked: use of {node.id} is not allowed."
    return True, "Passed the conservative static safety check."


def run_python_restricted(source: str, timeout_seconds: int = 4):
    """
    Convenience test runner only. The AST checks and timeout are NOT a secure
    operating-system sandbox. Do not execute code from untrusted sources.
    """
    safe, message = runtime_safety_check(source)
    if not safe:
        return {
            "status": "blocked", "message": message, "stdout": "", "stderr": ""
        }

    with tempfile.TemporaryDirectory(prefix="codefix_test_") as temp_dir:
        script = Path(temp_dir) / "generated_test.py"
        script.write_text(source, encoding="utf-8")
        env = {
            "PATH": os.environ.get("PATH", ""),
            "PYTHONIOENCODING": "utf-8",
            "PYTHONUTF8": "1",
        }
        try:
            completed = subprocess.run(
                [sys.executable, "-I", str(script)],
                cwd=temp_dir,
                env=env,
                capture_output=True,
                text=True,
                timeout=timeout_seconds,
                check=False,
            )
            return {
                "status": "passed" if completed.returncode == 0 else "failed",
                "message": f"Program exited with return code {completed.returncode}.",
                "stdout": completed.stdout[-10000:],
                "stderr": completed.stderr[-10000:],
            }
        except subprocess.TimeoutExpired:
            return {
                "status": "timeout",
                "message": f"Execution stopped after {timeout_seconds} seconds.",
                "stdout": "",
                "stderr": "",
            }


# -------------------- SESSION STATE --------------------

if "codefix_result" not in st.session_state:
    st.session_state.codefix_result = None
if "codefix_prompt" not in st.session_state:
    st.session_state.codefix_prompt = ""
if "codefix_mode" not in st.session_state:
    st.session_state.codefix_mode = ""


# -------------------- SIDEBAR AND HEADER --------------------

st.markdown(
    '<div class="main-title">⚡ CodeFix AI</div>',
    unsafe_allow_html=True,
)
st.markdown(
    '<div class="subtitle">Context-Aware Code Analysis and Automated Repair '
    'Using Fine-Tuned Small Language Models</div>',
    unsafe_allow_html=True,
)

with st.sidebar:
    st.title("⚡ CodeFix AI")
    st.markdown("---")
    mode = st.radio(
        "Select Workspace",
        [
            "Debug & Repair",
            "Code Review",
            "Code Generation",
            "Code Optimization",
        ],
    )
    st.markdown("---")
    st.subheader("Inference Engine")
    st.success("Fine-tuned local Qwen model")
    st.caption("Qwen2.5-Coder-0.5B-Instruct + QLoRA adapter")
    st.caption(f"Adapter: {ADAPTER_DIR.relative_to(PROJECT_DIR)}")
    st.caption("Device: CPU")
    st.markdown("---")
    st.subheader("Research Configuration")
    st.write("PEFT / LoRA adapter")
    st.write("Greedy decoding for repeatable outputs")
    st.write("AST syntax validation for Python")
    st.markdown("---")
    st.caption("CodeFix AI | Academic Project 2026")

# -------------------- DASHBOARD --------------------

metric1, metric2, metric3 = st.columns(3)
metric1.metric("Primary Engine", "Local Qwen")
metric2.metric("Research Model", "Qwen 0.5B + LoRA")
metric3.metric("Inference Device", "CPU")
st.markdown("---")

# -------------------- INPUT --------------------

st.subheader(mode)
st.info(
    "Enter a programming request or paste source code. CodeFix AI uses your "
    "fine-tuned local Qwen adapter. Python syntax is checked after generation. "
    "Runtime testing is optional and requires your confirmation."
)

user_text = st.text_area(
    "Your code or programming request",
    value=EXAMPLES[mode],
    height=280,
    key="codefix_user_input",
)

run_button = st.button(
    "⚡ Run CodeFix AI",
    type="primary",
    use_container_width=True,
)

# -------------------- GENERATE --------------------

if run_button:
    if not user_text.strip():
        st.warning("Please enter code or a programming request.")
    else:
        try:
            with st.spinner(
                "Loading the fine-tuned Qwen model (first run may take longer) "
                "and generating your result..."
            ):
                raw_response, elapsed, token_count = call_local_model(user_text, mode)

            if mode == "Code Review":
                display_text = raw_response
                code = ""
                valid = True
                validation_message = "Review response generated."
            else:
                code = extract_code(raw_response)
                display_text = code
                valid, validation_message = validate_output(code)

            result = {
                "text": display_text,
                "raw_text": raw_response,
                "code": code,
                "elapsed": elapsed,
                "tokens": token_count,
                "model": BASE_MODEL_ID + " + fine-tuned LoRA adapter",
                "valid": valid,
                "validation": validation_message,
                "mode": mode,
            }
            st.session_state.codefix_result = result
            st.session_state.codefix_prompt = user_text
            st.session_state.codefix_mode = mode

        except Exception as exc:
            st.error("CodeFix AI could not complete the request.")
            st.exception(exc)

# -------------------- DISPLAY LATEST RESULT --------------------

result = st.session_state.get("codefix_result")
if result and st.session_state.get("codefix_mode") == mode:
    st.markdown("---")
    st.subheader("CodeFix AI Output")

    if mode == "Code Review":
        st.markdown(result["text"])
        local_findings = static_python_review(user_text)
        if local_findings:
            with st.expander("Additional deterministic Python checks"):
                for finding in local_findings:
                    st.warning(finding)
        download_data = result["text"]
        download_name = "codefix_review.md"
        download_mime = "text/markdown"
    else:
        st.code(result["code"], language="python")
        if result["valid"]:
            st.success(result["validation"])
        else:
            st.warning(result["validation"])

        download_data = result["code"]
        download_name = {
            "Debug & Repair": "codefix_repaired.py",
            "Code Generation": "codefix_generated.py",
            "Code Optimization": "codefix_optimized.py",
        }.get(mode, "codefix_output.py")
        download_mime = "text/x-python"

        st.markdown("#### Optional runtime check")
        st.warning(
            "Only run code you have reviewed and trust. This runner uses a temporary "
            "folder and timeout, but it is NOT a complete OS-level security sandbox."
        )
        confirm_run = st.checkbox(
            "I have reviewed this code and want to execute it in the restricted test runner.",
            key="confirm_runtime_execution",
        )
        if confirm_run:
            runtime_result = run_python_restricted(result["code"])
            if runtime_result["status"] == "passed":
                st.success(runtime_result["message"])
            elif runtime_result["status"] == "blocked":
                st.warning(runtime_result["message"])
            elif runtime_result["status"] == "timeout":
                st.warning(runtime_result["message"])
            else:
                st.error(runtime_result["message"])
            if runtime_result["stdout"]:
                st.text_area(
                    "Program output",
                    runtime_result["stdout"],
                    height=130,
                    key="runtime_stdout",
                )
            if runtime_result["stderr"]:
                st.text_area(
                    "Runtime errors",
                    runtime_result["stderr"],
                    height=130,
                    key="runtime_stderr",
                )

    st.download_button(
        "⬇ Download output",
        data=download_data,
        file_name=download_name,
        mime=download_mime,
        use_container_width=True,
    )

    col_a, col_b, col_c = st.columns(3)
    col_a.metric("Processing Time", f'{result["elapsed"]:.2f} seconds')
    col_b.metric("Generated Tokens", result["tokens"])
    col_c.metric("Model", "Qwen2.5-Coder-0.5B")

    st.caption(
        "Syntax validation does not prove functional correctness. Review and test "
        "generated code before using it. Local CPU inference time depends on prompt "
        "length and available system resources."
    )
    with st.expander("View raw model response"):
        st.text(result["raw_text"])

# -------------------- FOOTER --------------------

st.markdown("---")
st.caption(
    "CodeFix AI | Fine-tuned Qwen2.5-Coder-0.5B | QLoRA / PEFT | "
    "Local CPU inference | Python AST validation"
)
