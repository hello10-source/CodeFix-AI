import ast
import os
import re
import time
import subprocess
import sys
import tempfile
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv
from groq import Groq

# -------------------- CONFIG --------------------

st.set_page_config(page_title="CodeFix AI", page_icon="⚡", layout="wide")

PROJECT_DIR = Path(__file__).resolve().parents[1]
load_dotenv(PROJECT_DIR / ".env")

DEFAULT_MODEL = "qwen/qwen3.8-27b"
FAST_MODEL = "openai/gpt-oss-20b"
LOCAL_MODEL_ID = "local_finetuned"
LOCAL_BASE_MODEL = "Qwen/Qwen2.5-Coder-0.5B-Instruct"
LOCAL_ADAPTER_DIR = (
    PROJECT_DIR / "models" / "fine_tuned_model" / "checkpoint_epoch_1"
)

MODEL_CHOICES = {
    "Fine-tuned local model — Qwen2.5-Coder-0.5B": LOCAL_MODEL_ID,
    "Cloud — Qwen 3.8 27B (Groq)": DEFAULT_MODEL,
    "Cloud — GPT OSS 20B (Groq)": FAST_MODEL,
}

LOCAL_MAX_TOKENS = {
    "Debug & Repair": 256,
    "Code Review": 256,
    "Code Generation": 320,
    "Code Optimization": 256,
}

# Groq account currently reports a 1,000 output-tokens-per-minute limit
# for the selected Qwen model. Keep each request below that ceiling.
MAX_TOKENS = {
    "Debug & Repair": 750,
    "Code Review": 650,
    "Code Generation": 850,
    "Code Optimization": 750,
}

# -------------------- STYLE --------------------

st.markdown("""
<style>
.stApp {background:#0b1020;color:#f1f5f9;}
.block-container {max-width:1280px;padding-top:1.8rem;padding-bottom:2rem;}
.main-title {font-size:42px;font-weight:850;color:#f8fafc;}
.subtitle {color:#94a3b8;font-size:17px;margin-bottom:18px;}
div[data-testid="stMetric"] {background:#111a2e;border:1px solid #25324b;padding:14px;border-radius:12px;}
.stButton button[kind="primary"] {border-radius:10px;font-weight:700;}
</style>
""", unsafe_allow_html=True)

# -------------------- API CLIENT --------------------

def get_client():
    api_key = os.getenv("GROQ_API_KEY", "").strip()
    if not api_key or api_key == "your_actual_groq_key_here":
        raise RuntimeError(
            "Groq API key not found. Add GROQ_API_KEY=your_key to the .env "
            "file in the main CodeFix_AI project folder, then restart Streamlit."
        )
    return Groq(api_key=api_key, timeout=90.0, max_retries=1)


# -------------------- OUTPUT / VALIDATION HELPERS --------------------

def extract_code(text: str) -> str:
    """Prefer a fenced code block, otherwise remove common prose wrappers."""
    text = (text or "").strip()
    match = re.search(r"```([A-Za-z0-9_+.#-]*)\s*\n?(.*?)```", text, flags=re.I | re.S)
    if match:
        return match.group(2).strip()

    text = re.sub(r"^```(?:python|py)?\s*", "", text, flags=re.I)
    text = re.sub(r"\s*```$", "", text)
    markers = [
        "\nExplanation:",
        "\nHere is the explanation",
        "\nNote:",
        "\n```",
    ]
    for marker in markers:
        pos = text.find(marker)
        if pos >= 0:
            text = text[:pos].rstrip()
    return text.strip()


def validate_python(code: str):
    if not code or not code.strip():
        return False, "No code was generated."
    try:
        tree = ast.parse(code)
        return True, "Python syntax is valid.", tree
    except SyntaxError as exc:
        return False, f"Syntax error on line {exc.lineno}: {exc.msg}", None


def find_incomplete_stubs(code: str):
    """Detect function bodies containing only pass, ellipsis, or a TODO placeholder."""
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return []
    incomplete = []
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            body = node.body
            if len(body) == 1 and (
                isinstance(body[0], ast.Pass)
                or (isinstance(body[0], ast.Expr) and isinstance(body[0].value, ast.Constant)
                    and body[0].value.value is Ellipsis)
            ):
                incomplete.append(node.name)
    return incomplete


def detect_language(request_text: str):
    text = request_text.lower()
    choices = [
        ("python", r"\bpython\b"), ("java", r"\bjava\b"),
        ("javascript", r"\b(javascript|node\.js)\b"),
        ("typescript", r"\btypescript\b"), ("c++", r"\bc\+\+\b"),
        ("c", r"\blanguage c\b|\bin c\b"), ("csharp", r"\b(c#|csharp)\b"),
        ("go", r"\bgolang\b|\blanguage go\b"), ("rust", r"\brust\b"),
        ("sql", r"\bsql\b"), ("html", r"\bhtml\b"),
        ("css", r"\bcss\b"),
    ]
    for language, pattern in choices:
        if re.search(pattern, text):
            return language
    return "python"


def validate_generated_code(code: str, language="python"):
    if language != "python":
        if not code or not code.strip():
            return False, "No code was generated."
        return True, f"Output received for {language}; Python AST validation is not applicable. Review and run it with the appropriate compiler/runtime."

    valid, message, tree = validate_python(code)
    if not valid:
        return False, message
    incomplete = find_incomplete_stubs(code)
    if incomplete:
        return False, "Incomplete function bodies detected: " + ", ".join(incomplete)
    if tree and not any(
        isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
        for node in tree.body
    ) and len(code.splitlines()) < 2:
        return False, "The response appears incomplete or too short."
    return True, "Python syntax is valid and no empty function stubs were detected."


# -------------------- PROMPTS --------------------

SYSTEM_PROMPTS = {
    "Debug & Repair": """You are CodeFix AI, a careful senior software engineer.
Inspect the user's supplied source code and repair the actual defects.
Preserve the original language, public function names, interfaces, and intended behavior unless a change is required to fix a bug.
Return the COMPLETE corrected program, not a fragment. Do not omit unchanged code.
Do not invent requirements. If the language is not Python, return code in the user's language.
Return one code block and no long explanation.""",

    "Code Generation": """You are CodeFix AI, an expert software engineer.
Translate the user's requirements into a complete, working implementation.
Read every requirement. Implement every requested function; never leave pass, TODO, ellipsis, or placeholder bodies.
Define and initialize variables before use. Ensure function signatures match every call.
Handle empty inputs and important edge cases. Include imports, a main section, and sample usage when useful.
Do not duplicate sample data or duplicate program sections.
Respect the programming language requested by the user. If none is specified, use Python.
Return one complete program in a single code block. Do not return a skeleton or explanation instead of implementation.""",

    "Code Review": """You are CodeFix AI, a senior code reviewer.
Review the user's code for correctness, edge cases, security, performance, readability, and maintainability.
Do not invent defects. Explain each finding with the relevant function or line when possible.
Separate definite bugs from possible risks. Give concrete recommendations.
If helpful, include a complete improved version. Respect the language of the submitted code.""",

    "Code Optimization": """You are CodeFix AI, a senior performance engineer.
Optimize the user's program while preserving its intended behavior, public interfaces, inputs, and outputs.
Avoid speculative micro-optimizations. Explain important trade-offs briefly.
Return the COMPLETE optimized program, not a fragment, and respect the user's programming language.""",
}


@st.cache_resource(show_spinner="Loading fine-tuned Qwen model on CPU...")
def load_local_model():
    """Load the Qwen base model and the project's trained LoRA adapter."""
    if not LOCAL_ADAPTER_DIR.exists():
        raise FileNotFoundError(
            f"Fine-tuned adapter folder not found: {LOCAL_ADAPTER_DIR}"
        )

    # Lazy imports keep cloud-only use possible without the local-model packages.
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from peft import PeftModel

    torch.set_num_threads(min(4, os.cpu_count() or 4))
    tokenizer = AutoTokenizer.from_pretrained(LOCAL_BASE_MODEL)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    base_model = AutoModelForCausalLM.from_pretrained(
        LOCAL_BASE_MODEL,
        torch_dtype=torch.float32,
        low_cpu_mem_usage=False,
    )
    model = PeftModel.from_pretrained(base_model, str(LOCAL_ADAPTER_DIR))
    model.to("cpu")
    model.eval()
    return tokenizer, model


def call_local_model(user_text, mode, existing_code=None):
    """Run local fine-tuned Qwen inference; compatible with the Groq return shape."""
    import torch

    tokenizer, model = load_local_model()
    system_prompt = SYSTEM_PROMPTS[mode]

    if existing_code:
        system_prompt = (
            "Continue the incomplete response below. Return ONLY the exact text "
            "that should be appended. Do not restart or repeat previous code. "
            "Preserve syntax and indentation. Finish the requested program.\\n\\n"
            "Original request:\\n" + user_text.strip()
            + "\\n\\nPartial response (append after its final character):\\n"
            + existing_code[-10000:]
        )

    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_text.strip()},
    ]
    prompt = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    inputs = tokenizer(
        prompt,
        return_tensors="pt",
        truncation=True,
        max_length=3072,
    )

    max_new_tokens = LOCAL_MAX_TOKENS[mode]
    started = time.perf_counter()
    with torch.inference_mode():
        generated = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            repetition_penalty=1.05,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
            use_cache=True,
        )
    elapsed = time.perf_counter() - started
    new_tokens = generated[0, inputs["input_ids"].shape[1]:]
    response = tokenizer.decode(new_tokens, skip_special_tokens=True).strip()
    finish_reason = "length" if len(new_tokens) >= max_new_tokens else "stop"
    return response, elapsed, None, finish_reason


def call_model(user_text, mode, model_id, existing_code=None):
    if model_id == LOCAL_MODEL_ID:
        return call_local_model(user_text, mode, existing_code=existing_code)
    return call_groq(user_text, mode, model_id, existing_code=existing_code)


def call_groq(user_text, mode, model_id, existing_code=None):
    client = get_client()
    system_prompt = SYSTEM_PROMPTS[mode]

    if existing_code:
        system_prompt = (
            "You are completing a Python/code response that was cut off by an output limit. "
            "Your task is to return ONLY the exact text that must be appended to the end of the partial output. "
            "The partial output may end in the middle of a line, string, tuple, expression, or indented block. "
            "First finish that exact unfinished line/expression, preserving syntax and indentation. "
            "Then finish all remaining required code. Do not restart the program, do not repeat prior code, "
            "do not add markdown fences or explanations. If the partial output ends after a complete line, "
            "continue with the next required line.\n\n"
            "Original user request:\n" + user_text.strip() +
            "\n\nPARTIAL OUTPUT (append after its final character):\n" + existing_code[-14000:]
        )

    started = time.perf_counter()
    completion = client.chat.completions.create(
        model=model_id,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_text.strip()},
        ],
        temperature=0.1 if mode != "Code Review" else 0.15,
        max_completion_tokens=MAX_TOKENS[mode],
        stream=False,
    )
    elapsed = time.perf_counter() - started
    response = completion.choices[0].message.content or ""
    choice = completion.choices[0]
    finish_reason = getattr(choice, "finish_reason", None)
    return response.strip(), elapsed, completion, finish_reason


def output_looks_truncated(code: str, finish_reason=None):
    if finish_reason == "length":
        return True
    stripped = (code or "").rstrip()
    if not stripped:
        return True
    # Common signs of a response cut off mid-statement or mid-block.
    if stripped.endswith(("(", "[", "{", "=", ",", ".", "+", "-", "*", "/", "\\\\", ":", "->")):
        return True
    if stripped.count("```") % 2 == 1:
        return True
    return False


def generate_response(user_text, mode, model_id):
    raw_text, elapsed, completion, finish_reason = call_model(user_text, mode, model_id)
    code = extract_code(raw_text) if mode != "Code Review" else raw_text
    valid = True
    validation_message = "Review response generated."
    if mode in ("Code Generation", "Debug & Repair", "Code Optimization"):
        valid, validation_message = validate_generated_code(code)
        if output_looks_truncated(code, finish_reason):
            valid = False
            validation_message = "The model response appears truncated or reached its output-token limit."
    return {
        "text": code,
        "raw_text": raw_text,
        "elapsed": elapsed,
        "validation": validation_message,
        "valid": valid,
        "finish_reason": finish_reason,
        "model": model_id,
        "usage": getattr(completion, "usage", None),
        "needs_continuation": (
            mode in ("Code Generation", "Debug & Repair", "Code Optimization")
            and (not valid or output_looks_truncated(code, finish_reason))
        ),
        "continuation_count": 0,
    }


def _remove_code_fence_wrappers(text):
    text = (text or "").strip("\r\n")
    text = re.sub(r"^\s*```(?:python|py)?\s*\r?\n?", "", text, flags=re.I)
    text = re.sub(r"\r?\n?```\s*$", "", text)
    return text


def _join_continuation(previous, continuation):
    """Join a model continuation without concatenating a new statement onto a colon."""
    previous = previous or ""
    continuation = _remove_code_fence_wrappers(continuation or "")
    if not continuation.strip():
        return previous

    # If the continuation is a complete, valid replacement program, prefer it.
    candidate = continuation.strip()
    is_full_program = (
        validate_generated_code(candidate)[0]
        and bool(re.search(r"(?m)^(class|def|async def)\s+", candidate))
    )
    if is_full_program:
        return candidate

    # Remove exact repeated overlap between the end of the first answer and
    # the beginning of the continuation.
    max_overlap = min(len(previous), len(continuation), 6000)
    overlap = 0
    for size in range(max_overlap, 0, -1):
        if previous.endswith(continuation[:size]):
            overlap = size
            break
    if overlap:
        continuation = continuation[overlap:]

    if not continuation:
        return previous

    # A colon at the end of a Python line opens a suite. A following statement
    # must begin on a new, indented line (e.g. `def f():` then `while True:`).
    prev_line = previous.rstrip().splitlines()[-1] if previous.rstrip() else ""
    next_text = continuation.lstrip("\r\n")
    if prev_line.rstrip().endswith(":"):
        base_indent = len(prev_line) - len(prev_line.lstrip(" "))
        continuation = "\n" + (" " * (base_indent + 4)) + next_text
    elif previous and not previous.endswith(("\n", "\r")):
        # Preserve same-line completion only when the previous line clearly
        # ends mid-expression/token. Otherwise start a fresh source line.
        last = previous.rstrip()
        continuation_first = next_text[:1]
        mid_expression = last.endswith((
            "(", "[", "{", "=", ".", "+", "-", "*", "/", "\\",
        )) or last.endswith(("'", '"'))
        if mid_expression and continuation_first not in ("\n", "\r"):
            continuation = next_text
        else:
            continuation = "\n" + next_text
    else:
        continuation = continuation.lstrip("\r\n")

    return previous + continuation


def continue_response(user_text, mode, model_id, previous_code):
    raw_text, elapsed, completion, finish_reason = call_model(
        user_text, mode, model_id, existing_code=previous_code
    )
    combined = _join_continuation(previous_code, raw_text)
    valid, validation_message = validate_generated_code(combined)
    if output_looks_truncated(combined, finish_reason):
        valid = False
        validation_message = "The continued response may still be truncated. Continue again or review the final lines."
    prior_result = st.session_state.get("codefix_result") or {}
    total_elapsed = float(prior_result.get("elapsed", 0)) + elapsed
    return {
        "text": combined,
        "raw_text": raw_text,
        "elapsed": total_elapsed,
        "last_request_elapsed": elapsed,
        "validation": validation_message,
        "valid": valid,
        "finish_reason": finish_reason,
        "model": model_id,
        "usage": getattr(completion, "usage", None),
        "needs_continuation": not valid or output_looks_truncated(combined, finish_reason),
        "continuation_count": int(prior_result.get("continuation_count", 0)) + 1,
    }


# -------------------- OPTIONAL DETERMINISTIC PYTHON CHECKS --------------------

def static_python_review(code):
    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        return [f"Syntax error on line {exc.lineno}: {exc.msg}"]

    findings = []

    class Visitor(ast.NodeVisitor):
        def visit_Call(self, node):
            if isinstance(node.func, ast.Name) and node.func.id == "eval":
                findings.append(f"Line {node.lineno}: eval() can execute untrusted expressions.")
            self.generic_visit(node)

        def visit_ExceptHandler(self, node):
            if node.type is None:
                findings.append(f"Line {node.lineno}: bare except may hide unexpected errors.")
            self.generic_visit(node)

        def visit_Subscript(self, node):
            if isinstance(node.slice, ast.Constant) and node.slice.value == "id":
                findings.append(f"Line {node.lineno}: direct ['id'] access may raise KeyError.")
            self.generic_visit(node)

    Visitor().visit(tree)
    return findings


# -------------------- CONTROLLED RUNTIME TESTING --------------------

SAFE_IMPORT_ROOTS = {
    "math", "statistics", "collections", "itertools", "functools",
    "operator", "re", "json", "decimal", "fractions", "datetime",
    "time", "random", "string", "heapq", "bisect", "typing",
}

BLOCKED_CALLS = {"open", "eval", "exec", "compile", "input", "__import__"}
BLOCKED_MODULES = {
    "os", "sys", "subprocess", "socket", "requests", "urllib",
    "http", "ftplib", "pathlib", "shutil", "glob", "tempfile",
    "ctypes", "multiprocessing", "threading",
}

def runtime_safety_check(source):
    """Conservative AST gate; this is not a complete security sandbox."""
    try:
        tree = ast.parse(source)
    except SyntaxError as exc:
        return False, f"Syntax error on line {exc.lineno}: {exc.msg}"

    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            names = [alias.name.split(".")[0] for alias in node.names] if isinstance(node, ast.Import) else [(node.module or "").split(".")[0]]
            for name in names:
                if name in BLOCKED_MODULES or name not in SAFE_IMPORT_ROOTS:
                    return False, f"Execution blocked: import of '{name}' is not allowed by the restricted test runner."
        if isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id in BLOCKED_CALLS:
                return False, f"Execution blocked: call to '{node.func.id}()' is not allowed."
        if isinstance(node, ast.Attribute) and node.attr.startswith("__"):
            return False, "Execution blocked: dunder attribute access is not allowed."
        if isinstance(node, ast.Name) and node.id in {"globals", "locals", "vars", "breakpoint"}:
            return False, f"Execution blocked: use of '{node.id}' is not allowed."
    return True, "Passed the conservative static safety gate."


def run_python_restricted(source, timeout_seconds=4):
    """Run Python in a temporary working directory with a timeout.

    This reduces accidental risk but is NOT an OS-level security sandbox.
    Do not run code from untrusted people or sensitive environments.
    """
    safe, message = runtime_safety_check(source)
    if not safe:
        return {"status": "blocked", "message": message, "stdout": "", "stderr": ""}

    with tempfile.TemporaryDirectory(prefix="codefix_test_") as temp_dir:
        script_path = Path(temp_dir) / "generated_test.py"
        script_path.write_text(source, encoding="utf-8")
        env = {
            "PATH": os.environ.get("PATH", ""),
            "PYTHONIOENCODING": "utf-8",
            "PYTHONUTF8": "1",
        }
        try:
            result = subprocess.run(
                [sys.executable, "-I", str(script_path)],
                cwd=temp_dir,
                env=env,
                capture_output=True,
                text=True,
                timeout=timeout_seconds,
                check=False,
            )
            return {
                "status": "passed" if result.returncode == 0 else "failed",
                "message": f"Program exited with return code {result.returncode}.",
                "stdout": result.stdout[-12000:],
                "stderr": result.stderr[-12000:],
            }
        except subprocess.TimeoutExpired as exc:
            return {
                "status": "timeout",
                "message": f"Execution stopped after {timeout_seconds} seconds.",
                "stdout": (exc.stdout or "")[-12000:] if isinstance(exc.stdout, str) else "",
                "stderr": (exc.stderr or "")[-12000:] if isinstance(exc.stderr, str) else "",
            }


# -------------------- SIDEBAR / HEADER --------------------

st.markdown('<div class="main-title">⚡ CodeFix AI</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="subtitle">Context-Aware Code Analysis and Automated Repair</div>',
    unsafe_allow_html=True,
)

with st.sidebar:
    st.title("⚡ CodeFix AI")
    st.markdown("---")
    mode = st.radio(
        "Select Workspace",
        ["Debug & Repair", "Code Review", "Code Generation", "Code Optimization"],
    )
    st.markdown("---")
    st.subheader("Inference Model")
    model_label = st.selectbox("Choose model", list(MODEL_CHOICES.keys()), index=0)
    selected_model = MODEL_CHOICES[model_label]
    if selected_model == LOCAL_MODEL_ID:
        st.caption("Local CPU inference using your fine-tuned LoRA adapter.")
        st.caption("First run loads the base model and adapter; it may take a few minutes.")
    else:
        st.caption("Cloud inference via Groq API. Requires GROQ_API_KEY in .env.")
    st.markdown("---")
    st.subheader("Research Model")
    st.write("Qwen2.5-Coder-0.5B + fine-tuned QLoRA adapter")
    st.caption(f"Adapter location: {LOCAL_ADAPTER_DIR.relative_to(PROJECT_DIR)}")
    st.markdown("---")
    st.caption("CodeFix AI | Academic Project 2026")

# -------------------- DASHBOARD --------------------

m1, m2, m3 = st.columns(3)
m1.metric("Primary Engine", "Local Qwen" if selected_model == LOCAL_MODEL_ID else "Groq Cloud")
m2.metric("Research Model", "Qwen 0.5B + LoRA")
m3.metric("Generation", "CPU inference" if selected_model == LOCAL_MODEL_ID else "Cloud API")
st.markdown("---")

# -------------------- USER INPUT --------------------

st.subheader(mode)
st.info(
    "Enter a programming request or paste code. The app checks syntax and obvious incomplete output. "
    "If a long answer is cut off, you can request a continuation separately."
)

examples = {
    "Debug & Repair": """def divide(a, b):
    return a / b

print(divide(10, 0))""",
    "Code Review": """def get_user(users, user_id):
    for user in users:
        if user["id"] == user_id:
            return user""",
    "Code Generation": """Create a Python student records program with functions to add a student, calculate average marks, find the topper, and handle an empty student list. Include sample data and print the results.""",
    "Code Optimization": """def find_duplicates(items):
    duplicates = []
    for item in items:
        if items.count(item) > 1 and item not in duplicates:
            duplicates.append(item)
    return duplicates""",
}
user_text = st.text_area(
    "Your code or programming request",
    value=examples[mode],
    height=300,
    key="codefix_user_input",
)
run_button = st.button("⚡ Run CodeFix AI", type="primary", use_container_width=True)

if "codefix_result" not in st.session_state:
    st.session_state.codefix_result = None
if "codefix_prompt" not in st.session_state:
    st.session_state.codefix_prompt = ""
if "codefix_mode" not in st.session_state:
    st.session_state.codefix_mode = ""

# -------------------- RUN --------------------

if run_button:
    if not user_text.strip():
        st.warning("Please enter code or a programming request.")
    else:
        try:
            spinner_text = (
                "Loading/running fine-tuned Qwen locally..."
                if selected_model == LOCAL_MODEL_ID
                else "Connecting to Groq and processing your request..."
            )
            with st.spinner(spinner_text):
                result = generate_response(user_text, mode, selected_model)
            st.session_state.codefix_result = result
            st.session_state.codefix_prompt = user_text
            st.session_state.codefix_mode = mode

            st.markdown("---")
            st.subheader("CodeFix AI Output")

            if mode == "Code Review":
                st.markdown(result["text"] or "No review response was returned.")
                local_findings = static_python_review(user_text)
                if local_findings:
                    with st.expander("Additional local Python static checks"):
                        for finding in local_findings:
                            st.warning(finding)
            else:
                st.code(result["text"] or "# No code was returned", language=result.get("language", "python"))

                if result["valid"]:
                    st.success(result["validation"])
                else:
                    st.warning(result["validation"])

                if mode in ("Code Generation", "Debug & Repair", "Code Optimization"):
                    st.markdown("#### Optional runtime check")
                    st.warning(
                        "Only run code you trust. The runner uses a temporary folder, a short timeout, "
                        "and a conservative import/call filter, but it is NOT a complete security sandbox."
                    )
                    run_generated = st.checkbox(
                        "I have reviewed this code and want to execute it in the restricted test runner.",
                        key="confirm_runtime_execution",
                    )
                    if run_generated:
                        runtime_result = run_python_restricted(result["text"])
                        if runtime_result["status"] == "passed":
                            st.success(runtime_result["message"])
                        elif runtime_result["status"] == "blocked":
                            st.warning(runtime_result["message"])
                        elif runtime_result["status"] == "timeout":
                            st.warning(runtime_result["message"])
                        else:
                            st.error(runtime_result["message"])
                        if runtime_result["stdout"]:
                            st.text_area("Program output", runtime_result["stdout"], height=140)
                        if runtime_result["stderr"]:
                            st.text_area("Runtime errors", runtime_result["stderr"], height=140)

                file_name = {
                    "Debug & Repair": "codefix_repaired.py",
                    "Code Generation": "codefix_generated.py",
                    "Code Optimization": "codefix_optimized.py",
                }.get(mode, "codefix_output.py")

                if result["text"]:
                    st.download_button(
                        "⬇ Download output",
                        data=result["text"],
                        file_name=file_name,
                        mime="text/plain",
                        use_container_width=True,
                    )

            a, b = st.columns(2)
            a.metric("Processing Time", f'{result["elapsed"]:.2f} seconds')
            b.metric("Model Used", result["model"])

            st.caption(
                "Validation checks syntax and obvious empty function stubs. "
                "It does not prove runtime correctness. Review and test generated code before using it."
            )

        except Exception as exc:
            st.error("CodeFix AI could not complete the request.")
            error_text = str(exc)
            if selected_model != LOCAL_MODEL_ID and ("401" in error_text or "authentication" in error_text.lower()):
                st.error("The API key may be invalid. Create a new Groq key and update the .env file.")
            elif "429" in error_text or "rate limit" in error_text.lower() or "tokens per minute" in error_text.lower():
                st.error(
                    "Groq usage limit reached. This build limits each response to fit "
                    "the current output-token allowance. If this message continues, "
                    "wait for the limit window to reset or check your Groq account limits."
                )
            elif "model" in error_text.lower() and ("not found" in error_text.lower() or "decommission" in error_text.lower()):
                st.error("The selected model may not be available to your account. Choose the other model in the sidebar.")
            st.code(error_text)

# -------------------- CONTINUE INCOMPLETE OUTPUT --------------------

saved_result = st.session_state.get("codefix_result")
if (
    saved_result
    and st.session_state.get("codefix_mode") == mode
    and mode in ("Code Generation", "Debug & Repair", "Code Optimization")
    and saved_result.get("needs_continuation")
):
    st.warning(
        "The response may be incomplete. No automatic second request was sent, "
        "so the app avoids unexpectedly doubling latency or hitting account limits."
    )
    if st.button("Continue incomplete code", type="secondary", use_container_width=True):
        try:
            with st.spinner("Requesting only the missing continuation..."):
                continued = continue_response(
                    st.session_state.codefix_prompt,
                    mode,
                    selected_model,
                    saved_result["text"],
                )
            st.session_state.codefix_result = continued
            st.rerun()
        except Exception as exc:
            st.error("Continuation request failed.")
            st.code(str(exc))

# -------------------- PERSISTENT CONTINUED RESULT --------------------

if (
    saved_result
    and st.session_state.get("codefix_mode") == mode
    and not run_button
    and saved_result.get("raw_text") is not None
):
    st.markdown("---")
    st.subheader("Latest CodeFix AI Result")
    if mode == "Code Review":
        st.markdown(saved_result["text"])
    else:
        st.code(saved_result["text"], language="python")
        if saved_result.get("valid"):
            st.success(saved_result.get("validation", "Validation passed."))
        else:
            st.warning(saved_result.get("validation", "Validation needs attention."))
        if saved_result.get("text"):
            st.download_button(
                "⬇ Download latest output",
                data=saved_result["text"],
                file_name="codefix_latest_output.py",
                mime="text/plain",
                key="download_latest_continued",
                use_container_width=True,
            )
    st.metric("Latest request time", f'{saved_result.get("elapsed", 0):.2f} seconds')

# -------------------- FOOTER --------------------

st.markdown("---")
st.caption(
    "CodeFix AI | Fine-tuned Qwen local inference and optional Groq cloud inference"
)
