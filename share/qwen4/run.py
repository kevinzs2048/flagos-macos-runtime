"""Run the qualified Qwen4-MoE W4A8 CPU profile with the packaged environment."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import statistics
import sys
import time

DATA = Path(__file__).resolve().parent
parser = argparse.ArgumentParser(description=__doc__)
commands = parser.add_subparsers(dest="command", required=True)
for action in ("check", "bench", "serve"):
    sub = commands.add_parser(action)
    sub.add_argument("model", type=Path, help="complete local W4A8 + Smooth checkpoint")
    if action == "serve":
        sub.add_argument("--port", type=int, default=8000)
args = parser.parse_args()
model = args.model.resolve()
spec = json.loads((DATA / "checkpoint.json").read_text())
for name, attributes in spec.items():
    file = model / name
    if not file.is_file() or file.stat().st_size != attributes["bytes"]:
        sys.exit(f"Missing or unexpected checkpoint file: {file}")
    if "sha256" in attributes and hashlib.sha256(file.read_bytes()).hexdigest() != attributes["sha256"]:
        sys.exit(f"Checkpoint digest mismatch: {file}")
if args.command == "check":
    print("PASS: checkpoint metadata, Smooth, tokenizer and 13 shard sizes")
    sys.exit(0)

common = dict(tokenizer=str(model / "tokenizer-compat"), load_format="fl_qwen4_local",
              worker_cls="vllm_fl.worker.cpu_phase_worker.CPUPhaseWorker",
              dtype="bfloat16", max_model_len=1024, max_num_seqs=1, max_num_batched_tokens=512,
              enable_prefix_caching=False, enforce_eager=True, distributed_executor_backend="uni",
              kv_cache_memory_bytes=134217728, disable_log_stats=True, enable_chunked_prefill=True,
              generation_config="vllm")
if args.command == "serve":
    cli = [sys.executable, "-s", "-m", "vllm.entrypoints.cli.main", "serve", str(model),
           "--host", "127.0.0.1", "--port", str(args.port), "--served-model-name", "qwen4-moe"]
    for key, value in common.items():
        flag = key.replace("_", "-")
        if isinstance(value, bool):
            cli.append("--" + ("" if value else "no-") + flag)
        else:
            cli.extend(("--" + flag, str(value)))
    os.execv(sys.executable, cli)

from vllm import LLM, SamplingParams
from vllm.sampling_params import RequestOutputKind

llm = LLM(model=str(model), **common)
engine = llm.llm_engine
fixture = json.loads((DATA / "bench-input.json").read_text())
rates = []
for phase in ("warmup", "r1", "r2", "r3"):
    params = SamplingParams(temperature=0, max_tokens=128, ignore_eos=True,
                            output_kind=RequestOutputKind.DELTA)
    ids, arrivals = [], []
    start = time.perf_counter()
    engine.add_request(phase, {"prompt_token_ids": fixture["input_ids"]}, params)
    while engine.has_unfinished_requests():
        for response in engine.step():
            for output in response.outputs:
                if output.token_ids:
                    if len(output.token_ids) != 1:
                        raise RuntimeError("Expected one output token per engine step")
                    ids.extend(output.token_ids)
                    arrivals.append(time.perf_counter() - start)
    if ids != fixture["output_ids"]:
        raise RuntimeError(f"{phase}: greedy output differs from the W4A8 reference")
    pp = 512 / arrivals[0]
    tg = 127 / (arrivals[-1] - arrivals[0])
    print(json.dumps(dict(phase=phase, pp512=pp, tg128=tg, matched=128)), flush=True)
    if phase != "warmup":
        rates.append((pp, tg))
print(json.dumps(dict(phase="median", pp512=statistics.median(row[0] for row in rates),
                      tg128=statistics.median(row[1] for row in rates))), flush=True)
