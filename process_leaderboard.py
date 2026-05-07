#!/usr/bin/env python3
"""Process LLM-Perf Leaderboard data locally using the Space's logic."""
import os, sys, glob
import pandas as pd
import yaml

def process_quantizations(x):
    if x["config.backend.quantization_scheme"] == "bnb" and x.get("config.backend.quantization_config.load_in_4bit") is True:
        return "BnB.4bit"
    elif x["config.backend.quantization_scheme"] == "bnb" and x.get("config.backend.quantization_config.load_in_8bit") is True:
        return "BnB.8bit"
    elif x["config.backend.quantization_scheme"] == "gptq" and x.get("config.backend.quantization_config.bits") == 4:
        return "GPTQ.4bit"
    elif x["config.backend.quantization_scheme"] == "awq" and x.get("config.backend.quantization_config.bits") == 4:
        return "AWQ.4bit"
    elif x["config.backend.quantization_scheme"] == "torchao" and x.get("config.backend.quantization_config.quant_type") == "int4_weight_only":
        return "torchao.4bit"
    else:
        return "Unquantized"


def process_kernels(x):
    if x["config.backend.quantization_scheme"] == "gptq" and x.get("config.backend.quantization_config.version") == 1:
        return "GPTQ.ExllamaV1"
    elif x["config.backend.quantization_scheme"] == "gptq" and x.get("config.backend.quantization_config.version") == 2:
        return "GPTQ.ExllamaV2"
    elif x["config.backend.quantization_scheme"] == "awq" and x.get("config.backend.quantization_config.version") == "gemm":
        return "AWQ.GEMM"
    elif x["config.backend.quantization_scheme"] == "awq" and x.get("config.backend.quantization_config.version") == "gemv":
        return "AWQ.GEMV"
    else:
        return "No Kernel"


COLUMNS_MAPPING = {
    "config.name": "Experiment 🧪",
    "config.backend.model": "Model 🤗",
    "report.prefill.latency.p50": "Prefill (s)",
    "report.per_token.latency.p50": "Per Token (s)",
    "report.decode.throughput.value": "Decode (tokens/s)",
    "report.decode.efficiency.value": "Energy (tokens/kWh)",
    "config.backend.name": "Backend 🏭",
    "config.backend.torch_dtype": "Precision 📥",
    "quantization": "Quantization 🗜️",
    "attention": "Attention 👁️",
    "kernel": "Kernel ⚛️",
    "architecture": "Architecture 🏛️",
    "prefill+decode": "End-to-End (s)",
    "Average ⬆️": "Open LLM Score (%)",
    "#Params (B)": "Params (B)",
}
CUDA_COLUMNS_MAPPING = COLUMNS_MAPPING | {"report.decode.memory.max_allocated": "Memory (MB)"}
INTEL_COLUMNS_MAPPING = COLUMNS_MAPPING | {"report.decode.memory.max_ram": "Memory (MB)"}
SORTING_COLUMNS = ["Open LLM Score (%)", "Decode (tokens/s)", "Prefill (s)"]
SORTING_ASCENDING = [False, True, False]

DATA_DIR = os.path.expanduser("~/work/data")
OUT_DIR = os.path.expanduser("~/work/results")
os.makedirs(OUT_DIR, exist_ok=True)


def get_raw_local(machine, subsets, backends, hardware_type):
    dfs = []
    for subset in subsets:
        for backend in backends:
            path = f"{DATA_DIR}/perf-df-{backend}-{hardware_type}-{subset}-{machine}.csv"
            if not os.path.exists(path):
                print(f"  ! missing: {os.path.basename(path)}")
                continue
            try:
                df = pd.read_csv(path)
                if df.empty or len(df.columns) < 2:
                    print(f"  ! empty: {os.path.basename(path)}")
                    continue
                dfs.append(df)
                print(f"  + {os.path.basename(path)} ({len(df)} rows)")
            except Exception as e:
                print(f"  ! error {os.path.basename(path)}: {e}")
    if not dfs:
        return None
    perf_df = pd.concat(dfs, ignore_index=True)
    llm_df = pd.read_csv(f"{DATA_DIR}/llm-df.csv")
    return pd.merge(llm_df, perf_df, left_on="Model", right_on="config.backend.model")


def process(df, hardware_type):
    df = df.dropna(subset=["report.decode.latency.p50"]).copy()
    df["config.name"] = df["config.name"].str.replace("flash_attention_2", "fa2")
    df["prefill+decode"] = df["report.prefill.latency.p50"] + df["report.decode.latency.p50"]
    df["architecture"] = df["Architecture"]
    df["attention"] = (df["config.backend.attn_implementation"]
                       .str.replace("flash_attention_2", "FAv2")
                       .str.replace("eager", "Eager")
                       .str.replace("sdpa", "SDPA"))
    df["quantization"] = df.apply(process_quantizations, axis=1)
    df["kernel"] = df.apply(process_kernels, axis=1)
    df = df.round({
        "report.prefill.latency.p50": 3,
        "report.decode.latency.p50": 3,
        "report.decode.throughput.value": 3,
        "report.decode.efficiency.value": 3,
        "report.decode.memory.max_allocated": 3,
        "report.decode.memory.max_ram": 3,
        "Average ⬆️": 3,
        "prefill+decode": 3,
        "#Params (B)": 3,
    })
    mapping = CUDA_COLUMNS_MAPPING if hardware_type == "cuda" else INTEL_COLUMNS_MAPPING
    df = df[[c for c in mapping.keys() if c in df.columns]]
    df = df.rename(columns=mapping)
    sort_cols = [c for c in SORTING_COLUMNS if c in df.columns]
    sort_asc = [SORTING_ASCENDING[SORTING_COLUMNS.index(c)] for c in sort_cols]
    df = df.sort_values(by=sort_cols, ascending=sort_asc)
    return df


def main():
    with open(os.path.expanduser("~/work/space/hardware.yaml")) as f:
        configs = yaml.safe_load(f)
    summary = []
    for cfg in configs:
        machine = cfg["machine"]
        print(f"\n=== {machine} ({cfg['description']}) ===")
        raw = get_raw_local(machine, cfg["subsets"], cfg["backends"], cfg["hardware_type"])
        if raw is None or raw.empty:
            print(f"  no data for {machine}")
            continue
        processed = process(raw, cfg["hardware_type"])
        out = f"{OUT_DIR}/llm-perf-leaderboard-{machine}.csv"
        processed.to_csv(out, index=False)
        print(f"  wrote {out}: {len(processed)} rows, {len(processed.columns)} cols")
        summary.append({
            "machine": machine,
            "description": cfg["description"],
            "rows": len(processed),
            "file": os.path.basename(out),
        })
    pd.DataFrame(summary).to_csv(f"{OUT_DIR}/_summary.csv", index=False)
    print("\n=== Summary ===")
    print(pd.DataFrame(summary).to_string(index=False))


if __name__ == "__main__":
    main()
