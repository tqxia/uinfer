#!/usr/bin/env python3
"""Dev-only validation harness: HF PyTorch vs native uinfer.

Auto-dispatches by config.json `model_type` (currently `qwen3` and `qwen3_5`).
PyTorch is used ONLY here as the external numerical oracle; uinfer binaries link
neither PyTorch/LibTorch nor Python.

Policy:
  - Required: matched-input, matched-weight logit rel_l2 <= 5.0% and peak_rel <= 5.0%
  - Required: CUDA Graph vs non-graph decode logits bitwise identical
  - Also report drift from the original BF16 model for compressed weights.
  - Diagnostic: top-1 token agreement and greedy continuation match
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open
from transformers import AutoModelForCausalLM, AutoTokenizer, Qwen3_5ForCausalLM
from transformers.models.qwen3_5.modeling_qwen3_5 import (
    Qwen3_5TextConfig,
    Qwen3_5TextRotaryEmbedding,
)

REL_LIMIT = 0.05
DENOM_FLOOR = 1e-12


def load_hf_reference(model_dir: Path) -> tuple[str, torch.nn.Module, list[int]]:
    cfg_raw = json.loads((model_dir / "config.json").read_text())
    model_type = cfg_raw.get("model_type") or cfg_raw.get("text_config", {}).get("model_type")

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    if model_type in ("qwen3_5", "qwen3_5_text"):
        text_cfg = Qwen3_5TextConfig(**cfg_raw.get("text_config", cfg_raw))
        text_cfg._attn_implementation = "sdpa"
        with torch.device("meta"):
            model = Qwen3_5ForCausalLM(text_cfg)
        state = {}
        for sf in sorted(model_dir.glob("*.safetensors")):
            with safe_open(str(sf), framework="pt", device="cpu") as f:
                for k in f.keys():
                    if k.startswith("model.language_model."):
                        state["model." + k[len("model.language_model.") :]] = f.get_tensor(k)
                    elif k.startswith("model.") and not k.startswith("model.visual."):
                        state[k] = f.get_tensor(k)
                    elif k == "lm_head.weight":
                        state[k] = f.get_tensor(k)
        if text_cfg.tie_word_embeddings and "lm_head.weight" not in state:
            state["lm_head.weight"] = state["model.embed_tokens.weight"]
        model.load_state_dict(state, strict=True, assign=True)
        if text_cfg.tie_word_embeddings:
            model.lm_head.weight = model.model.embed_tokens.weight
        model.model.rotary_emb = Qwen3_5TextRotaryEmbedding(text_cfg)
        eos = [248044, 248046]
        return model_type, model.eval().requires_grad_(False).to("cuda"), eos

    if model_type == "qwen3":
        model = AutoModelForCausalLM.from_pretrained(
            str(model_dir),
            dtype=torch.bfloat16,
            attn_implementation="sdpa",
            local_files_only=True,
        )
        eos = [151645, 151643]
        return model_type, model.eval().requires_grad_(False).to("cuda"), eos

    raise ValueError(f"Unsupported model_type in validator: {model_type!r}")


@torch.no_grad()
def quantize_reference(model: torch.nn.Module, weight_format: str) -> None:
    """Independent PyTorch round trip for the transformer projections only."""
    limit = 448.0 if weight_format == "fp8" else 127.0
    for layer in model.model.layers.modules():
        if not isinstance(layer, torch.nn.Linear):
            continue
        w = layer.weight.float()
        peak = w.abs().amax(dim=1, keepdim=True)
        scale = peak / torch.full_like(peak, limit)
        scale[peak == 0] = 1.0
        scaled = w / scale
        if weight_format == "fp8":
            codes = scaled.clamp(-limit, limit).to(torch.float8_e4m3fn).float()
        else:
            codes = scaled.round().clamp(-limit, limit)
        layer.weight.copy_(codes * scale)


def teacher_references(model: torch.nn.Module, cases: list[dict]) -> dict:
    # All steps of a case use the same ordered slots. Share HF traces across
    # batches when both the prompt and forced continuation match.
    cache = {}
    refs = {}
    for case in cases:
        steps = case["steps"]
        rows = []
        for r in range(len(steps[0]["rows"])):
            chunks = [step["rows"][r] for step in steps]
            key = tuple(map(tuple, chunks))
            if key not in cache:
                cache[key] = run_hf_teacher_row(model, chunks)
            rows.append(cache[key])
        refs[case["name"]] = rows
    return refs


def metrics(actual: np.ndarray, ref: np.ndarray) -> dict:
    diff = actual.astype(np.float64) - ref.astype(np.float64)
    ref64 = ref.astype(np.float64)
    rel_l2 = float(np.linalg.norm(diff) / max(np.linalg.norm(ref64), DENOM_FLOOR))
    peak_rel = float(np.max(np.abs(diff)) / max(np.max(np.abs(ref64)), DENOM_FLOOR))
    max_abs = float(np.max(np.abs(diff)))
    finite = bool(np.isfinite(actual).all())
    return {
        "finite": finite,
        "rel_l2": rel_l2,
        "peak_rel": peak_rel,
        "max_abs": max_abs,
        "actual_top1": int(np.argmax(actual)),
        "ref_top1": int(np.argmax(ref)),
    }


def run_hf_teacher_row(model: torch.nn.Module, token_chunks: list[list[int]]) -> list[np.ndarray]:
    past = None
    out_logits = []
    with torch.no_grad():
        for chunk in token_chunks:
            inp = torch.tensor([chunk], dtype=torch.long, device="cuda")
            res = model(input_ids=inp, past_key_values=past, use_cache=True)
            past = res.past_key_values
            out_logits.append(res.logits[0, -1, :].float().cpu().numpy())
    return out_logits


def run_hf_greedy(
    model: torch.nn.Module, prompt: list[int], max_new_tokens: int, eos_ids: set[int]
) -> list[int]:
    past = None
    generated = []
    with torch.no_grad():
        inp = torch.tensor([prompt], dtype=torch.long, device="cuda")
        res = model(input_ids=inp, past_key_values=past, use_cache=True)
        past = res.past_key_values
        nxt = int(res.logits[0, -1, :].argmax().item())
        generated.append(nxt)
        while len(generated) < max_new_tokens and nxt not in eos_ids:
            inp = torch.tensor([[nxt]], dtype=torch.long, device="cuda")
            res = model(input_ids=inp, past_key_values=past, use_cache=True)
            past = res.past_key_values
            nxt = int(res.logits[0, -1, :].argmax().item())
            generated.append(nxt)
    return generated


def run_native(bin_path: Path, manifest: dict, out_dir: Path) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    mpath = out_dir / "manifest.json"
    manifest = dict(manifest, output_dir=str(out_dir))
    mpath.write_text(json.dumps(manifest, indent=2))
    proc = subprocess.run([str(bin_path), str(mpath)], capture_output=True, text=True)
    if proc.returncode != 0:
        print("NATIVE STDERR:\n", proc.stderr, file=sys.stderr)
        print("NATIVE STDOUT:\n", proc.stdout, file=sys.stderr)
        raise RuntimeError(f"uinfer_validate exited with {proc.returncode}")
    return json.loads((out_dir / "summary.json").read_text())


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", type=Path, required=True)
    ap.add_argument("--binary", type=Path, default=Path("target/release/uinfer_validate"))
    ap.add_argument("--work-dir", type=Path, default=Path("work/validation"))
    ap.add_argument("--weight-format", choices=("bf16", "fp8", "int8"), default="bf16")
    ap.add_argument("--check-batches", action="store_true",
                    help="Also validate batches 1, 2, 4 and 8 with 128 and 512 token prompts")
    args = ap.parse_args()

    print(f"Model dir : {args.model_dir}")
    print(f"Binary    : {args.binary}")

    tok = AutoTokenizer.from_pretrained(str(args.model_dir))
    model_type, hf, eos_ids = load_hf_reference(args.model_dir)
    print(f"Detected model_type: {model_type} | eos_ids: {eos_ids}")

    def encode_chat(user_msg: str) -> list[int]:
        text = tok.apply_chat_template(
            [{"role": "user", "content": user_msg}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        return tok.encode(text, add_special_tokens=False)

    p_short = encode_chat("Hi")
    p_capital = encode_chat("What is the capital of France? Answer in one short sentence.")
    p_math = encode_chat("Compute 17 * 23 and explain briefly.")
    # Diverse >600-token prose so both chunk boundaries (512 + tail) are well-conditioned
    # in BF16 (60x repeated identical sentences trigger ~27% HF eager-vs-SDPA BF16 drift
    # on Qwen3-0.6B at the mid-list chunk boundary).
    p_long = encode_chat(
        "Summarize the common themes in these historical notes:\n"
        "In the autumn of 1957, engineers gathered around a drafting table in Zurich to debate "
        "how hydraulic turbines could survive sudden snowmelt surges without fracturing cast-iron "
        "casings. Meanwhile, half a world away in Kyoto, ceramicists experimented with wood-ash "
        "glazes fired in climbing kilns where fluctuating oxygen levels turned pale clay into "
        "streaked amber and charcoal. Across marine biology stations along the North Atlantic, "
        "oceanographers recorded salinity gradients shifting with deep polar currents, carefully "
        "plotting temperature profiles on linen charts. Botanists cataloguing alpine mosses noticed "
        "that microclimates inside granite crevices sheltered spore colonies through dry summers. "
        "Historians studying medieval trade routes traced how Venetian glassmakers imported soda "
        "ash from Levantine ports and exported beads across caravans crossing desert oases. "
        "Astronomers adjusting brass micrometers tracked subtle perturbations in Jupiter's outer "
        "moons, comparing photographic plates taken decades apart under clear mountain skies. "
        "Architects designing acoustic concert halls balanced timber diffusers with suspended "
        "plaster canopies so cello harmonics carried warmly to the furthest balcony seats. "
        "Metallurgists testing nickel-chromium alloys observed how trace titanium additions slowed "
        "creep deformation inside high-pressure steam boilers. Linguists documenting coastal "
        "dialects noted how maritime vocabulary persisted inland long after fishing fleets vanished. "
        "Geologists coring basalt plateaus discovered rhythmic magnetic reversals frozen into lava "
        "flows erupted millions of years ago. Chefs in Lyon debated the exact moment to whisk cold "
        "butter into reduced shallot stock before serving poached trout with tarragon leaves. "
        "Cartographers reconciling railway timetables standardized regional clocks into unified time "
        "zones so telegraph operators could coordinate freight departures safely across mountain "
        "passes. Watchmakers polishing ruby pallet forks reduced escapement friction enough to "
        "preserve chronometer accuracy across months at sea. Physicists measuring crystal lattice "
        "vibrations with neutron beams mapped dispersion curves that explained anomalies in low-"
        "temperature heat capacity. Economists analyzing nineteenth-century grain ledgers found "
        "that canal openings compressed price spreads between rural harvests and urban bakeries. "
        "Musicians transcribing polyphonic choral manuscripts noticed scribes occasionally altered "
        "cadence intervals to suit local cathedral acoustics. Sculptors carving Carrara marble "
        "tapped chisels gently along faint mineral veins to prevent hairline fractures near delicate "
        "drapery folds. Meteorologists releasing silk weather balloons discovered narrow high-speed "
        "wind ribbons circling the upper troposphere above winter storm tracks. "
        "Archivists restoring parchment portolan charts in Genoa measured compass-rose bearings "
        "drawn in iron-gall ink that had survived four centuries of coastal humidity. "
        "Shipwrights in Gdansk seasoned oak ribs over peat smoke so merchant hulls resisted rot "
        "during long Baltic winters. Agronomists comparing heirloom barley strains across Anatolian "
        "plateaus documented how deep taproots stabilized yields during irregular spring rains. "
        "Opticians grinding flint-glass achromatic lenses in Jena tested refractive dispersion "
        "against Fraunhofer spectral lines to eliminate chromatic fringes in survey telescopes."
    )
    print(
        f"Prompt lengths: short={len(p_short)}, capital={len(p_capital)}, "
        f"math={len(p_math)}, long={len(p_long)}"
    )

    g_capital_hf = run_hf_greedy(hf, p_capital, 32, set(eos_ids))
    g_math_hf = run_hf_greedy(hf, p_math, 32, set(eos_ids))

    short_prompt = p_short[:10] if len(p_short) >= 10 else p_short
    short_dec = g_capital_hf[:8]
    long_c0, long_c1 = p_long[:512], p_long[512:]
    long_dec = g_math_hf[:8]

    teacher_cases = [
        {
            "name": "scalar_short",
            "steps": [{"slots": [0], "rows": [short_prompt], "save_logits": True}]
            + [{"slots": [0], "rows": [[t]], "save_logits": True} for t in short_dec],
        },
        {
            "name": "scalar_long_chunked",
            "steps": [
                {"slots": [0], "rows": [long_c0], "save_logits": True},
                {"slots": [0], "rows": [long_c1], "save_logits": True},
            ]
            + [{"slots": [0], "rows": [[t]], "save_logits": True} for t in long_dec],
        },
        {
            "name": "batch_ragged_noncontig",
            "steps": [
                {
                    "slots": [0, 3, 6],
                    "rows": [short_prompt, p_capital, p_math],
                    "save_logits": True,
                }
            ]
            + [
                {
                    "slots": [0, 3, 6],
                    "rows": [[short_dec[i]], [g_capital_hf[i]], [g_math_hf[i]]],
                    "save_logits": True,
                }
                for i in range(6)
            ],
        },
    ]

    if args.check_batches:
        for length in (128, 512):
            prompt = [100 + i % 500 for i in range(length)]
            for batch in (1, 2, 4, 8):
                slots = list(range(batch))
                steps = [{"slots": slots, "rows": [prompt] * batch, "save_logits": True}]
                for i in range(4):
                    rows = [[100 + (length + r + i) % 500] for r in slots]
                    steps.append({"slots": slots, "rows": rows, "save_logits": True})
                teacher_cases.append({"name": f"p{length}_b{batch}", "steps": steps})

    # Keep the original model's teacher tokens fixed across formats. This
    # separates quantization drift from error in the native implementation.
    original = teacher_references(hf, teacher_cases)
    hf_refs = original
    if args.weight_format != "bf16":
        quantize_reference(hf, args.weight_format)
        hf_refs = teacher_references(hf, teacher_cases)
    del hf
    torch.cuda.empty_cache()

    greedy_cases = [
        {"name": "capital", "prompt": p_capital, "max_new_tokens": 32, "eos_ids": eos_ids},
        {"name": "math", "prompt": p_math, "max_new_tokens": 32, "eos_ids": eos_ids},
    ]

    base_manifest = {
        "model_dir": str(args.model_dir),
        "weight_format": args.weight_format,
        "device_id": 0,
        "max_batch": 8,
        "max_context": 2048,
        "max_prefill_chunk": 512,
        "teacher_cases": teacher_cases,
        "greedy_cases": greedy_cases,
    }

    root = args.work_dir / model_type
    if args.weight_format != "bf16":
        root /= args.weight_format
    dir_graph = root / "graph_on"
    dir_nograph = root / "graph_off"
    res_graph = run_native(args.binary, dict(base_manifest, enable_cuda_graph=True), dir_graph)
    res_nograph = run_native(args.binary, dict(base_manifest, enable_cuda_graph=False), dir_nograph)

    print(
        f"Device: {res_graph['device_name']} (sm_{res_graph['sm_major']}{res_graph['sm_minor']})"
        f" | load={res_graph['load_ms']:.1f} ms"
        f" | weights={res_graph['weight_bytes']/1e6:.1f} MB"
        f" | state(B=8,C=2048)={res_graph['state_bytes']/1e6:.1f} MB"
    )

    for result in (res_graph, res_nograph):
        if result.get("weight_format") != args.weight_format:
            raise RuntimeError("Unexpected native weight format, rebuild uinfer_validate")

    checks = []
    failures = 0
    total_checks = 0
    worst_rel_l2 = 0.0
    worst_peak_rel = 0.0
    top1_matches = 0
    graph_bitwise_ok = True

    for tc_g, tc_ng in zip(res_graph["teacher_results"], res_nograph["teacher_results"], strict=True):
        cname = tc_g["name"]
        for sg, sng in zip(tc_g["steps"], tc_ng["steps"], strict=True):
            si = sg["step_idx"]
            b = sg["batch"]
            v = sg["vocab_size"]
            arr_g = np.fromfile(dir_graph / sg["logits_file"], dtype=np.float32).reshape(b, v)
            arr_ng = np.fromfile(dir_nograph / sng["logits_file"], dtype=np.float32).reshape(b, v)
            identical = arr_g.tobytes() == arr_ng.tobytes()
            if not identical:
                graph_bitwise_ok = False
                failures += 1
                print(f"  [FAIL] {cname} step {si}: CUDA Graph vs non-graph mismatch")
            for r in range(b):
                ref = hf_refs[cname][r][si]
                m = metrics(arr_g[r], ref)
                baseline = m if hf_refs is original else metrics(arr_g[r], original[cname][r][si])
                checks.append(dict(case=cname, step=si, batch=b, row=r, graph_bitwise=identical,
                                   matched=m, bf16=baseline))
                total_checks += 1
                worst_rel_l2 = max(worst_rel_l2, m["rel_l2"])
                worst_peak_rel = max(worst_peak_rel, m["peak_rel"])
                ok = m["finite"] and m["rel_l2"] <= REL_LIMIT and m["peak_rel"] <= REL_LIMIT
                if m["actual_top1"] == m["ref_top1"]:
                    top1_matches += 1
                if not ok:
                    failures += 1
                    print(
                        f"  [FAIL] {cname} step={si:02d} row={r} rel_l2={m['rel_l2']*100:.3f}% "
                        f"peak_rel={m['peak_rel']*100:.3f}%"
                    )

    hf_greedy_map = {"capital": g_capital_hf, "math": g_math_hf}
    for gc in res_graph["greedy_results"]:
        ref_toks = hf_greedy_map[gc["name"]]
        got_toks = gc["generated"]
        print(f"  Greedy vs BF16 [{gc['name']}] exact={got_toks == ref_toks}")
        print(f"    uinfer: {tok.decode(got_toks)!r}")
        print(f"    hf    : {tok.decode(ref_toks)!r}")

    report = dict(weight_format=args.weight_format, threshold=REL_LIMIT,
                  checks=checks, graph_bitwise=graph_bitwise_ok, greedy_bf16=hf_greedy_map,
                  generated={gc["name"]: gc["generated"] for gc in res_graph["greedy_results"]})
    (root / "validation.json").write_text(json.dumps(report, indent=2))
    if hf_refs is not original:
        drift = [c["bf16"] for c in checks]
        passed = sum(m["finite"] and max(m["rel_l2"], m["peak_rel"]) <= REL_LIMIT for m in drift)
        top1 = sum(m["ref_top1"] == m["actual_top1"] for m in drift)
        print(
            f"=== DRIFT vs original BF16 === within_limit={passed}/{total_checks} "
            f"worst_rel_l2={max(m['rel_l2'] for m in drift)*100:.4f}% "
            f"worst_peak_rel={max(m['peak_rel'] for m in drift)*100:.4f}% "
            f"top1={top1}/{total_checks}"
        )
    print(
        f"=== SUMMARY ({model_type}, matched {args.weight_format}) === checks={total_checks} failures={failures} "
        f"worst_rel_l2={worst_rel_l2*100:.4f}% worst_peak_rel={worst_peak_rel*100:.4f}% "
        f"top1={top1_matches}/{total_checks} graph_bitwise={graph_bitwise_ok}"
    )
    return 0 if failures == 0 and graph_bitwise_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
