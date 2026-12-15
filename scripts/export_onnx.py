"""Export the locked model to ONNX for in-browser inference:  python scripts/export_onnx.py [--upload CemSarp/<repo>]

1. Rebuilds the model from artifacts/stage2_final_refit.pt (same code as the app) and merges the LoRA adapters and
   marker embeddings into DeBERTa, so the graph is a plain encoder + QuadPool head.
2. Exports  (input_ids, attention_mask) -> score  to ONNX; the [PRE]/[HOM]/[END] masks are computed inside the graph.
3. Folds constants, quantizes the matrix weights to 4 bits (asymmetric, blocks of 32) and the word-embedding table
   to int8 with standard ops, so the file runs on both ONNX Runtime Web backends (WebGPU and WebAssembly).
4. Checks agreement with the saved one-shot test predictions (no gold labels are read, no new test metrics).
5. Optionally uploads model + tokenizer to a public Hugging Face model repo, which the static site downloads from.
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from app.model import MAX_LENGTH, PlausibilityModel, build_inputs, calibrate_setup_means  # noqa: E402
from app.server import load_split  # noqa: E402

OUT = ROOT / "artifacts" / "onnx"


class Exportable(nn.Module):
    """input_ids, attention_mask -> raw score (the browser clips it to 1-5)."""

    def __init__(self, quad, pre_id, hom_id, end_id):
        super().__init__()
        self.encoder, self.head, self.ids = quad.encoder, quad.head, (pre_id, hom_id, end_id)

    def forward(self, input_ids, attention_mask):
        hidden = self.encoder(input_ids=input_ids, attention_mask=attention_mask, return_dict=True).last_hidden_state
        cls = hidden[:, 0]
        feats = [cls]
        for marker in self.ids:
            mask = input_ids.eq(marker).to(hidden.dtype)
            weights = mask.unsqueeze(-1)
            pooled = (hidden * weights).sum(dim=1) / weights.sum(dim=1).clamp(min=1.0)
            feats.append(torch.where(mask.sum(dim=1, keepdim=True).eq(0), cls, pooled))
        return self.head(torch.cat(feats, dim=-1)).squeeze(-1)


def int8_embedding_lookup(model, table, name):
    """Replace the 4-bit GatherBlockQuantized embedding lookup with an int8 one built from standard ops.

    ONNX Runtime Web's WebAssembly backend has no GatherBlockQuantized kernel, so the 4-bit lookup would only run on
    WebGPU. Here the 128k x 1024 table is stored as int8 with one scale per row; rows are gathered first and scaled
    after, so each inference only converts the rows it uses.
    """
    import onnx
    from onnx import helper, numpy_helper

    graph = model.graph
    node = next(n for n in graph.node if n.op_type == "GatherBlockQuantized")
    for stale in [i for i in graph.initializer if i.name in node.input]:
        graph.initializer.remove(stale)
    scale = np.maximum(np.abs(table).max(axis=1), 1e-8) / 127.0
    q = np.round(table / scale[:, None]).clip(-127, 127).astype(np.int8)
    graph.initializer.extend([numpy_helper.from_array(q, name + "_int8"), numpy_helper.from_array(scale.astype(np.float32), name + "_scale"),
                              numpy_helper.from_array(np.array([-1], dtype=np.int64), name + "_axes")])
    ids, out = node.input[1], node.output[0]
    at = list(graph.node).index(node)
    graph.node.remove(node)
    for offset, new in enumerate([
        helper.make_node("Gather", [name + "_int8", ids], [out + "_q"], axis=0),
        helper.make_node("Cast", [out + "_q"], [out + "_f"], to=onnx.TensorProto.FLOAT),
        helper.make_node("Gather", [name + "_scale", ids], [out + "_s"], axis=0),
        helper.make_node("Unsqueeze", [out + "_s", name + "_axes"], [out + "_s1"]),
        helper.make_node("Mul", [out + "_f", out + "_s1"], [out]),
    ]):
        graph.node.insert(at + offset, new)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--upload", help="Hugging Face model repo id, e.g. CemSarp/sense-plausibility-onnx")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)

    pm = PlausibilityModel(ROOT / "artifacts" / "stage2_final_refit.pt", device="cpu", progress=print)
    tok = pm.tokenizer
    test = load_split("test")
    sample = test.iloc[:24]
    built = [build_inputs(r.precontext, r.sentence, r.ending, r.homonym, r.judged_meaning, r.example_sentence) for r in sample.itertuples()]
    before = pm.score([n for n, _, _ in built], [s for _, s, _ in built])

    pm.model.encoder = pm.model.encoder.merge_and_unload()  # LoRA + trainable marker rows -> plain weights
    model = Exportable(pm.model, pm.pre_id, pm.hom_id, pm.end_id).eval()
    enc = tok([n for n, _, _ in built], [s for _, s, _ in built], truncation="longest_first", padding=True,
              max_length=MAX_LENGTH, return_tensors="pt")
    with torch.no_grad():
        merged = np.clip(model(enc["input_ids"], enc["attention_mask"]).numpy(), 1, 5)
    print("merge check: max |diff| =", float(np.abs(merged - before).max()))
    assert np.abs(merged - before).max() < 1e-3, "merging changed the model"

    fp32 = OUT / "model_fp32.onnx"
    torch.onnx.export(model, (enc["input_ids"], enc["attention_mask"]), str(fp32), dynamo=False,
                      input_names=["input_ids", "attention_mask"], output_names=["score"], opset_version=17,
                      dynamic_axes={"input_ids": {0: "batch", 1: "seq"}, "attention_mask": {0: "batch", 1: "seq"}, "score": {0: "batch"}})
    import onnx
    from onnx import numpy_helper
    from onnxruntime.quantization import matmul_nbits_quantizer as mq
    from onnxruntime.quantization.shape_inference import quant_pre_process

    folded, q4 = OUT / "model_folded.onnx", OUT / "model_q4.onnx"
    quant_pre_process(str(fp32), str(folded), skip_symbolic_shape=True)  # exposes the relative-position weights
    config = mq.DefaultWeightOnlyQuantConfig(block_size=32, is_symmetric=False, op_types_to_quantize=("MatMul", "Gather"),
                                             quant_axes=(("MatMul", 0), ("Gather", 1)))
    quantizer = mq.MatMulNBitsQuantizer(onnx.load(str(folded)), algo_config=config)
    quantizer.process()
    table_name = "encoder.embeddings.word_embeddings.weight"
    table = next(numpy_helper.to_array(i) for i in onnx.load(str(folded)).graph.initializer if i.name == table_name)
    int8_embedding_lookup(quantizer.model.model, table, table_name)
    quantizer.model.save_model_to_file(str(q4), use_external_data_format=False)
    tok.save_pretrained(OUT)  # tokenizer.json includes the three marker tokens
    (OUT / "config.json").write_text(json.dumps({"max_length": MAX_LENGTH, "markers": ["[PRE]", "[HOM]", "[END]"]}))
    print({p.name: f"{p.stat().st_size / 1e6:.0f} MB" for p in OUT.glob("*.onnx")})

    # Agreement with the locked one-shot test predictions (raw 4-bit scores, then the same calibration).
    import onnxruntime as ort

    session = ort.InferenceSession(str(q4), providers=["CPUExecutionProvider"])
    all_built = [build_inputs(r.precontext, r.sentence, r.ending, r.homonym, r.judged_meaning, r.example_sentence) for r in test.itertuples()]
    preds, start = [], time.time()
    for i in range(0, len(all_built), 16):
        chunk = all_built[i:i + 16]
        e = tok([n for n, _, _ in chunk], [s for _, s, _ in chunk], truncation="longest_first", padding=True,
                max_length=MAX_LENGTH, return_tensors="np")
        preds.append(session.run(None, {"input_ids": e["input_ids"].astype(np.int64), "attention_mask": e["attention_mask"].astype(np.int64)})[0])
    raw = np.clip(np.concatenate(preds), 1, 5)
    calibrated = calibrate_setup_means(raw, test["setup_id"].to_numpy())
    saved = test["saved"].to_numpy()
    report = {"rows": len(raw), "seconds": round(time.time() - start, 1),
              "corr_with_saved": float(np.corrcoef(calibrated, saved)[0, 1]),
              "mean_abs_diff_with_saved": float(np.abs(calibrated - saved).mean())}
    print("4-bit vs locked test predictions:", report)
    (OUT / "agreement.json").write_text(json.dumps(report, indent=2))

    if args.upload:
        from huggingface_hub import HfApi

        api = HfApi()
        api.create_repo(args.upload, repo_type="model", exist_ok=True)
        files = ["model_q4.onnx", "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json", "config.json", "agreement.json"]
        for name in files:
            if (OUT / name).exists():
                api.upload_file(path_or_fileobj=str(OUT / name), path_in_repo=name, repo_id=args.upload)
        print(f"uploaded to https://huggingface.co/{args.upload}")


if __name__ == "__main__":
    main()
