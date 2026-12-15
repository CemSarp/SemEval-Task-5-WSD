# Live demo: the model in your browser

**Live demo: https://cemsarp.github.io/SemEval-Task-5-WSD/**

The public demo has no server. It is a static page on GitHub Pages, and the model runs on the visitor's own device
with [ONNX Runtime Web](https://onnxruntime.ai/docs/tutorials/web/). This page explains how that works, how the model
was made small enough for a browser, how close it is to the full model, and how to update it.

## Why no server

DeBERTa-v3-large needs about 2 GB of memory, and free hosting plans do not offer that: serverless functions are
capped at a few hundred MB, and Docker hosting on Hugging Face Spaces needs a paid plan. Running the model in the
browser avoids hosting it at all:

- **Free:** GitHub Pages hosts the page and Hugging Face hosts the model file. Both are free for public projects, and
  no payment card is involved anywhere.
- **Nothing to attack:** there is no backend to overload, rate-limit or keep online. Traffic is served by GitHub and
  Hugging Face.
- **Private:** the stories a visitor types never leave their browser.
- **Optional:** the model is only downloaded when a visitor asks for it. Exploring the data and results works
  without it.

## How it fits together

```mermaid
flowchart LR
    P["GitHub Pages<br/>page, saved predictions, results"] --> B["Visitor's browser"]
    A["AmbiStory GitHub repo<br/>dev / test stories"] --> B
    H["Hugging Face<br/>4-bit ONNX model + tokenizer"] -- "on request, once" --> B
    B --> O["ONNX Runtime Web<br/>WebGPU, or WebAssembly on the CPU"]
    B --> S["Browser storage (OPFS)<br/>model kept for later visits"]
```

The page is the same one the local app serves (`app/static/`). On load it checks for the Python backend:

| How the page is served | Who answers the `/api/...` calls | Model |
|---|---|---|
| `python -m app` (local) | `app/server.py` (FastAPI) | full-precision PyTorch model, on MPS, CUDA or CPU |
| GitHub Pages (live demo) | `app/static/local.js`, in the browser | 4-bit ONNX copy, on WebGPU or WebAssembly |

`local.js` answers every call the server would: it reads the AmbiStory stories from the
[task's GitHub repository](https://github.com/Janosch-Gehring/ambistory), groups them into setups and stories exactly
as the server does, joins the saved dev/test predictions, computes the split overview (Spearman, Acc@SD, gold-rating
bins), and builds the model inputs with the same `[PRE]`/`[HOM]`/`[END]` template. All four tabs therefore work the
same way in both modes, including the sentence explanation and the ending comparison.

## The browser model

| | |
|---|---|
| File | [`CemSarp/sense-plausibility-onnx`](https://huggingface.co/CemSarp/sense-plausibility-onnx) → `model_q4.onnx`, 433 MB |
| Inputs | `input_ids`, `attention_mask` (sentence pair, max 144 tokens) |
| Output | `score`, clipped to 1–5 in the page |
| Tokenizer | DeBERTa-v3 tokenizer with the three marker tokens, loaded with [Transformers.js](https://huggingface.co/docs/transformers.js) |
| Version | pinned by Hugging Face commit in `app/static/local.js` (`HF_REVISION`) |

`scripts/export_onnx.py` builds it from the locked checkpoint `artifacts/stage2_final_refit.pt`:

1. **Merge.** The LoRA adapters and the trained marker embeddings are merged into DeBERTa, so the graph is a plain
   encoder plus the QuadPool head. Merging changes scores by at most 0.000003.
2. **Export.** `(input_ids, attention_mask) → score` is exported to ONNX (opset 17, 1.7 GB). The marker masks for
   QuadPool are computed inside the graph, so the browser only has to tokenize.
3. **Fold constants.** DeBERTa's relative-position projections depend only on weights, so they are precomputed. This
   also lets the quantizer reach weights that otherwise sit behind a transpose.
4. **Quantize.** Matrix weights are stored in 4 bits (asymmetric, blocks of 32, `MatMulNBits`). The 128k × 1024
   word-embedding table is stored in int8 with one scale per row, built from standard ONNX ops (`Gather`, `Cast`,
   `Mul`). The WebAssembly backend has no kernel for the 4-bit embedding op (`GatherBlockQuantized`), so standard
   ops are the only way one file can run on both backends.
5. **Check.** All 930 official test rows are scored with the 4-bit model and compared with the saved full-precision
   predictions. No gold labels are read and no new test score is computed.
6. **Upload** (with `--upload`) to the Hugging Face model repo.

### How close is it to the full model?

| Version | Size | Correlation with the locked test predictions | Mean absolute difference (1–5 scale) |
|---|---|---|---|
| Full precision (PyTorch, local app) | 1.7 GB | 1 (reference) | 0 |
| int8 (tested, not used: CPU only) | 538 MB | 0.995 | 0.07 |
| **4-bit + int8 embeddings (live demo)** | **433 MB** | **0.992** | **0.096** |

The browser reproduces the Python ONNX model exactly: on 52 test rows, including the 12 longest, the Transformers.js
token ids were identical and the scores matched to within 0.0001.

## Speed

Measured on an Apple-silicon Mac (Chrome engine) with the *pitch* example (two meanings):

| Step | WebGPU | CPU (WebAssembly) |
|---|---|---|
| First download and start | ~20–25 s | ~20–25 s |
| Start on a later visit (model already stored) | a few seconds | a few seconds |
| One rating (two meanings) | ~0.1–0.2 s | ~1.8 s |
| Rating + "which sentences mattered" (6 extra passes) | ~0.8 s | ~8–10 s (estimated) |

WebGPU is used when the browser offers it (Chrome and Edge on desktop, recent Safari). Otherwise the page falls back
to WebAssembly on one CPU thread: GitHub Pages cannot send the cross-origin isolation headers that multithreading
needs. On the CPU the page unticks the sentence explanation by default, because it multiplies the work.

## Storage and privacy

- The model is saved in the browser's **Origin Private File System** under a name that includes the pinned revision,
  so later visits skip the download and a new model version replaces the old file. If OPFS is unavailable the page
  tries Cache Storage, and as a last resort downloads the model on every visit. (Cache Storage alone proved
  unreliable for a single 400+ MB entry.)
- To free the space, clear the site's data in the browser settings.
- Stories and meanings typed into the page are processed on the device and never sent anywhere. The page only
  downloads files: the page itself, AmbiStory, the tokenizer, the model and two libraries from the jsDelivr CDN
  (`onnxruntime-web` 1.31.1, `@huggingface/transformers` 4.3.2).

## Deploying and updating

The site deploys itself. `.github/workflows/pages.yml` runs `scripts/build_site.py` on every push to `main` that
touches the app or the run outputs, and publishes `_site/` to GitHub Pages. The build needs only pandas: it copies
`app/static/`, the saved dev/test predictions and a `results.json` bundle (`app/results.py`).

To try the static site locally:

```bash
python scripts/build_site.py
python -m http.server 8800 -d _site        # open http://127.0.0.1:8800
```

If the model changes (for example after retraining):

```bash
pip install onnx onnxruntime onnxscript huggingface_hub
hf auth login                              # a token with write access
python scripts/export_onnx.py --upload CemSarp/sense-plausibility-onnx
```

Then put the new Hugging Face commit id in `HF_REVISION` (and the size in `MODEL_MB`) at the top of
`app/static/local.js`, and push. Because the revision is pinned, visitors with an older stored copy download the new
one automatically.

## Limitations

- The live demo uses the 4-bit copy, so its scores differ slightly from the local app and from the saved
  predictions (mean difference about 0.1 on the 1–5 scale).
- The first use downloads 433 MB, which is too much for many phones and metered connections. The page shows the
  size before anything is downloaded.
- Without WebGPU, ratings take a few seconds and explanations around ten.
- The live model is the train+dev refit, so its scores on **dev** stories are in-sample, as in the local app.
