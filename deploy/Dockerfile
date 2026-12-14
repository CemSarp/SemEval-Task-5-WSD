# Container for the public demo (Google Cloud Run; works on any Docker host).
# Clones this GitHub repository at a fixed commit (REF, set by scripts/deploy_cloudrun.py), downloads the released
# weights and bakes in DeBERTa-v3-large and AmbiStory, so a cold start only has to load the model.
FROM python:3.12-slim

RUN apt-get update && apt-get install -y --no-install-recommends git curl && rm -rf /var/lib/apt/lists/*
RUN useradd -m -u 1000 user
USER user
ENV HOME=/home/user \
    PATH=/home/user/.local/bin:$PATH \
    HF_HOME=/home/user/.cache/huggingface \
    TOKENIZERS_PARALLELISM=false \
    OMP_NUM_THREADS=2
WORKDIR /home/user

# Heavy layers first, so a code update does not reinstall torch or re-download the base model.
RUN pip install --no-cache-dir --user torch --index-url https://download.pytorch.org/whl/cpu && \
    pip install --no-cache-dir --user "transformers==4.49.0" "peft==0.15.2" sentencepiece protobuf numpy pandas \
        "fastapi>=0.110" "uvicorn[standard]>=0.29"
# use_safetensors=False: skip the hub's auto-converted copy, which would store the 0.8 GB weights twice.
RUN python -c "from transformers import AutoModel, AutoTokenizer as T; T.from_pretrained('microsoft/deberta-v3-large'); AutoModel.from_pretrained('microsoft/deberta-v3-large', use_safetensors=False)"

ARG REPO=https://github.com/CemSarp/SemEval-Task-5-WSD.git
ARG REF=main
RUN git init -q app && cd app && git fetch -q --depth 1 "$REPO" "$REF" && git checkout -q FETCH_HEAD
WORKDIR /home/user/app
RUN curl -fsSL -o artifacts/stage2_final_refit.pt \
        https://github.com/CemSarp/SemEval-Task-5-WSD/releases/download/v1.0/stage2_final_refit.pt && \
    python -c "from app.server import ensure_split; [ensure_split(s) for s in ('dev', 'test')]"

# Everything is in the image now; never reach out to the hub at runtime.
ENV HF_HUB_OFFLINE=1 PORT=8080
EXPOSE 8080
CMD exec python -m app --host 0.0.0.0 --port "$PORT" --device cpu --behind-proxy --wait-for-model
