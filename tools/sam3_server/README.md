# Self-hosted SAM 3.1 server

Use this when you want SAM 3.1 on your own GPU instead of the hosted VLM Run gateway. Meta's SAM 3 code requires **Python 3.12+, PyTorch 2.7+, and an NVIDIA GPU with CUDA 12.6+**. It does not run on Apple Silicon.

> **Status: untested against real SAM 3.1 weights.** The request handling, output normalization and RLE encoding are covered by `backend/tests/test_sam3_server.py` with a fake processor. Meta's README doesn't document the mask and box tensor layouts, so test on your GPU host before relying on it: run `curl` against `/v1/segment` with a known image and check the masks.

## Setup (on the GPU machine)

```bash
conda create -n sam3 python=3.12 && conda activate sam3
pip install torch==2.10.0 torchvision --index-url https://download.pytorch.org/whl/cu128
git clone https://github.com/facebookresearch/sam3.git && pip install -e ./sam3
pip install fastapi uvicorn pillow numpy

# The weights are gated. First request access at https://huggingface.co/facebook/sam3.1, then:
hf auth login
# Optional: select the SAM 3.1 checkpoint (check the sam3 repo for the exact argument name)
export SAM3_BUILD_KWARGS='{"checkpoint_path": "/path/to/sam3.1.pt"}'
export SAM_SERVER_TOKEN=$(openssl rand -hex 24)   # recommended

uvicorn server:app --host 0.0.0.0 --port 8080
```

## Point the factory at it

In the repository `.env` on your Mac:

```bash
SAM_REMOTE_URL=http://<gpu-host>:8080
SAM_REMOTE_TOKEN=<the SAM_SERVER_TOKEN above>
```

Then in **Annotate → Settings**, set Provider to SAM 3.1 and Backend to Self-hosted.

## Contract

`POST /v1/segment` accepts `{"image": "<base64>", "prompts": ["..."], "score_threshold": 0.4}` and returns `{"model", "width", "height", "results": [{"prompt", "instances": [{"score", "box_xyxy", "mask_rle"}]}]}`.

- Coordinates are pixels of the image the server received.
- `mask_rle` is COCO uncompressed RLE: column-major, starting with a run of zeros.
