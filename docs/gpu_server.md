# GPU server: how to run things

Set up on 2026-11-24. No passwords or tokens are stored in this repo.

## The machine

- AUS AI lab machine "AI-Lab-15", Ubuntu 22.04, 16 CPU cores, 31 GB RAM,
  about 330 GB free in home.
- GPU: one NVIDIA Quadro RTX 4000, 8 GB (7.8 GB usable), Turing,
  compute capability 7.5, driver 535.86 (CUDA 12.2).
- Measured (scripts/gpu_check.py): fp32 6.8 TFLOPS, TF32 same (no TF32
  hardware), fp16 41.9 TFLOPS, bf16 3.8 TFLOPS (emulated, do not use),
  memory copy 347 GB/s. 20 training steps of batch 8 x 512 x 512 took 2 s
  and 4 GB.
- Consequences: train with fp16 mixed precision (torch.autocast with
  dtype=torch.float16 plus GradScaler). Batch 8 to 16 tiles at 512 fits.
  Fine-tuning RS3DAda (367M parameters) does not fit.
- Lab guide: https://github.com/Mahmoud-Darweesh/AI-Lab-Machine-Guide
  (recommends conda envs and GNU screen for long jobs; no scheduler).

## Connecting

- The AUS VPN must be on.
- SSH key login is set up from the Mac. Host alias `gpu` is defined in the
  Mac's ~/.ssh/config (IP and username live there, not in this repo).
  `ssh gpu` needs no password.
- Alias `gpu-jupyter` is the same host with LocalForward 8888 to the
  server's Jupyter.

## Python environment on the server

- Miniforge at ~/miniforge3 (conda-forge; Anaconda's defaults channel was
  not used because it requires accepting its terms).
- Env `height`: Python 3.11, torch 2.5.1+cu121, torchvision 0.20.1,
  numpy, rasterio, matplotlib, huggingface_hub, segmentation-models-pytorch
  0.6.0, ipykernel, jupyter.
- Run a script: `ssh gpu "~/miniforge3/envs/height/bin/python ..."`, or
  stream a local script without copying:
  `ssh gpu "~/miniforge3/envs/height/bin/python -" < scripts/gpu_check.py`
- Install a package: `ssh gpu "~/miniforge3/envs/height/bin/pip install NAME"`

## Files on the server

Project copy at ~/cross-city-height-estimation:
- data/raw/dfc2023/track2/{rgb,dsm,buildings_only_train.json}: 1773 tiles,
  3.1 GB. SAR, RS3DAda weights and saved predictions are NOT copied.
- src/: a snapshot. Not synced automatically: after editing src/ on the
  Mac, re-copy it:
  `rsync -a --exclude __pycache__ src gpu:~/cross-city-height-estimation/`
- notebooks/00_gpu_check.ipynb.
- Results written on the server must be copied back, e.g.
  `rsync -a gpu:~/cross-city-height-estimation/results/ results/`

Note: macOS ships openrsync, which does not support `--info`; plain `-a`
works.

## Notebooks on the GPU from the Mac (remote kernel)

The notebook file stays on the Mac; its cells run on the server.

1. Jupyter runs on the server in a screen session called `jupyter`,
   bound to 127.0.0.1:8888, root dir ~/cross-city-height-estimation. The
   access token is in ~/.jupyter_token on the server (not in the repo).
   Check: `ssh gpu "screen -ls; ss -ltn | grep 8888"`.
   Restart if needed:
   `ssh gpu 'screen -S jupyter -X quit; cd ~/cross-city-height-estimation && screen -dmS jupyter bash -c "~/miniforge3/envs/height/bin/jupyter lab --no-browser --ip 127.0.0.1 --port 8888 --ServerApp.token=$(cat ~/.jupyter_token) --ServerApp.root_dir=$HOME/cross-city-height-estimation > ~/jupyter.log 2>&1"'`
2. The tunnel runs on the Mac in a terminal tab, reconnecting by itself:
   `while true; do ssh -N -o ServerAliveInterval=15 -o ServerAliveCountMax=3 gpu-jupyter; sleep 5; done`
   Test: `curl -s -o /dev/null -w "%{http_code}" "http://127.0.0.1:8888/api/status?token=$(ssh gpu 'cat ~/.jupyter_token')"` gives 200.
3. In VS Code: Select Kernel, Existing Jupyter Server,
   `http://127.0.0.1:8888/?token=<token>`, name it `gpu`, pick kernel
   "Python (height, GPU)".
4. The kernel's working directory is the server project root, so paths
   like data/raw/dfc2023/track2 resolve on the server.
5. If the tunnel drops, cells look stuck in VS Code; restart the kernel and
   run again. A kernel can be restarted from the Mac via the Jupyter REST
   API (POST /api/kernels/<id>/restart).

## Long training runs

Run in screen so they survive disconnects, logging to a file:
`ssh gpu 'cd ~/cross-city-height-estimation && screen -dmS train_unet bash -c "~/miniforge3/envs/height/bin/python -m src.train ... > logs/train_unet.log 2>&1"'`
Check with `ssh gpu "screen -ls; tail -5 ~/cross-city-height-estimation/logs/train_unet.log; nvidia-smi"`.
Only one GPU: run jobs one at a time unless they fit in 8 GB together.

## Security notes

- Never write the account password or the Jupyter token into the repo.
