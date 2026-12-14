# Runs on the rented box. Unpacks the code and makes sure torch has Muon and supports the GPU.
mkdir -p ~/nefo && cd ~/nefo && tar xzf ~/nefo-code.tgz || exit 1
python - <<'PY'
import torch, sys
ok = hasattr(torch.optim, "Muon") and torch.cuda.is_available()
if ok:
    try:
        torch.zeros(1, device="cuda") + 1  # fails if the wheel lacks kernels for this GPU
    except Exception:
        ok = False
print("torch", torch.__version__, "cuda", torch.version.cuda, "gpu", torch.cuda.get_device_name(0) if torch.cuda.is_available() else None, "muon", hasattr(torch.optim, "Muon"))
sys.exit(0 if ok else 3)
PY
rc=$?
if [ $rc -ne 0 ]; then
  pip install -q --upgrade torch --index-url https://download.pytorch.org/whl/cu128 2>&1 | tail -2
  python -c "import torch; (torch.zeros(1, device='cuda') + 1).item(); assert hasattr(torch.optim,'Muon'); print('upgraded torch', torch.__version__)" || exit 1
fi
python -c "import numpy" 2>/dev/null || pip install -q numpy
echo BOOTSTRAP_OK
