"""Diagnose the initial Windows DLL load without changing installed packages."""
import faulthandler
import sys


def trace(frame, event, arg):
    if frame.f_code.co_filename.replace("\\", "/").endswith("/torch/__init__.py"):
        if event == "line" and frame.f_lineno == 261:
            print("Loading:", frame.f_locals.get("dll"), flush=True)
        return trace
    return None


faulthandler.dump_traceback_later(45)
sys.settrace(trace)
import torch
sys.settrace(None)
print("PyTorch:", torch.__version__, flush=True)
print("CUDA available:", torch.cuda.is_available(), flush=True)
if torch.cuda.is_available():
    tensor = torch.tensor([1.0, 2.0], device="cuda")
    print("GPU:", torch.cuda.get_device_name(), "tensor check:", (tensor * tensor).sum().item(), flush=True)
faulthandler.cancel_dump_traceback_later()
