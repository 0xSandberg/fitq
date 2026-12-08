import atexit, runpy, sys, torch
def _rep():
    if torch.cuda.is_initialized():
        print(f"[cardcheck] torch.cuda.max_memory_allocated={torch.cuda.max_memory_allocated()} bytes "
              f"({torch.cuda.max_memory_allocated()/2**30:.3f} GiB)", flush=True)
atexit.register(_rep)
mod = sys.argv[1]; sys.argv = [mod] + sys.argv[2:]
runpy.run_module(mod, run_name="__main__", alter_sys=True)
