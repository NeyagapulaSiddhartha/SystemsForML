"""Human-readable labels for the ResNet-50 kernel launches (one per launch, in launch order).
usage: python3 make_labels_resnet.py <run_dir>   -> writes <run_dir>/labels.json
Conv launches get their shape from the MLIR template header (K, stride, I_C-O_C); other launches are named
from the Inductor origins (maxpool, add_relu, avgpool, fc)."""
import glob, json, re, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from togsim_profile import parse_wrapper

run = Path(sys.argv[1]).resolve()
wrappers = [p for p in glob.glob(str(run / "dump/.torchinductor/**/*.py"), recursive=True) if "def call" in open(p).read()]
assert len(wrappers) == 1, wrappers
src = open(wrappers[0]).read()
k, seq = parse_wrapper(wrappers[0])
shape = {}
for m in re.finditer(r"^(mlir_kernel_\d+) = custom_async_compile\.mlir\('''(.*?)'''", src, re.M | re.S):
    g = lambda n: re.search(rf"// {n} = (\d+)", m.group(2))
    if g("I_C"):
        s = re.search(r"// STRIDE_H = (\d+)", m.group(2))
        shape[m.group(1)] = (f"conv{g('K_H').group(1)}x{g('K_H').group(1)}{'s2' if s and s.group(1) == '2' else ''}"
                             f"_{g('I_C').group(1)}-{g('O_C').group(1)}")
labels = []
for i, n in enumerate(seq):
    o = k[n]["origins"]
    if n in shape: lab = shape[n]
    elif "addmm" in o: lab = "fc"
    elif any("max_pool" in x for x in o): lab = "maxpool"
    elif "mean" in o: lab = "add_relu_avgpool"
    elif all(x.startswith("relu") for x in o): lab = "relu"
    else: lab = "add" + ("_relu" if any(x.startswith("relu") for x in o) else "")
    labels.append(f"{i:02d}_{lab}")
(run / "labels.json").write_text(json.dumps(labels))
print(len(labels), "labels ->", run / "labels.json")
