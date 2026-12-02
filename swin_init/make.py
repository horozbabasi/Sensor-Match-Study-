import json, os, subprocess, sys, numpy as np, torch
sys.path.insert(0, '/tmp/corr')
ORIG_FP = {7: "89badb74210fc71e", 42: "1c220bb31401f88c", 123: "9239f9e0cb83fa0b", 999: "7e238bb62177b37a", 2024: "f33c2df290b09e42"}
AMD_FP  = {7: "e4954e02d5e019be", 42: "f93fc8dd43bb0e4e", 123: "163980c947a1238a", 999: "79ec434554f07028", 2024: "add9b79e6b3e9f7f"}
arrays, meta = {}, {"seeds": {}, "made_with": "torch 2.11.0, torchvision 0.26.0; original = Intel MKL AVX-512 path, "
                                             "AMD = Intel MKL limited to AVX (reproduces the rented AMD EPYC machine)"}
for seed in ORIG_FP:
    runs = {}
    for label, env in (("orig", {}), ("amd", {"MKL_ENABLE_INSTRUCTIONS": "AVX"})):
        out = subprocess.run([sys.executable, "-I", "/tmp/corr/dump_one.py", str(seed), f"/tmp/corr/{label}.pt"],
                             env={**os.environ, **env}, capture_output=True, text=True, check=True).stdout.split()
        runs[label] = {"fp": out[1], "sha": out[2]}
    assert runs["orig"]["fp"] == ORIG_FP[seed] and runs["amd"]["fp"] == AMD_FP[seed], (seed, runs)
    A, B = torch.load("/tmp/corr/orig.pt"), torch.load("/tmp/corr/amd.pt")
    names, ndiff, ulps = [], 0, set()
    for k in A:
        if torch.equal(A[k], B[k]):
            continue
        a, b = A[k].reshape(-1), B[k].reshape(-1)
        idx = torch.nonzero(a != b).reshape(-1)
        arrays[f"s{seed}__{k}__idx"] = idx.numpy().astype(np.int32)
        arrays[f"s{seed}__{k}__val"] = a[idx].numpy().astype(np.float32)
        ulps |= set(np.unique(np.abs(a[idx].numpy().view(np.int32).astype(np.int64) - b[idx].numpy().view(np.int32).astype(np.int64))).tolist())
        names.append(k); ndiff += idx.numel()
    meta["seeds"][str(seed)] = {"fp_original": ORIG_FP[seed], "fp_amd": AMD_FP[seed], "sha_original": runs["orig"]["sha"],
                                "sha_amd": runs["amd"]["sha"], "tensors": names, "values_corrected": ndiff}
    print(f"seed {seed}: {ndiff:,} values in {len(names)} tensors differ; differences in ulps: {sorted(ulps)}", flush=True)
arrays["meta"] = np.frombuffer(json.dumps(meta).encode(), dtype=np.uint8)
np.savez_compressed("/tmp/corr/swin_init_correction.npz", **arrays)
json.dump(meta, open("/tmp/corr/meta.json", "w"), indent=1)
print("written", os.path.getsize("/tmp/corr/swin_init_correction.npz") // 1024, "KB")
