"""Starting weights of the randomly initialized nine-band Swin-B, identical on any processor.

PyTorch draws its truncated-normal initialization through Intel MKL, whose code path depends on the processor.
Without MKL's AVX-512 path, about 0.66 % of the starting values of the randomly initialized nine-band Swin V2-B
differ by one or two units in the last place (Online Resource 1, Section S1.8). swin_init_correction.npz holds the
AVX-512 values at exactly those positions for the five seeds; make.py regenerates it on an Intel processor with
AVX-512 (PyTorch 2.11.0, torchvision 0.26.0).

Applied after the model is built and before training:

    utils.set_seed(seed)
    model = models.build_model("swin_b", "scratch", 10, channel_mode="ms9")
    match_avx512(model.backbone)     # "unchanged" on an AVX-512 processor, "corrected" elsewhere
"""
import hashlib
import os

import numpy as np
import torch

SHA256 = {  # seed: (AVX-512 path, other path) SHA-256 of the backbone's starting state_dict
    7: ("28dcfd03d199b30c5cf45486f4307a58a5e6cc1f65c6663221dc429417805235",
         "bbe4c16b61341c339d4e3b39197a1a71979aec035b43be12764ca34d26f4c994"),
    42: ("8603e7943f67fc38d8f7aa4de10b06618589e30cd729323328dcd8f8af3df689",
         "6c15ce8258c9864a97fca4f5b55f858582b9e47c3e9279294ff17a2ffbcd0a20"),
    123: ("7f2d8f293125484f24f2056c40153f0560fc116cfdb31de51e422f4b20eae051",
         "9e3413587c72b6c95f95e63671cc594eeacbc20577860ed0cc76521c2b9de095"),
    999: ("c7b828806ca6dadbd6b7cd72c5b9540f6dc9dac18ce122c138125eea8176c014",
         "a4ee51a58621ef4d36c9d18ca60270746ac095a08f89331cbeba1eb19bde3cda"),
    2024: ("33be4643a2d48ceeae41af5cd860e9b086bb3f7b2446db325ead94efec846596",
         "941ca48540c6eb726e96a3af1af0e7ede19bdeb23cfc490fe55383ce861ef591"),
}
NPZ = os.path.join(os.path.dirname(os.path.abspath(__file__)), "swin_init_correction.npz")


def state_sha256(module):
    """SHA-256 over every tensor of a module's state_dict: name, dtype, shape and all bytes."""
    h = hashlib.sha256()
    for name, t in sorted(module.state_dict().items()):
        a = t.detach().cpu().contiguous()
        h.update(name.encode()); h.update(str(a.dtype).encode()); h.update(str(tuple(a.shape)).encode())
        h.update(a.numpy().tobytes())
    return h.hexdigest()


def match_avx512(backbone, npz=NPZ):
    sha = state_sha256(backbone)
    if any(sha == ref for ref, _ in SHA256.values()):
        return "unchanged"
    seed = next((s for s, (_, other) in SHA256.items() if sha == other), None)
    if seed is None:
        raise ValueError("the starting weights match neither the AVX-512 values nor the known other ones")
    corr = np.load(npz)
    with torch.no_grad():
        for name, t in backbone.state_dict().items():
            key = f"s{seed}__{name}__idx"
            if key in corr.files:
                t.view(-1)[torch.from_numpy(corr[key].astype(np.int64))] = torch.from_numpy(corr[f"s{seed}__{name}__val"])
    if state_sha256(backbone) != SHA256[seed][0]:
        raise ValueError(f"seed {seed}: the corrected starting weights differ from the AVX-512 values")
    return "corrected"
