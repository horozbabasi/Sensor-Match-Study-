import sys, torch
sys.path.insert(0, '/tmp/nbtest/corr/src'); sys.path.insert(0, '/tmp/corr')
from utils import set_seed, backbone_fingerprint
from models import build_model
from common import state_sha256
seed, out = int(sys.argv[1]), sys.argv[2]
set_seed(seed)
m = build_model("swin_b", "scratch", 10, channel_mode="ms9", satlas_variant="ms", dropout=0.3, hidden=512, device=torch.device("cpu"))
torch.save({k: v.clone() for k, v in m.backbone.state_dict().items()}, out)
print(seed, backbone_fingerprint(m.backbone), state_sha256(m.backbone), flush=True)
