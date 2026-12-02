import os, sys, requests
cmw = os.environ["CMW_KEY"]
base = "https://finlab.pku.edu.cn/computemart/api"
local, remote = sys.argv[1], sys.argv[2]
H = {"Authorization": f"Bearer {cmw}"}
with open(local, "rb") as f:
    r = requests.post(base + "/compute/v1/workspace/files/upload",
                      params={"path": remote}, headers=H,
                      files={"file": (os.path.basename(local), f, "application/octet-stream")}, timeout=600)
print("upload", r.status_code, r.text[:200])
# 校验大小
lr = requests.get(base + "/compute/v1/workspace/files", headers=H, timeout=30).json()
sz = os.path.getsize(local)
print("local bytes", sz)