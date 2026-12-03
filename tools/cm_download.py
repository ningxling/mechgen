# -*- coding: utf-8 -*-
"""ComputeMart 工作空间下载：python cm_download.py <remote> <local>"""
import os, sys, requests
base = "https://finlab.pku.edu.cn/computemart/api"
key = os.environ["CMW_KEY"]
remote, local = sys.argv[1], sys.argv[2]
r = requests.get(base + "/compute/v1/workspace/files/download",
                 params={"path": remote}, headers={"Authorization": "Bearer " + key}, timeout=120)
print("download", r.status_code, len(r.content), "bytes")
if r.status_code == 200:
    with open(local, "wb") as f:
        f.write(r.content)
    print("saved", local)
else:
    print(r.text[:200])
    raise SystemExit(1)