#  securing node results: query latest ckpt + download to local
$ErrorActionPreference = "Continue"
$ssh = "ssh -p 2222 -o BatchMode=yes -o StrictHostKeyChecking=no lease-547@222.29.71.106"
$py = "D:\Programs\Python\Python314\python.exe"
$dir = "proj/data/p3_gpu_128_b256"
Write-Output "=== 训练进度 ==="
Invoke-Expression "$ssh `"grep -oE 'ep[0-9]+ loss[0-9.]+ gold命中[0-9]+/[0-9]+ .*用时[0-9.]+s' /workspace/train_b256.log | tail -5`""
$last = Invoke-Expression "$ssh `"ls -1 /workspace/$dir/ckpt_ep*.pt 2>/dev/null | sort -V | tail -1`""
$last = ($last | Where-Object { $_ -match 'ckpt_ep' } | Select-Object -Last 1).Trim()
if ($last) {
  $name = Split-Path $last -Leaf
  Write-Output "=== 下载 $name ==="
  & $py -X utf8 "tools\cm_download.py" "$dir/$name" ".tmp\node_$name"
}
Write-Output "=== 下载 history（若有）==="
& $py -X utf8 "tools\cm_download.py" "$dir/train_history.json" ".tmp\node_train_history.json"
Write-Output "=== GPU ==="
Invoke-Expression "$ssh `"/usr/local/corex/bin/ixsmi 2>/dev/null | grep -oE '[0-9]+%' | head -1`""