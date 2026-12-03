param([int]$ParentPid)
$ErrorActionPreference = "Stop"
$session = "D:\dsh vm工作区\会话\2026-11-29_机理生成"
$py = "D:\dsh vm工作区\.venv-ocr\Scripts\python.exe"
$ckpt = "$session\data\p3_trial128_best\ckpt_ep28.pt"
Set-Location $session
try {
  Write-Output "$(Get-Date -Format o) 等待 train PID=$ParentPid 完成，不干预现有worker"
  $proc = Get-Process -Id $ParentPid -ErrorAction SilentlyContinue
  if ($proc) { Wait-Process -Id $ParentPid }
  $train = "data\p3_cache_full_ep28_b128p128"
  if (-not (Test-Path "$train\precompute_manifest.json")) {
    throw "train 未生成完成 manifest；停止后续步骤，避免把中断当完成"
  }
  & $py -X utf8 "tools\audit_p3_cache.py" --cache $train --out ".tmp\p3_cache_train_audit.json"
  if ($LASTEXITCODE -ne 0) { throw "train 缓存验收失败" }
  foreach ($split in @("val", "test")) {
    $cache = "data\p3_cache_${split}_ep28_b128p128"
    Write-Output "$(Get-Date -Format o) 开始 $split 全量预计算"
    & $py -X utf8 -m mechgen.p3.precompute --ckpt $ckpt --beam gpu --device cpu `
      --split $split --sample-chains 0 --seed 0 --workers 20 `
      --beam-width 128 --max-pool 128 --top-edits 96 --n-center 16 --top-pairs 120 `
      --resume-cache --out $cache 2>&1 | Tee-Object -FilePath ".tmp\p3_${split}_precompute.log"
    if ($LASTEXITCODE -ne 0) { throw "$split 预计算失败 code=$LASTEXITCODE" }
    & $py -X utf8 "tools\audit_p3_cache.py" --cache $cache --out ".tmp\p3_cache_${split}_audit.json"
    if ($LASTEXITCODE -ne 0) { throw "$split 缓存验收失败" }
  }
  Write-Output "$(Get-Date -Format o) CACHE_PIPELINE_DONE"
} catch {
  Write-Error $_
  Write-Output "$(Get-Date -Format o) CACHE_PIPELINE_FAILED: $_"
  exit 1
}
