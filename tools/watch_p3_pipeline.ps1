param(
  [string]$SshTarget = "lease-560@222.29.71.106",
  [int]$IntervalSeconds = 600,
  [switch]$Once
)
$ErrorActionPreference = "Continue"
$session = "D:\dsh vm工作区\会话\2026-11-29_机理生成"
$dest = "$session\data\p3_full128_results"
New-Item -ItemType Directory -Force $dest | Out-Null
$py = "D:\Programs\Python\Python314\python.exe"
$sshArgs = @("-p","2222","-o","BatchMode=yes","-o","StrictHostKeyChecking=no","-o","ConnectTimeout=20",$SshTarget)
function Download([string]$remote,[string]$local) {
  # 只返回进程退出码；不能让下载输出消息混入 $rc 的比较
  & $py -X utf8 "$session\tools\cm_download.py" $remote $local | Out-Null
  return $LASTEXITCODE
}
$lastCkpt = ""
while ($true) {
  $state = (& ssh @sshArgs "bash /workspace/proj/tools/remote_pipeline_state.sh" 2>&1 | Out-String)
  Write-Output "$(Get-Date -Format o) STATE $state"
  if ($state -notmatch "PIPELINE_RUNNING|PIPELINE_ABSENT") {
    Write-Output "REMOTE_SSH_TEMPORARY_FAILURE; will retry"
  } else {
    $done = $state -match "PIPELINE_DONE"
    if (-not $done -and $state -match "PIPELINE_ABSENT") {
      Write-Output "PIPELINE_STOPPED_WITHOUT_DONE; inspect logs before closing"
      exit 1
    }
    if ($state -match "LATEST_CKPT=(ckpt_ep\d+\.pt)") {
      $name = $Matches[1]
      if ($name -ne $lastCkpt) {
        Start-Sleep -Seconds 20
        $rc = Download "proj/data/p3_full128_b256/$name" "$dest\$name"
        if ($rc -eq 0) {
          & "D:\dsh vm工作区\.venv-ocr\Scripts\python.exe" -X utf8 -c `
            "import torch; c=torch.load(r'$dest\$name',map_location='cpu',weights_only=False); assert all(k in c for k in ('enc','prop','rank','opt','sched','rng','epoch')); print('checkpoint_epoch',c['epoch'])"
          if ($LASTEXITCODE -eq 0) {
            $lastCkpt = $name
            Download "proj/data/p3_full128_b256/train_history.json" "$dest\train_history.json" | Out-Null
          } else { Write-Output "checkpoint_validation_failed; retry next round" }
        }
      }
    }
    if ($done) {
      foreach ($name in @("best_checkpoint.pt","best_checkpoint.json","train_history.json","eval_val_best.json","eval_test_best.json")) {
        $rc = Download "proj/data/p3_full128_b256/$name" "$dest\$name"
        if ($rc -ne 0) { exit 1 }
      }
      Write-Output "PIPELINE_RESULTS_SECURED"
      exit 0
    }
  }
  if ($Once) { exit 0 }
  Start-Sleep -Seconds $IntervalSeconds
}
