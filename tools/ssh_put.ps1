param(
  [Parameter(Mandatory=$true)][string]$Local,
  [Parameter(Mandatory=$true)][string]$Remote,
  [int]$ChunkKB = 768,
  [string]$SshHost = "lease-547@222.29.71.106",
  [int]$Port = 2222
)
# 分块 base64-over-ssh-exec 传文件（节点无 sftp）。首块 > 其余 >>，末尾校验字节数。
$ErrorActionPreference = "Stop"
$bytes = [IO.File]::ReadAllBytes($Local)
$total = $bytes.Length
$chunk = $ChunkKB * 1024
$n = [math]::Ceiling($total / $chunk)
Write-Output "传输 $Local ($total 字节, $n 块) -> $Remote"
$sw = [Diagnostics.Stopwatch]::StartNew()
for ($i = 0; $i -lt $n; $i++) {
  $off = $i * $chunk
  $len = [math]::Min($chunk, $total - $off)
  $seg = New-Object byte[] $len
  [Array]::Copy($bytes, $off, $seg, 0, $len)
  $b64 = [Convert]::ToBase64String($seg)
  $op = if ($i -eq 0) { ">" } else { ">>" }
  $cmd = "echo '$b64' | base64 -d $op '$Remote'"
  ssh -p $Port -o BatchMode=yes -o StrictHostKeyChecking=no $SshHost $cmd 2>$null | Out-Null
  if ($LASTEXITCODE -ne 0) { throw "块 $i 传输失败 exit=$LASTEXITCODE" }
  if (($i + 1) % 20 -eq 0 -or $i -eq $n - 1) {
    Write-Output ("  块 {0}/{1}  {2:N1}s" -f ($i+1), $n, $sw.Elapsed.TotalSeconds)
  }
}
# 校验远端字节数
$rc = ssh -p $Port -o BatchMode=yes -o StrictHostKeyChecking=no $SshHost "stat -c %s '$Remote'" 2>$null
$rc = ($rc | Select-Object -Last 1).Trim()
Write-Output "远端字节 $rc / 本地 $total"
if ([int64]$rc -ne $total) { throw "字节数不符！传输损坏" }
Write-Output ("✓ 传输完成 {0:N1}s" -f $sw.Elapsed.TotalSeconds)