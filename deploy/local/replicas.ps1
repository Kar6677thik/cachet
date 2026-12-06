<#
.SYNOPSIS
  Start, stop or restart the local llama-server replica pool, each pinned to its own cores.

.DESCRIPTION
  Pool layout and the reasons for it are in docs/adr/0003-laptop-testbed.md and
  docs/design.md (section 3.1). Core numbers are Windows logical processor indices on the
  Core Ultra 5 225H: P-cores 0,1,10,11; E-cores 2-9; low-power E-cores 12,13.
  Logs and PID files go to tmp/replicas/ (git-ignored).

.EXAMPLE
  powershell -File deploy/local/replicas.ps1 start
  powershell -File deploy/local/replicas.ps1 restart   # flushes every replica's prompt cache
#>
param(
    [Parameter(Mandatory = $true)][ValidateSet("start", "stop", "restart", "status", "slow", "unslow")][string]$Action,
    [string[]]$Only = @()
)
$ErrorActionPreference = "Stop"

$Root = Resolve-Path (Join-Path $PSScriptRoot "..\..")
$Build = Join-Path $Root "tools\llama.cpp\b12408"
$Model = Join-Path $Root "models\qwen2.5-0.5b-instruct\qwen2.5-0.5b-instruct-q4_k_m.gguf"
$State = Join-Path $Root "tmp\replicas"
$ReadyTimeoutS = 120

# id, engine build, port, affinity mask (hex), threads, GPU layers
$Pool = @(
    @{ Id = "gpu0"; Engine = "vulkan"; Port = 9100; Mask = 0x1000; Threads = 1; Ngl = 99 },  # iGPU; host thread on LP-E core 12
    @{ Id = "p0";   Engine = "cpu";    Port = 9101; Mask = 0x3;    Threads = 2; Ngl = 0 },   # P-cores 0,1
    @{ Id = "e0";   Engine = "cpu";    Port = 9102; Mask = 0x78;   Threads = 4; Ngl = 0 },   # E-cores 3-6
    @{ Id = "e1";   Engine = "cpu";    Port = 9103; Mask = 0x380;  Threads = 3; Ngl = 0 }    # E-cores 7-9
)
# Shared by every replica: 4 slots over a 16k-token KV pool, a 128 MiB host prompt cache.
$Common = @("--ctx-size", "16384", "--parallel", "4", "--cache-ram", "128", "--metrics",
            "--host", "127.0.0.1", "--cpu-strict", "1", "--no-webui")

function Get-Selected { if ($Only.Count -gt 0) { $Pool | Where-Object { $Only -contains $_.Id } } else { $Pool } }

function Stop-Replica($r) {
    $pidFile = Join-Path $State "$($r.Id).pid"
    if (Test-Path $pidFile) {
        $procId = [int](Get-Content $pidFile)
        try {
            Stop-Process -Id $procId -Force -ErrorAction Stop
            Wait-Process -Id $procId -Timeout 15 -ErrorAction SilentlyContinue
        } catch { }
        Remove-Item $pidFile -Force
    }
}

function Start-Replica($r) {
    $exe = Join-Path $Build "$($r.Engine)\llama-server.exe"
    $mask = "{0:x}" -f $r.Mask
    $argv = @("-m", "`"$Model`"", "--port", $r.Port, "--threads", $r.Threads, "--threads-batch", $r.Threads,
              "--cpu-mask", $mask, "-ngl", $r.Ngl, "--alias", $r.Id) + $Common
    # llama-server writes its own log file: redirecting through Start-Process would make the
    # server inherit this shell's handles and keep callers waiting for EOF.
    $log = Join-Path $State ("{0}-{1:yyyyMMdd-HHmmss}.log" -f $r.Id, (Get-Date))
    $argv += @("--log-file", "`"$log`"")
    $proc = Start-Process -FilePath $exe -ArgumentList $argv -PassThru -WindowStyle Hidden
    $proc.ProcessorAffinity = [IntPtr]$r.Mask
    Set-Content -Path (Join-Path $State "$($r.Id).pid") -Value $proc.Id
}

function Wait-Ready($r) {
    $deadline = (Get-Date).AddSeconds($ReadyTimeoutS)
    while ((Get-Date) -lt $deadline) {
        try {
            $resp = Invoke-WebRequest -UseBasicParsing -TimeoutSec 2 "http://127.0.0.1:$($r.Port)/health"
            if ($resp.StatusCode -eq 200) { return }
        } catch { }
        Start-Sleep -Milliseconds 250
    }
    throw "replica $($r.Id) not ready after $ReadyTimeoutS s; see $State\$($r.Id)-*.log"
}

New-Item -ItemType Directory -Force $State | Out-Null
$selected = @(Get-Selected)
switch ($Action) {
    "stop" { $selected | ForEach-Object { Stop-Replica $_ } }
    "start" { $selected | ForEach-Object { Start-Replica $_ }; $selected | ForEach-Object { Wait-Ready $_ } }
    "restart" {
        $selected | ForEach-Object { Stop-Replica $_ }
        $selected | ForEach-Object { Start-Replica $_ }
        $selected | ForEach-Object { Wait-Ready $_ }
    }
    # Fault injection: confine a replica to its lowest core (slow), or restore its mask.
    "slow" {
        foreach ($r in $selected) {
            $procId = [int](Get-Content (Join-Path $State "$($r.Id).pid"))
            $lowest = [int64]$r.Mask -band (-[int64]$r.Mask)
            (Get-Process -Id $procId).ProcessorAffinity = [IntPtr]$lowest
        }
    }
    "unslow" {
        foreach ($r in $selected) {
            $procId = [int](Get-Content (Join-Path $State "$($r.Id).pid"))
            (Get-Process -Id $procId).ProcessorAffinity = [IntPtr]$r.Mask
        }
    }
    "status" {
        foreach ($r in $selected) {
            $ok = $false
            try { $ok = (Invoke-WebRequest -UseBasicParsing -TimeoutSec 2 "http://127.0.0.1:$($r.Port)/health").StatusCode -eq 200 } catch { }
            "{0,-5} port {1}  mask 0x{2:x}  {3}" -f $r.Id, $r.Port, $r.Mask, $(if ($ok) { "up" } else { "down" })
        }
    }
}
