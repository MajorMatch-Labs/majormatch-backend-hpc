param(
    [int]$FrontendPort = 3000,
    [int]$HpcPort = 8017,
    [int]$GatewayPort = 18087,
    [string]$RunId = '20261210T222659Z'
)

$ErrorActionPreference = 'Stop'
$backend = Split-Path -Parent $PSScriptRoot
$client = Join-Path (Split-Path -Parent $backend) 'client'
$run = Join-Path $backend "artifacts/vku-qlora/$RunId"
$logs = Join-Path $backend 'artifacts/local-chat-logs'
New-Item -ItemType Directory -Path $logs -Force | Out-Null

$env:MAJORMATCH_QLORA_BASE = Join-Path $run 'base-a09a354'
$env:MAJORMATCH_QLORA_ADAPTER = Join-Path $run 'adapter'
$env:MAJORMATCH_QLORA_PYTHON = (Resolve-Path (Join-Path $backend '.venv-qlora/Scripts/python.exe')).Path
$env:OLLAMA_HOST = '127.0.0.1:11435'
$env:OLLAMA_BASE_URL = 'http://127.0.0.1:11435'
$env:OLLAMA_MODELS = Join-Path $env:USERPROFILE '.ollama/models'
$env:OLLAMA_NO_CLOUD = '1'
$env:OLLAMA_NOPRUNE = '1'
$env:HPC_BASE_URL = "http://127.0.0.1:$HpcPort"
$env:MAJORMATCH_DB_PATH = Join-Path $backend 'majormatch-local-test.db'
$env:MAJORMATCH_BACKUP_DIR = Join-Path $backend 'artifacts/local-gateway-backups'
$env:MAJORMATCH_HPC_TOKEN = [guid]::NewGuid().ToString('N') + [guid]::NewGuid().ToString('N')
$env:NEXT_PUBLIC_API_URL = "http://127.0.0.1:$GatewayPort"
$env:NEXT_TELEMETRY_DISABLED = '1'

$python = (Resolve-Path (Join-Path $backend '.venv/Scripts/python.exe')).Path
$node = (Get-Command node.exe).Source
$ollama = (Get-Command ollama.exe).Source
$next = (Resolve-Path (Join-Path $client 'node_modules/next/dist/bin/next')).Path
$started = [System.Collections.Generic.List[System.Diagnostics.Process]]::new()

function Start-LocalService($Name, $Executable, $Arguments, $Directory, $Probe) {
    $process = Start-Process -FilePath $Executable -ArgumentList $Arguments -WorkingDirectory $Directory -WindowStyle Hidden `
        -RedirectStandardOutput (Join-Path $logs "$Name.out.log") -RedirectStandardError (Join-Path $logs "$Name.err.log") -PassThru
    $started.Add($process)
    $deadline = (Get-Date).AddSeconds(90)
    do {
        try {
            Invoke-WebRequest -Uri $Probe -TimeoutSec 3 -UseBasicParsing | Out-Null
            if (!$process.HasExited) {
                Write-Output "$Name ready (PID $($process.Id))"
                return
            }
        } catch {
            if ($process.HasExited) { break }
        }
        Start-Sleep -Seconds 1
    } while ((Get-Date) -lt $deadline)
    throw "$Name did not start. See $(Join-Path $logs "$Name.err.log")."
}

try {
    Start-LocalService 'ollama' $ollama 'serve' $backend "$env:OLLAMA_BASE_URL/api/tags"
    Start-LocalService 'hpc' $python "-X utf8 -m uvicorn main:app --host 127.0.0.1 --port $HpcPort" $backend "$env:HPC_BASE_URL/api/v1/health"
    Start-LocalService 'gateway' $python "-X utf8 -m uvicorn cloud_gateway:app --host 127.0.0.1 --port $GatewayPort" $backend "$env:NEXT_PUBLIC_API_URL/api/v1/health"
    Start-LocalService 'client' $node "`"$next`" dev --hostname 127.0.0.1 --port $FrontendPort" $client "http://127.0.0.1:$FrontendPort/api/v1/health"
    Write-Output "Chat ready at http://127.0.0.1:$FrontendPort/chat"
} catch {
    foreach ($process in $started) {
        if (!$process.HasExited) { $process.Kill() }
    }
    throw
}
