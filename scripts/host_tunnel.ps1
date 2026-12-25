# Host the Pehchaan web page from this PC through a free Cloudflare quick tunnel (no account).
#   powershell -File scripts\host_tunnel.ps1 start   # builds the image if missing, prints the public link
#   powershell -File scripts\host_tunnel.ps1 url     # prints the current link
#   powershell -File scripts\host_tunnel.ps1 stop
# The link works only while this PC and Docker are running, and changes on every start.
param([ValidateSet('start', 'stop', 'url')][string]$Action = 'start')

$Repo = Split-Path -Parent $PSScriptRoot
$Web = 'pehchaan-web'; $Tunnel = 'pehchaan-tunnel'; $Image = 'pehchaan-space'

function Get-Link {
    $log = docker logs $Tunnel 2>&1 | Out-String
    $m = [regex]::Match($log, 'https://[a-z0-9-]+\.trycloudflare\.com')
    if ($m.Success) { $m.Value } else { $null }
}

if ($Action -eq 'stop') {
    docker rm -f $Tunnel $Web 2>$null | Out-Null
    Write-Output 'Stopped.'
    return
}

if ($Action -eq 'url') {
    $u = Get-Link
    if ($u) { Write-Output $u } else { Write-Output 'Not running. Use: start' }
    return
}

docker image inspect $Image 2>$null | Out-Null
if (-not $?) {
    $stage = Join-Path $env:TEMP ('pehchaan-space-' + [guid]::NewGuid().ToString('N').Substring(0, 8))
    python (Join-Path $Repo 'scripts\deploy_space.py') --stage $stage
    docker build --memory 4g -t $Image $stage
}

docker rm -f $Tunnel $Web 2>$null | Out-Null
docker run -d --name $Web --memory 4g -p 7860:7860 $Image | Out-Null
docker run -d --name $Tunnel --network "container:$Web" cloudflare/cloudflared:latest tunnel --no-autoupdate --url http://localhost:7860 | Out-Null

$u = $null
for ($i = 0; $i -lt 30 -and -not $u; $i++) { Start-Sleep -Seconds 2; $u = Get-Link }
if ($u) {
    Write-Output "Public link: $u"
    Write-Output 'It can take a minute before the link resolves everywhere. Local: http://localhost:7860'
} else {
    Write-Output "Tunnel did not report a link yet. Check: docker logs $Tunnel"
}
