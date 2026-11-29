# Lance les 3 extractions (MERT, PANNs, video) en parallele sur le GPU.
# Chaque extraction ecrit sa progression dans outputs/logs/<nom>.log.
#
#   .\scripts\extract_all.ps1 -Limit 1      # test sur 1 video
#   .\scripts\extract_all.ps1               # tout le dataset (videos deja faites sautees)
#
# Suivre un log en direct (autre terminal) :
#   Get-Content outputs\logs\video.log -Wait -Tail 20

param(
    [int]$Limit = 0,          # 0 = toutes les videos
    [string]$Device = "0",    # GPU pour la video ("cpu" pour forcer le CPU)
    [switch]$Overwrite
)

$repo = Split-Path -Parent $PSScriptRoot
$python = Join-Path $repo ".venv\Scripts\python.exe"
if (-not (Test-Path $python)) { throw "venv introuvable : $python" }

$logDir = Join-Path $repo "outputs\logs"
New-Item -ItemType Directory -Force $logDir | Out-Null

$common = @()
if ($Limit -gt 0) { $common += @("--limit", "$Limit") }
if ($Overwrite) { $common += "--overwrite" }

$jobs = [ordered]@{
    mert  = @("scripts/extract_audio_features.py", "--extractor", "mert") + $common
    panns = @("scripts/extract_audio_features.py", "--extractor", "panns") + $common
    video = @("scripts/extract_video_features.py", "--instruments", "--device", $Device) + $common
}

$procs = @{}
foreach ($name in $jobs.Keys) {
    $out = Join-Path $logDir "$name.log"
    $err = Join-Path $logDir "$name.err.log"
    $procs[$name] = Start-Process -FilePath $python -ArgumentList $jobs[$name] `
        -WorkingDirectory $repo -RedirectStandardOutput $out -RedirectStandardError $err `
        -NoNewWindow -PassThru
    $null = $procs[$name].Handle   # sinon ExitCode reste vide (bug connu de Start-Process)
    Write-Host "[$name] lance (PID $($procs[$name].Id)) -> $out"
}

Write-Host "`nEn cours... (Ctrl+C n'arrete pas les processus : utiliser Stop-Process -Id <PID>)`n"
# Afficher chaque resultat des que l'extraction correspondante se termine.
$start = Get-Date
$pending = [System.Collections.ArrayList]@($jobs.Keys)
$failed = 0
while ($pending.Count -gt 0) {
    foreach ($name in @($pending)) {
        if (-not $procs[$name].HasExited) { continue }
        $pending.Remove($name)
        $elapsed = ((Get-Date) - $start).ToString("hh\:mm\:ss")
        $code = $procs[$name].ExitCode
        if ($code -eq 0) {
            Write-Host "[$name] OK apres $elapsed" -ForegroundColor Green
        } else {
            $failed++
            Write-Host "[$name] ECHEC (code $code) apres $elapsed, fin du log d'erreur :" -ForegroundColor Red
            Get-Content (Join-Path $logDir "$name.err.log") -Tail 15
        }
        if ($pending.Count -gt 0) { Write-Host "    encore en cours : $($pending -join ', ')" }
    }
    Start-Sleep -Seconds 5
}
Write-Host "`nTermine : $(3 - $failed)/3 OK"
exit $failed
