# Piste "video relative" (branche bigru-video-rel) : la camera montre le soliste (scripts/diagnose_video.py), y compris
# pour 14 des 18 solos que le modele n'entend pas. Modalite video_rel = instrument vu a l'image, ecart a la moyenne de
# la video et hausse par rapport aux 30 s d'avant (12 valeurs par fenetre, features/video/relative.py).
#
#   base       = bigru_mert_panns_video_seed{1,2,3}
#   video_rel  = bigru_mert_panns_video_video_rel_seed{1,2,3}
# puis scripts/diagnose_errors.py sur chaque run et scripts/compare_runs.py (dont la comparaison a graine egale).
#
#   .\scripts\train_video_rel.ps1 -Only 1,2          # test : graine 1 seulement (base sautee si deja faite)
#   .\scripts\train_video_rel.ps1                    # les 6 runs
#   .\scripts\train_video_rel.ps1 -Folds 0,1 -MaxEpochs 1 -Suffix _essai -Only 1,2    # essai rapide
#
# Device : celui de train.py (cuda, sinon mps, sinon cpu). Un run termine (semihmm_report.json present) est saute.

param(
    [int[]]$Only = @(1, 2, 3, 4, 5, 6),
    [string]$Device = "",
    [string]$Python = "",
    [string[]]$Folds = @("all"),
    [int]$MaxEpochs = 0,
    [string]$Suffix = ""
)

$repo = Split-Path -Parent $PSScriptRoot
if (-not $Python) {
    $candidates = @(
        (Join-Path $repo ".venv\Scripts\python.exe"), (Join-Path $repo ".venv\python.exe"),
        (Join-Path $repo "..\MJF\.venv\Scripts\python.exe"), (Join-Path $repo "..\MJF\.venv\python.exe")
    )
    $Python = $candidates | Where-Object { Test-Path $_ } | Select-Object -First 1
}
if (-not $Python -or -not (Test-Path $Python)) { throw "python du venv introuvable (option -Python)" }

$logDir = Join-Path $repo "outputs\logs"
New-Item -ItemType Directory -Force $logDir | Out-Null

$base = @("scripts/train.py", "--folds", ($Folds -join ","))
if ($MaxEpochs -gt 0) { $base += @("--max-epochs", "$MaxEpochs") }
$runs = @()
foreach ($s in 1, 2, 3) {
    $runs += @{ id = 2 * $s - 1; name = "bigru_mert_panns_video_seed$s";
                args = @("--modalities", "mert,panns,video", "--seed", "$s") }
    $runs += @{ id = 2 * $s;     name = "bigru_mert_panns_video_video_rel_seed$s";
                args = @("--modalities", "mert,panns,video,video_rel", "--seed", "$s") }
}

$env:PYTHONIOENCODING = "utf-8"
$env:PYTHONUNBUFFERED = "1"
$done = @()
foreach ($run in ($runs | Sort-Object { $_.id })) {
    $k = $run.id
    if ($Only -notcontains $k) { continue }
    $name = "$($run.name)$Suffix"
    $runDir = Join-Path $repo "outputs\runs\$name"
    if (Test-Path (Join-Path $runDir "semihmm_report.json")) {
        Write-Host "[$k] $name : deja termine, saute"
        $done += $runDir
        continue
    }
    $args_ = $base + $run.args + @("--name", $name)
    if ($Device) { $args_ += @("--device", $Device) }
    $log = Join-Path $logDir "$name.log"
    Write-Host "[$k] $name : demarre $(Get-Date -Format 'HH:mm'), log $log"
    $p = Start-Process -FilePath $Python -ArgumentList $args_ -WorkingDirectory $repo `
        -RedirectStandardOutput $log -RedirectStandardError "$log.err" -NoNewWindow -PassThru
    $null = $p.Handle   # sinon ExitCode reste vide (bug connu de Start-Process)
    $p.WaitForExit()
    if ($p.ExitCode -ne 0) {
        Write-Host "[$k] $name : ECHEC (code $($p.ExitCode)), voir $log.err"
        continue
    }
    Write-Host "[$k] $name : termine $(Get-Date -Format 'HH:mm')"
    $done += $runDir
}

if ($done.Count -eq 0) { Write-Host "Aucun run termine : pas de rapport."; exit 1 }

Write-Host "`n=== Causes des erreurs, run par run ==="
foreach ($d in $done) {
    # un run de base fait avant la regle intro/solo : relancer le semi-HMM pour avoir les deux scores
    $rep = Get-Content (Join-Path $d "semihmm_report.json") -Raw
    if ($rep -notmatch "f1_inst_intro") { & $Python (Join-Path $repo "scripts/eval_semihmm.py") --run $d | Out-Null }
    # sortie complète dans un log (couper le flux arrêterait le script avant qu'il écrive diagnostic.json)
    $diagLog = Join-Path $logDir "$(Split-Path $d -Leaf)_diagnostic.log"
    & $Python (Join-Path $repo "scripts/diagnose_errors.py") --run $d > $diagLog
    Get-Content $diagLog -TotalCount 10
}

$runsDir = Join-Path $repo "outputs\runs"
Write-Host "`n=== Comparaison a graine egale (moyenne +/- ecart-type) ==="
& $Python (Join-Path $repo "scripts/compare_runs.py") "base=$runsDir\bigru_mert_panns_video_seed[0-9]$Suffix" `
    "video_rel=$runsDir\bigru_mert_panns_video_video_rel_seed[0-9]$Suffix" | Tee-Object (Join-Path $logDir "video_rel_compare.log")
