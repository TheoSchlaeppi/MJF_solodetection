# Piste "frontieres" (branche bigru-frontieres) : le modele fusionne des solos voisins et deborde (43 solos rates,
# 24 fausses alarmes sur le meilleur modele). A l'entrainement seulement : centre des trous courts entre deux solos
# garde dans la loss, et poids -GapWeight pour les fenetres hors solo a moins de 10 s d'un solo.
#
# Comparaison sur 3 graines, a graine egale :
#   base  = bigru_mert_panns_video_seed{1,2,3}
#   gapw  = bigru_mert_panns_video_gapw3_seed{1,2,3}
# puis, pour chaque run, scripts/diagnose_errors.py (causes des erreurs), et scripts/compare_runs.py
# (F1 inst regles / semi-HMM / AP, + solos fusionnes, mal decoupes, FA qui touchent un solo).
#
#   .\scripts\train_frontieres.ps1                       # les 6 runs (alternes base / gapw), puis les rapports
#   .\scripts\train_frontieres.ps1 -GapWeight 5          # un autre poids (runs ..._gapw5_seed*)
#   .\scripts\train_frontieres.ps1 -Folds 0 -MaxEpochs 1 -Suffix _essai -Only 1,2    # essai rapide
#
# Device : celui de train.py (cuda, sinon mps, sinon cpu) ; -Device pour forcer. Un run termine
# (semihmm_report.json present) est saute : on peut relancer apres une interruption, et copier dans outputs\runs
# des runs de base deja faits ailleurs (meme code, memes graines). Logs : outputs\logs\<run>.log

param(
    [int[]]$Only = @(1, 2, 3, 4, 5, 6),
    [double]$GapWeight = 3,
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
$gw = $GapWeight.ToString("g", [System.Globalization.CultureInfo]::InvariantCulture)   # 2.5 et non 2,5
$gwArg = $gw

$base = @("scripts/train.py", "--folds", ($Folds -join ","), "--modalities", "mert,panns,video")
if ($MaxEpochs -gt 0) { $base += @("--max-epochs", "$MaxEpochs") }
$runs = @()
foreach ($s in 1, 2, 3) {
    $runs += @{ id = 2 * $s - 1; name = "bigru_mert_panns_video_seed$s";        args = @("--seed", "$s") }
    $runs += @{ id = 2 * $s;     name = "bigru_mert_panns_video_gapw${gw}_seed$s"; args = @("--gap-weight", $gwArg, "--seed", "$s") }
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
    "gapw$gw=$runsDir\bigru_mert_panns_video_gapw${gw}_seed[0-9]$Suffix" | Tee-Object (Join-Path $logDir "frontieres_compare.log")
