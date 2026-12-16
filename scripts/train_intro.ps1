# Piste "intros" (branche bigru-introduction) : la position dans la video (modalite pos) + 25 % d'extraits
# d'entrainement qui partent de 0:00 aident-ils le modele a ne plus prendre les intros pour des solos ?
#
# Comparaison sur 3 graines, a graine egale (un entrainement seul varie de 0,08 a 0,11 en F1) :
#   base       = bigru_mert_panns_video_seed{1,2,3}                (sans pos)
#   pos_debut  = bigru_mert_panns_video_pos_start25_seed{1,2,3}    (pos + 25 % d'extraits au debut)
# puis :
#   scripts/compare_runs.py   -> F1 avec instrument (regles et semi-HMM, fold par fold) et AP, moyenne +/- ecart-type
#   scripts/intro_report.py   -> intros prises pour des solos, solos du debut trouves
#
#   .\scripts\train_intro.ps1                        # les 6 runs (alternes base / pos_debut), puis les deux rapports
#   .\scripts\train_intro.ps1 -Only 1,2              # seulement la graine 1 (base + pos_debut)
#   .\scripts\train_intro.ps1 -Only 7,8,9            # en plus : pos SEUL, graines 1-3 (si pos_debut aide)
#   .\scripts\train_intro.ps1 -Folds 0 -MaxEpochs 1 -Suffix _essai -Only 1,2    # essai rapide (quelques minutes)
#
# Device : celui de train.py (cuda si disponible, sinon mps, sinon cpu) ; -Device pour forcer.
# Chaque run ecrit dans outputs\logs\<run>.log ; un run termine (semihmm_report.json present) est saute :
# on peut relancer apres une interruption.
# Suivre un run en direct (autre terminal) :
#   Get-Content outputs\logs\bigru_mert_panns_video_seed1.log -Wait -Tail 20

param(
    [int[]]$Only = @(1, 2, 3, 4, 5, 6),
    [string]$Device = "",
    [string]$Python = "",            # vide = .venv du repo, ou celui du checkout principal ..\MJF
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
$mods = @("--modalities", "mert,panns,video")
$modsPos = @("--modalities", "mert,panns,video,pos")
$runs = @()
foreach ($s in 1, 2, 3) {
    $runs += @{ id = 2 * $s - 1; name = "bigru_mert_panns_video_seed$s";               args = $mods + @("--seed", "$s") }
    $runs += @{ id = 2 * $s;     name = "bigru_mert_panns_video_pos_start25_seed$s";   args = $modsPos + @("--start-crop-p", "0.25", "--seed", "$s") }
}
foreach ($s in 1, 2, 3) {
    $runs += @{ id = 6 + $s;     name = "bigru_mert_panns_video_pos_seed$s";           args = $modsPos + @("--seed", "$s") }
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

$runsDir = Join-Path $repo "outputs\runs"
Write-Host "`n=== Comparaison a graine egale (moyenne +/- ecart-type) ==="
$groups = @("base=$runsDir\bigru_mert_panns_video_seed[0-9]$Suffix", "pos_debut=$runsDir\bigru_mert_panns_video_pos_start25_seed[0-9]$Suffix")
if ($Only | Where-Object { $_ -ge 7 }) { $groups += "pos_seul=$runsDir\bigru_mert_panns_video_pos_seed[0-9]$Suffix" }
& $Python (Join-Path $repo "scripts/compare_runs.py") @groups | Tee-Object (Join-Path $logDir "intro_compare.log")

Write-Host "`n=== Intros prises pour des solos (quelques minutes par run) ==="
& $Python (Join-Path $repo "scripts/intro_report.py") --run @done | Tee-Object (Join-Path $logDir "intro_report.log")
