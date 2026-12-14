# Entrainements de la piste "intros" (branche bigru-introduction), les uns apres les autres,
# puis le comptage des intros prises pour des solos (scripts/intro_report.py) sur tous les runs.
# Chaque run ecrit dans outputs/logs/<run>.log ; un run deja termine (cv_report.json present) est saute.
#
#   .\scripts\train_intro.ps1                    # les 4 runs, dans l'ordre de priorite
#   .\scripts\train_intro.ps1 -Only 1,2          # seulement les runs 1 et 2
#   .\scripts\train_intro.ps1 -Device cuda       # sur une machine avec GPU NVIDIA
#
# Suivre un log en direct (autre terminal) :
#   Get-Content outputs\logs\bigru_mert_panns_video_pos_start25.log -Wait -Tail 20
#
# Runs (meme modele que la reference bigru_mert_panns_video, 5 folds) :
#   1. + pos + 25 % d'extraits au debut de la video   (la piste complete)
#   2. + pos seul                                     (ce que la position apporte sans changer les extraits)
#   3. = 1 avec une autre graine                      (variance d'un entrainement a l'autre)
#   4. reference sans pos, meme graine que 3          (pour comparer 3 a graine egale)

param(
    [int[]]$Only = @(1, 2, 3, 4),
    [string]$Device = "",            # vide = cuda si disponible, sinon cpu (choix de train.py)
    [string]$Python = "",            # vide = .venv du repo, ou celui du checkout principal ..\MJF
    [string[]]$Folds = @("all"),          # pour un essai rapide : -Folds 0,1 -MaxEpochs 1 -Suffix _essai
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
$runs = @(
    @{ id = 1;  name = "bigru_mert_panns_video_pos_start25";        args = @("--modalities", "mert,panns,video,pos", "--start-crop-p", "0.25") },
    @{ id = 2;  name = "bigru_mert_panns_video_pos";                args = @("--modalities", "mert,panns,video,pos") },
    @{ id = 3;  name = "bigru_mert_panns_video_pos_start25_seed1";  args = @("--modalities", "mert,panns,video,pos", "--start-crop-p", "0.25", "--seed", "1") },
    @{ id = 4;  name = "bigru_mert_panns_video_seed1";              args = @("--modalities", "mert,panns,video", "--seed", "1") }
)

$env:PYTHONIOENCODING = "utf-8"
$done = @()
foreach ($run in $runs) {
    $k = $run.id
    if ($Only -notcontains $k) { continue }
    $name = "$($run.name)$Suffix"
    $r = @{ name = $name; args = $run.args + @("--name", $name) }
    $runDir = Join-Path $repo "outputs\runs\$($r.name)"
    if (Test-Path (Join-Path $runDir "cv_report.json")) {
        Write-Host "[$k] $($r.name) : deja termine, saute"
        $done += $runDir
        continue
    }
    $args_ = $base + $r.args
    if ($Device) { $args_ += @("--device", $Device) }
    $log = Join-Path $logDir "$($r.name).log"
    Write-Host "[$k] $($r.name) : demarre $(Get-Date -Format 'HH:mm'), log $log"
    $p = Start-Process -FilePath $Python -ArgumentList $args_ -WorkingDirectory $repo `
        -RedirectStandardOutput $log -RedirectStandardError "$log.err" -NoNewWindow -PassThru
    $null = $p.Handle   # sinon ExitCode reste vide (bug connu de Start-Process)
    $p.WaitForExit()
    if ($p.ExitCode -ne 0) {
        Write-Host "[$k] $($r.name) : ECHEC (code $($p.ExitCode)), voir $log.err"
        continue
    }
    Write-Host "[$k] $($r.name) : termine $(Get-Date -Format 'HH:mm')"
    $done += $runDir
}

$ref = Join-Path $repo "outputs\runs\bigru_mert_panns_video"
$all = @()
if (-not $Suffix -and (Test-Path (Join-Path $ref "fold0\val_preds.npz"))) { $all += $ref }
$all += $done
if ($all.Count -gt 0) {
    Write-Host "`nComptage des intros sur : $($all -join ', ')"
    & $Python (Join-Path $repo "scripts/intro_report.py") --run @all | Tee-Object (Join-Path $logDir "intro_report.log")
}
