<#
Splits the dataset into TEST (~20 %) + 5 cross-validation folds (~16 % each).

- Split unit: the recording_key (one song). All solos of a song land in the same group.
  Two songs of the same concert can land in different groups (see README, Split).
- Stratified by period (decades grouped because the 1980s and 2020s have only 7 videos).
- Secondary balancing of the number of solos and total solo duration between groups.
- Deterministic: same seed -> same split.

Usage (from the repo root):
    powershell -ExecutionPolicy Bypass -File scripts/make_splits.ps1
#>
param(
    [string]$InputCsv  = "annotations/solos_timecodes.csv",
    [string]$OutputCsv = "annotations/solos_timecodes_split.csv",
    [int]$Seed = 42,
    [double]$TestFraction = 0.2,
    [int]$NFolds = 5
)
$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
$inPath  = Join-Path $root $InputCsv
$outPath = Join-Path $root $OutputCsv

function Get-Seconds([string]$tc) {
    # Format HH:MM:SS:FF (frames are ignored)
    $p = ($tc -replace '-', ':').Split(':') | ForEach-Object { [int]$_ }
    return $p[0] * 3600 + $p[1] * 60 + $p[2]
}

function Get-Period([int]$year) {
    if ($year -lt 1990) { return '1970-1989' }
    elseif ($year -lt 2000) { return '1990-1999' }
    elseif ($year -lt 2010) { return '2000-2009' }
    else { return '2010-2029' }
}

$rows = Import-Csv $inPath -Encoding UTF8
$rng = New-Object System.Random $Seed

# --- One group per recording_key (song) ------------------------------------
$groups = foreach ($g in ($rows | Group-Object recording_key | Sort-Object Name)) {
    $years = @($g.Group.recording_year | Select-Object -Unique)
    if ($years.Count -ne 1) { throw "recording_key $($g.Name) has several years: $($years -join ', ')" }
    $soloSec = 0
    foreach ($r in $g.Group) { $soloSec += (Get-Seconds $r.recording_tc_out) - (Get-Seconds $r.recording_tc_in) }
    [pscustomobject]@{
        Key     = $g.Name
        NVideos = @($g.Group.video_filename | Select-Object -Unique).Count
        NSolos  = $g.Count
        SoloSec = $soloSec
        Period  = Get-Period ([int]$years[0])
        Rand    = $rng.NextDouble()
    }
}

# --- Target groups and their weights ----------------------------------------
$buckets = @('test') + (0..($NFolds - 1) | ForEach-Object { "fold$_" })
$weight = @{ test = $TestFraction }
foreach ($i in 0..($NFolds - 1)) { $weight["fold$i"] = (1 - $TestFraction) / $NFolds }

$totSolos = ($groups | Measure-Object NSolos -Sum).Sum
$totSec   = ($groups | Measure-Object SoloSec -Sum).Sum
$periodVideos = @{}
foreach ($g in $groups) { $periodVideos[$g.Period] += $g.NVideos }

$cntPeriod = @{}; $cntSolos = @{}; $cntSec = @{}
foreach ($b in $buckets) { $cntPeriod[$b] = @{}; $cntSolos[$b] = 0; $cntSec[$b] = 0 }

# --- Attribution gloutonne --------------------------------------------------
# Within each period, the largest concerts first, then random order (seed).
# Each concert goes to the group most "behind" its target
# (period first, then number of solos and solo duration).
$assign = @{}
foreach ($period in ($periodVideos.Keys | Sort-Object)) {
    $pg = $groups | Where-Object Period -eq $period | Sort-Object @{e = 'NVideos'; Descending = $true }, Rand
    foreach ($g in $pg) {
        $best = $null; $bestScore = [double]::MaxValue
        foreach ($b in $buckets) {
            $w = $weight[$b]
            $score = (($cntPeriod[$b][$period] + $g.NVideos) / ($w * $periodVideos[$period])) `
                   + 0.5  * (($cntSolos[$b] + $g.NSolos) / ($w * $totSolos)) `
                   + 0.5  * (($cntSec[$b] + $g.SoloSec) / ($w * $totSec))
            if ($score -lt $bestScore) { $bestScore = $score; $best = $b }
        }
        $assign[$g.Key] = $best
        $cntPeriod[$best][$period] += $g.NVideos
        $cntSolos[$best] += $g.NSolos
        $cntSec[$best] += $g.SoloSec
    }
}

# --- Write the CSV: original columns + period, split, fold ------------------
$out = $rows | Select-Object *,
    @{ n = 'period'; e = { Get-Period ([int]$_.recording_year) } },
    @{ n = 'split';  e = { if ($assign[$_.recording_key] -eq 'test') { 'test' } else { 'dev' } } },
    @{ n = 'fold';   e = { $b = $assign[$_.recording_key]; if ($b -eq 'test') { '' } else { $b.Substring(4) } } }
$out | Export-Csv $outPath -NoTypeInformation -Encoding UTF8

# --- Summary ---------------------------------------------------------------
"Written: $OutputCsv  (seed $Seed)"
""
$periods = $periodVideos.Keys | Sort-Object
$summary = foreach ($b in $buckets) {
    $sel = $out | Where-Object { $assign[$_.recording_key] -eq $b }
    $o = [ordered]@{
        groupe   = $b
        concerts = @($sel.recording_key | Select-Object -Unique).Count
        videos   = @($sel.video_filename | Select-Object -Unique).Count
        solos    = @($sel).Count
        solo_min = [math]::Round($cntSec[$b] / 60)
    }
    foreach ($p in $periods) { $o[$p] = [int]$cntPeriod[$b][$p] }
    [pscustomobject]$o
}
$summary | Format-Table -AutoSize | Out-String -Width 200
