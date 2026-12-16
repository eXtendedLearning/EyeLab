<#
Pulls what the campaign GUI (campaign.bat) needs from the Beam Pro, copying only what is new:

  - every finished campaign run not yet here      -> <Root>\runs\BeamProRuns\<run>\
    (kinds mark, pcal, pcheck, ptrim, pvis: the sheets, the calibrations, the visual test and the trim)
  - the app logs not yet here                     -> <Root>\runs\BeamProRuns\
  - files/campaign/sheets_used.csv                -> <Root>\sheets_used.csv  (the device's copy is the master)
  - files/calibration/participants\               -> <Root>\runs\calibration\participants\

A run is pulled into <Root>\.incoming first. It is moved into runs\ only when its file count matches the device's,
so the GUI never analyses a half-copied run. A run still being recorded (no run.json yet) is left for the next pull.
Nothing on the device is changed or deleted. Run it after each participant (about 3 GB, a few minutes over Wi-Fi).

  powershell -ExecutionPolicy Bypass -File tools\pull_campaign.ps1 [-Root <folder>] [-Serial <ip:port>] [-Since 20261202] [-All]

-Root:   the campaign data folder (default $env:EYELAB_CAMPAIGN_DATA, else python\campaign_runs: the one campaign.bat watches by default).
-Serial: the adb device; default the only one `adb devices` lists as "device".
-Since:  only runs started on or after this day (yyyyMMdd), e.g. to leave the pre-campaign runs on the device.
-All:    every run kind, also the T6 probe runs (timecode, sync, eyecal, ...), which campaign.bat does not use.
#>
param(
    [string]$Root = "",
    [string]$Serial = "",
    [string]$Since = "",
    [switch]$All,
    [int]$WarnDeviceFreeGB = 30
)
$ErrorActionPreference = "Continue"
$pkgFiles = "/sdcard/Android/data/it.univpm.eyelab/files"
$remoteRuns = "$pkgFiles/BeamProRuns"

# --- adb: PATH, then the Unity 6000.4.5f1 SDK, then the Android SDK default
$adb = (Get-Command adb -ErrorAction SilentlyContinue | Select-Object -First 1).Source
foreach ($c in @("$env:ProgramFiles\Unity\Hub\Editor\6000.4.5f1\Editor\Data\PlaybackEngines\AndroidPlayer\SDK\platform-tools\adb.exe",
                 "$env:LOCALAPPDATA\Android\Sdk\platform-tools\adb.exe")) {
    if (-not $adb -and (Test-Path $c)) { $adb = $c }
}
if (-not $adb) { Write-Output "ERROR: adb not found (install Android platform-tools and put it on PATH)."; exit 1 }

# --- device
if (-not $Serial) {
    $devs = @(& $adb devices | Select-Object -Skip 1 | Where-Object { $_ -match '^\S+\s+device$' } |
              ForEach-Object { ($_ -split '\s+')[0] })
    if ($devs.Count -ne 1) {
        Write-Output "ERROR: $($devs.Count) adb devices online; need exactly one (or pass -Serial ip:port)."
        & $adb devices
        exit 1
    }
    $Serial = $devs[0]
}
function Invoke-Adb { & $adb -s $Serial @args 2>&1 }
function Get-RemoteList($path) { @(Invoke-Adb shell ls $path | ForEach-Object { "$_".Trim() } | Where-Object { $_ }) }

# --- local folders
if (-not $Root) { $Root = $env:EYELAB_CAMPAIGN_DATA }
if (-not $Root) { $Root = Join-Path $PSScriptRoot "..\python\campaign_runs" }
$Root = [System.IO.Path]::GetFullPath($Root)
$localRuns = Join-Path $Root "runs\BeamProRuns"
$incoming = Join-Path $Root ".incoming"
$partLocal = Join-Path $Root "runs\calibration"
New-Item -ItemType Directory -Force $localRuns, $incoming, $partLocal | Out-Null
Write-Output "Device $Serial -> $Root"

# --- runs
$remote = Get-RemoteList $remoteRuns
$have = @(Get-ChildItem $localRuns -Directory | ForEach-Object Name)
$kinds = '^\d{8}_\d{6}_(mark|pcal|pcheck|ptrim|pvis)$'
$new = @($remote | Where-Object { $_ -match '^\d{8}_\d{6}_\w+$' -and $have -notcontains $_ } |
         Where-Object { $All -or $_ -match $kinds } |
         Where-Object { -not $Since -or $_.Substring(0, 8) -ge $Since } | Sort-Object)
$pulled = 0; $failed = @(); $skipped = @(); $bytes = 0
foreach ($run in $new) {
    $done = "$(Invoke-Adb shell ls "$remoteRuns/$run/run.json")" -notmatch "No such file"
    if (-not $done) { $skipped += $run; continue }
    $want = [int]("$(Invoke-Adb shell "find $remoteRuns/$run -type f | wc -l")".Trim())
    $tmp = Join-Path $incoming $run
    if (Test-Path $tmp) { Remove-Item -Recurse -Force $tmp }
    Write-Output ("[{0:HH:mm:ss}] pulling {1} ({2} files)" -f (Get-Date), $run, $want)
    Invoke-Adb pull "$remoteRuns/$run" $incoming | Select-Object -Last 1 | Out-Null
    $files = @(Get-ChildItem $tmp -Recurse -File -ErrorAction SilentlyContinue)
    if ($files.Count -eq $want -and $want -gt 0) {
        Move-Item $tmp (Join-Path $localRuns $run)
        $bytes += ($files | Measure-Object Length -Sum).Sum
        $pulled++
    } else {
        $failed += "$run ($($files.Count) of $want files; left in .incoming, pull again)"
    }
}
foreach ($l in ($remote | Where-Object { $_ -like "app_log_*" -and (-not $Since -or $_.Substring(8, 8) -ge $Since) })) {
    if (-not (Test-Path (Join-Path $localRuns $l))) { Invoke-Adb pull "$remoteRuns/$l" (Join-Path $localRuns $l) | Out-Null }
}

# --- campaign table and participant calibrations (small: pulled every time)
Invoke-Adb pull "$pkgFiles/campaign/sheets_used.csv" (Join-Path $Root "sheets_used.csv") | Out-Null
Invoke-Adb pull "$pkgFiles/calibration/participants" $partLocal | Out-Null

# --- report
Write-Output ("Pulled {0} new run(s), {1:N1} GB. Already here: {2}." -f $pulled, ($bytes / 1GB), $have.Count)
if ($skipped.Count) { Write-Output ("Still recording (pull again later): " + ($skipped -join ", ")) }
foreach ($f in $failed) { Write-Output "INCOMPLETE: $f" }
$df = "$(Invoke-Adb shell df -k /sdcard | Select-Object -Last 1)" -split '\s+'
if ($df.Count -ge 4) {
    $freeGB = [math]::Round([double]$df[3] / 1MB, 1)
    Write-Output "Beam Pro free space: $freeGB GB (about 3 GB per participant)"
    if ($freeGB -lt $WarnDeviceFreeGB) { Write-Output "WARNING: Beam Pro below $WarnDeviceFreeGB GB free. Back up, then clear old runs (T7.0 14.19)." }
}
$drive = Get-PSDrive -Name ($Root.Substring(0, 1)) -ErrorAction SilentlyContinue
if ($drive) { Write-Output ("This PC, drive {0}: {1:N1} GB free" -f $drive.Name, ($drive.Free / 1GB)) }
if ($failed.Count) { exit 2 }
exit 0
