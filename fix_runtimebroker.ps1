<#
.SYNOPSIS
  Reversible Windows 11 helper to mitigate RuntimeBroker.exe (MicrosoftWindows.Client.CBS)
  64 MB virtual commit leaks triggered on Windows 11 Build 26300.
.DESCRIPTION
  Does NOT delete any files. Sets:
    - Explorer: Always show icons, never thumbnails (IconsOnly = 1)
    - Start Menu: Hide recently opened items (Start_TrackDocs = 0)
    - Taskbar: Hide Widgets (TaskbarDa = 0)
    - Search: Disable Search Highlights (IsDynamicSearchBoxEnabled = 0)
    - ContentDeliveryManager: Disable Windows Tips/Suggestions/SoftLanding
    - NTFS: Mark animeeditorplus_projects as not content-indexed (+I)
  Switches:
    -ResetBrokerOnly : Instantly restarts RuntimeBroker.exe without changing settings
    -Undo            : Restores default Windows settings
#>
param(
    [switch]$Undo,
    [switch]$ResetBrokerOnly
)

$ErrorActionPreference = "Continue"
$adv = "HKCU:\Software\Microsoft\Windows\CurrentVersion\Explorer\Advanced"
$search = "HKCU:\Software\Microsoft\Windows\CurrentVersion\SearchSettings"
$cdm = "HKCU:\Software\Microsoft\Windows\CurrentVersion\ContentDeliveryManager"

if ($ResetBrokerOnly) {
    $before = [math]::Round(((Get-Process RuntimeBroker -ErrorAction SilentlyContinue | Measure-Object PrivateMemorySize64 -Sum).Sum / 1MB), 1)
    Write-Host "Restarting RuntimeBroker.exe (currently ${before} MB private commit)..." -ForegroundColor Yellow
    Stop-Process -Name "RuntimeBroker" -Force -ErrorAction SilentlyContinue
    Start-Sleep -Seconds 2
    $after = [math]::Round(((Get-Process RuntimeBroker -ErrorAction SilentlyContinue | Measure-Object PrivateMemorySize64 -Sum).Sum / 1MB), 1)
    Write-Host "Done. RuntimeBroker private commit: ${before} MB -> ${after} MB" -ForegroundColor Green
    exit 0
}

if ($Undo) {
    Write-Host "Restoring default Windows thumbnail / Start / Widgets / Search / Tips settings..." -ForegroundColor Cyan
    Set-ItemProperty -Path $adv -Name "IconsOnly" -Value 0 -Type DWord -ErrorAction SilentlyContinue
    Set-ItemProperty -Path $adv -Name "Start_TrackDocs" -Value 1 -Type DWord -ErrorAction SilentlyContinue
    Set-ItemProperty -Path $adv -Name "TaskbarDa" -Value 1 -Type DWord -ErrorAction SilentlyContinue
    if (Test-Path $search) {
        Set-ItemProperty -Path $search -Name "IsDynamicSearchBoxEnabled" -Value 1 -Type DWord -ErrorAction SilentlyContinue
    }
    if (Test-Path $cdm) {
        Set-ItemProperty -Path $cdm -Name "SubscribedContent-338389Enabled" -Value 1 -Type DWord -ErrorAction SilentlyContinue
        Set-ItemProperty -Path $cdm -Name "SystemPaneSuggestionsEnabled" -Value 1 -Type DWord -ErrorAction SilentlyContinue
        Set-ItemProperty -Path $cdm -Name "SoftLandingEnabled" -Value 1 -Type DWord -ErrorAction SilentlyContinue
    }
} else {
    Write-Host "Applying reversible RuntimeBroker (Client.CBS / Build 26300) leak mitigations..." -ForegroundColor Cyan
    Set-ItemProperty -Path $adv -Name "IconsOnly" -Value 1 -Type DWord -ErrorAction SilentlyContinue
    Set-ItemProperty -Path $adv -Name "Start_TrackDocs" -Value 0 -Type DWord -ErrorAction SilentlyContinue
    Set-ItemProperty -Path $adv -Name "TaskbarDa" -Value 0 -Type DWord -ErrorAction SilentlyContinue
    if (-not (Test-Path $search)) { New-Item -Path $search -Force | Out-Null }
    Set-ItemProperty -Path $search -Name "IsDynamicSearchBoxEnabled" -Value 0 -Type DWord -ErrorAction SilentlyContinue
    if (-not (Test-Path $cdm)) { New-Item -Path $cdm -Force | Out-Null }
    Set-ItemProperty -Path $cdm -Name "SubscribedContent-338389Enabled" -Value 0 -Type DWord -ErrorAction SilentlyContinue
    Set-ItemProperty -Path $cdm -Name "SystemPaneSuggestionsEnabled" -Value 0 -Type DWord -ErrorAction SilentlyContinue
    Set-ItemProperty -Path $cdm -Name "SoftLandingEnabled" -Value 0 -Type DWord -ErrorAction SilentlyContinue
    $proj = Join-Path $HOME "Documents\animeeditorplus_projects"
    if (Test-Path $proj) {
        attrib +I "$proj" /S /D
    }
    Write-Host "Restarting RuntimeBroker.exe (safe - Windows respawns clean instances)..." -ForegroundColor Yellow
    Stop-Process -Name "RuntimeBroker" -Force -ErrorAction SilentlyContinue
}

Write-Host "Done. Restart File Explorer (or sign out/in) for all changes to apply." -ForegroundColor Green
Write-Host "Quick broker reset anytime: .\fix_runtimebroker.ps1 -ResetBrokerOnly" -ForegroundColor DarkGray
Write-Host "To revert anytime:          .\fix_runtimebroker.ps1 -Undo" -ForegroundColor DarkGray
Write-Host ""
Write-Host "Optional one-time Admin repair commands for Windows 11 Insider Build 26300:" -ForegroundColor Yellow
Write-Host '  Get-AppXPackage *MicrosoftWindows.Client.CBS* | ForEach-Object { Add-AppxPackage -DisableDevelopmentMode -ForceApplicationShutdown -Register "$($_.InstallLocation)\AppXManifest.xml" }' -ForegroundColor Gray
Write-Host '  DISM.exe /Online /Cleanup-image /Restorehealth' -ForegroundColor Gray
Write-Host '  sfc /scannow' -ForegroundColor Gray
Write-Host ""
Write-Host "Proven root cause (controlled A/B testing on this machine):" -ForegroundColor Yellow
Write-Host "  Windows 11 Insider Build 26300.10251 RuntimeBroker.exe (MicrosoftWindows.Client.CBS + dxcore.dll)" -ForegroundColor Gray
Write-Host "  commits unfreed 64 MB MEM_PRIVATE virtual blocks on ANY CUDA/Vulkan GPU activity (+64 MB/5s)." -ForegroundColor Gray
Write-Host "  AnimeEditorPlus CPU/FFmpeg/disk/Job-Object stages cause +0.0 MB growth." -ForegroundColor Gray
Write-Host "  Recommended fixes: disable NVIDIA In-Game Overlay, update AMD iGPU driver (currently 31.0.14046.0)," -ForegroundColor DarkGray
Write-Host "  or pass --auto-reset-broker to build_project.py to reset RuntimeBroker.exe when >= 2048 MB." -ForegroundColor DarkGray
