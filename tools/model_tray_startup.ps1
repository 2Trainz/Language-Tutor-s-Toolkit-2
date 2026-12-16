# Starts the local model icon (tools\model_tray.ps1) with Windows: a shortcut in the Startup folder. Remove it with
# -Remove. 
param([switch]$Remove)
$lnk = Join-Path ([Environment]::GetFolderPath("Startup")) "Local Model Icon.lnk"
if ($Remove) { Remove-Item $lnk -ErrorAction SilentlyContinue; "removed: $lnk"; exit }
$tray = Join-Path $PSScriptRoot "model_tray.ps1"
$sh = New-Object -ComObject WScript.Shell
$s = $sh.CreateShortcut($lnk)
$s.TargetPath = "$env:SystemRoot\System32\WindowsPowerShell\v1.0\powershell.exe"
$s.Arguments = "-NoProfile -STA -WindowStyle Hidden -ExecutionPolicy Bypass -File `"$tray`""
$s.WorkingDirectory = Split-Path -Parent $PSScriptRoot
$s.WindowStyle = 7  # minimized
$s.Description = "Local model (Ollama in WSL) icon: start / free the GPU / stop"
$s.Save()
if (Test-Path $lnk) { "ok: $lnk" } else { "FAILED: $lnk" }
