# The local model (Ollama in WSL Ubuntu) in the taskbar's hidden icons. 
# Green: on, a model loaded on the GPU. Teal: on, nothing loaded. Grey: off. Blue: working.
# Right-click: Start / Free the GPU (unload, keeps it on) / Stop (shuts WSL Ubuntu down: all of Local AI, the chat page
# and image tool too). Double-click: Start if it's off.
# Start is what "Start Local AI.cmd" does, minus opening the chat page: a hidden "wsl -d Ubuntu -- sleep infinity" keeps
# WSL up; Ollama starts with it.
# Run: powershell -NoProfile -STA -WindowStyle Hidden -ExecutionPolicy Bypass -File tools\model_tray.ps1
Add-Type -AssemblyName System.Windows.Forms, System.Drawing

$mutex = New-Object System.Threading.Mutex($false, "Local\LocalModelTray")
if (-not $mutex.WaitOne(0)) { exit }  # one icon only

$Ollama = "http://127.0.0.1:11434"

function Get-Json($path) {
    try { Invoke-RestMethod -TimeoutSec 2 ($Ollama + $path) } catch { $null }
}

function New-TrayIcon($color) {
    $bmp = New-Object System.Drawing.Bitmap 32, 32
    $g = [System.Drawing.Graphics]::FromImage($bmp)
    $g.SmoothingMode = "AntiAlias"; $g.TextRenderingHint = "AntiAliasGridFit"
    $g.FillEllipse((New-Object System.Drawing.SolidBrush $color), 0, 0, 31, 31)
    $f = New-Object System.Drawing.Font("Segoe UI", 13, [System.Drawing.FontStyle]::Bold, [System.Drawing.GraphicsUnit]::Pixel)
    $sf = New-Object System.Drawing.StringFormat; $sf.Alignment = "Center"; $sf.LineAlignment = "Center"
    $g.DrawString("AI", $f, [System.Drawing.Brushes]::White, (New-Object System.Drawing.RectangleF(0, 1, 32, 32)), $sf)
    $g.Dispose()
    [System.Drawing.Icon]::FromHandle($bmp.GetHicon())
}
$Icons = @{
    loaded = New-TrayIcon ([System.Drawing.Color]::FromArgb(46, 125, 62))
    on     = New-TrayIcon ([System.Drawing.Color]::FromArgb(40, 140, 140))
    off    = New-TrayIcon ([System.Drawing.Color]::FromArgb(120, 120, 120))
    busy   = New-TrayIcon ([System.Drawing.Color]::FromArgb(60, 110, 170))
}

function Get-KeepAlive {
    @(Get-CimInstance Win32_Process -Filter "Name = 'wsl.exe'" | Where-Object { $_.CommandLine -like "*sleep infinity*" })
}
function Start-Model {
    if (-not (Get-KeepAlive)) {
        Start-Process -FilePath "wsl.exe" -ArgumentList "-d", "Ubuntu", "--", "sleep", "infinity" -WindowStyle Hidden
    }
}
function Wait-Model($secs) {
    $t = (Get-Date).AddSeconds($secs)
    while ((Get-Date) -lt $t) {
        if (Get-Json "/api/version") { return $true }
        Start-Sleep -Milliseconds 700; [System.Windows.Forms.Application]::DoEvents()
    }
    $false
}
function Unload-Models {
    $ps = Get-Json "/api/ps"
    foreach ($m in @($ps.models)) {
        if ($m.name) {
            $body = @{ model = $m.name; keep_alive = 0 } | ConvertTo-Json
            try { $null = Invoke-RestMethod -Method Post -TimeoutSec 20 -ContentType "application/json" -Body $body ($Ollama + "/api/generate") } catch {}
        }
    }
}
function Stop-Model {
    Get-KeepAlive | ForEach-Object { Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue }
    & wsl.exe --terminate Ubuntu | Out-Null
}

$ni = New-Object System.Windows.Forms.NotifyIcon
$ni.Icon = $Icons.off; $ni.Text = "Local model"; $ni.Visible = $true
$menu = New-Object System.Windows.Forms.ContextMenuStrip
$status = $menu.Items.Add("checking..."); $status.Enabled = $false
$null = $menu.Items.Add("-")
$miStart = $menu.Items.Add("Start the local model")
$miFree = $menu.Items.Add("Free the GPU (unload the model, keep it on)")
$miStop = $menu.Items.Add("Stop (shuts down WSL: all of Local AI)")
$null = $menu.Items.Add("-")
$miQuit = $menu.Items.Add("Remove this icon (the model keeps its state)")
$ni.ContextMenuStrip = $menu

function Update-State {
    $v = Get-Json "/api/version"
    if (-not $v) {
        $ni.Icon = $Icons.off; $s = "Local model: off"
        $miStart.Enabled = $true; $miFree.Enabled = $false; $miStop.Enabled = [bool](Get-KeepAlive)
    } else {
        $ps = Get-Json "/api/ps"
        $names = @($ps.models | Where-Object { $_.name } | ForEach-Object {
            $gb = if ($_.size_vram) { " ({0:N1} GB)" -f ($_.size_vram / 1GB) } else { "" }; $_.name + $gb })
        if ($names.Count) { $ni.Icon = $Icons.loaded; $s = "On, loaded: " + ($names -join ", ") }
        else { $ni.Icon = $Icons.on; $s = "On, nothing loaded (GPU free)" }
        $miStart.Enabled = $false; $miFree.Enabled = [bool]$names.Count; $miStop.Enabled = $true
    }
    $status.Text = $s
    $tip = "Local model: " + $s; if ($tip.Length -gt 63) { $tip = $tip.Substring(0, 63) }
    $ni.Text = $tip
}
function Busy($what) { $ni.Icon = $Icons.busy; $status.Text = $what; $ni.Text = "Local model: " + $what }

$miStart.add_Click({
    Busy "starting..."; Start-Model
    if (-not (Wait-Model 120)) { $ni.ShowBalloonTip(6000, "Local model", "Ollama didn't answer within 2 minutes. Try 'Start Local AI.cmd' to see what happens.", "Warning") }
    Update-State })
$miFree.add_Click({ Busy "unloading..."; Unload-Models; Update-State })
$miStop.add_Click({ Busy "stopping..."; Stop-Model; Start-Sleep -Seconds 1; Update-State })
$miQuit.add_Click({ $ni.Visible = $false; [System.Windows.Forms.Application]::Exit() })
$ni.add_DoubleClick({ if (-not (Get-Json "/api/version")) { $miStart.PerformClick() } })

$timer = New-Object System.Windows.Forms.Timer
$timer.Interval = 10000
$timer.add_Tick({ Update-State })
$timer.Start()
Update-State
[System.Windows.Forms.Application]::Run()
$ni.Dispose(); $mutex.ReleaseMutex()
