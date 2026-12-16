# Render Japanese text to a WAV file with a Windows OneCore voice (the same voices Chrome offers: Microsoft Ayumi,
# Haruka, Ichiro, Sayaka), so the page can check the pitch of the model it plays against the pattern it judges
#.
# Called by server.py (/api/voice_wav). Text comes in a UTF-8 file, so no quoting problems on the command line.
#   powershell -NoProfile -File tts_render.ps1 -TextFile t.txt -Voice Ayumi -Rate 0.8 -Out x.wav
param([string]$TextFile, [string]$Voice = "Ayumi", [double]$Rate = 1.0, [string]$Out)
$ErrorActionPreference = "Stop"
Add-Type -AssemblyName System.Runtime.WindowsRuntime
[void][Windows.Media.SpeechSynthesis.SpeechSynthesizer, Windows.Media.SpeechSynthesis, ContentType = WindowsRuntime]
$text = [IO.File]::ReadAllText($TextFile, [Text.Encoding]::UTF8)
$s = New-Object Windows.Media.SpeechSynthesis.SpeechSynthesizer
$v = [Windows.Media.SpeechSynthesis.SpeechSynthesizer]::AllVoices | Where-Object { $_.Language -eq "ja-JP" -and $_.DisplayName -like "*$Voice*" } | Select-Object -First 1
if (-not $v) { $v = [Windows.Media.SpeechSynthesis.SpeechSynthesizer]::AllVoices | Where-Object { $_.Language -eq "ja-JP" } | Select-Object -First 1 }
$s.Voice = $v
$s.Options.SpeakingRate = [Math]::Max(0.5, [Math]::Min(6.0, $Rate))
$asTask = [System.WindowsRuntimeSystemExtensions].GetMethods() | Where-Object {
  $_.Name -eq "AsTask" -and $_.GetParameters().Count -eq 1 -and $_.GetParameters()[0].ParameterType.Name -eq 'IAsyncOperation`1' } | Select-Object -First 1
$task = $asTask.MakeGenericMethod([Windows.Media.SpeechSynthesis.SpeechSynthesisStream]).Invoke($null, @($s.SynthesizeTextToStreamAsync($text)))
[void]$task.Wait(15000)
$st = [System.IO.WindowsRuntimeStreamExtensions]::AsStreamForRead($task.Result)
$ms = New-Object IO.MemoryStream
$st.CopyTo($ms)
[IO.File]::WriteAllBytes($Out, $ms.ToArray())
Write-Output $v.DisplayName
