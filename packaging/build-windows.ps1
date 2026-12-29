$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
$out = Join-Path $root 'dist\FRReact-1.0'
$compiler = Join-Path $env:SystemRoot 'Microsoft.NET\Framework64\v4.0.30319\csc.exe'
$exe = Join-Path $out 'FRReact-Setup.exe'
$payload = Join-Path $out 'FRReact-source.zip'
$icon = Join-Path $root 'frreact_desktop\assets\FRReact.ico'
$entry = Join-Path $out 'frreact.exe'
& $compiler /nologo /optimize+ /platform:x64 /target:exe "/out:$entry" "/win32icon:$icon" (Join-Path $PSScriptRoot 'Entry.cs')
if ($LASTEXITCODE -ne 0) { throw "Windows entry compilation failed" }
& $compiler /nologo /optimize+ /platform:x64 /target:winexe /r:Microsoft.CSharp.dll /r:System.Windows.Forms.dll /r:System.Drawing.dll /r:System.IO.Compression.dll /r:System.IO.Compression.FileSystem.dll "/out:$exe" "/win32icon:$icon" "/resource:$payload,FRReact-source.zip" "/resource:$entry,frreact.exe" (Join-Path $PSScriptRoot 'Setup.cs')
if ($LASTEXITCODE -ne 0) { throw "Windows setup compilation failed" }
Get-FileHash -Algorithm SHA256 -Path $exe
