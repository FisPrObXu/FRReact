$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
$out = Join-Path $root 'dist\desktop-preview'
$compiler = Join-Path $env:SystemRoot 'Microsoft.NET\Framework64\v4.0.30319\csc.exe'
$exe = Join-Path $out 'FRReact-Setup.exe'
$payload = Join-Path $out 'FRReact.tar.gz'
$icon = Join-Path $root 'frreact_desktop\assets\FRReact.ico'
$bootstrap = Join-Path $PSScriptRoot 'launch.py'
$src = Join-Path $PSScriptRoot 'Setup.cs'
& $compiler /nologo /optimize+ /platform:x64 /target:exe /r:Microsoft.CSharp.dll "/out:$exe" "/win32icon:$icon" "/resource:$icon,FRReact.ico" "/resource:$payload,FRReact.tar.gz" "/resource:$bootstrap,launch.py" $src
if ($LASTEXITCODE -ne 0) { throw "Windows setup compilation failed" }
Get-FileHash -Algorithm SHA256 -Path $exe
