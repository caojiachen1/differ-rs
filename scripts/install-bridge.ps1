[CmdletBinding()]
param(
    [string] $ExtensionPath = (Join-Path $PSScriptRoot '..\..\img2comfy'),
    [ValidatePattern('^[a-p]{32}$')][string] $ExtensionId,
    [string] $ComfyRoot,
    [string[]] $Libraries = @(),
    [switch] $Uninstall
)
$ErrorActionPreference = 'Stop'
$name = 'org.differ.img2comfy'
$dir = Join-Path $env:LOCALAPPDATA 'Differ\img2comfy'
$manifest = Join-Path $dir "$name.json"
$config = Join-Path $dir 'differ-bridge.json'
$binary = Join-Path $dir 'differ-bridge.exe'
$keys = @("HKCU:\Software\Google\Chrome\NativeMessagingHosts\$name", "HKCU:\Software\Microsoft\Edge\NativeMessagingHosts\$name")
if ($Uninstall) {
    foreach ($key in $keys) {
        if ((Test-Path -LiteralPath $key) -and (Get-Item -LiteralPath $key).GetValue('') -eq $manifest) {
            Remove-Item -LiteralPath $key
        }
    }
    foreach ($file in @($manifest,$config,$binary)) {
        if (Test-Path -LiteralPath $file -PathType Leaf) { Remove-Item -LiteralPath $file }
    }
    return
}
function Resolve-LibraryDirectory([string]$Path) {
    if (!(Test-Path -LiteralPath $Path -PathType Container)) { throw "Directory not found: $Path" }
    return (Get-Item -LiteralPath $Path).FullName
}
if (!$ComfyRoot) { throw 'Specify -ComfyRoot with the local ComfyUI directory containing input and output.' }
$inputRoot = Resolve-LibraryDirectory (Join-Path $ComfyRoot 'input')
$outputRoot = Resolve-LibraryDirectory (Join-Path $ComfyRoot 'output')
$extras = @($Libraries | ForEach-Object { Resolve-LibraryDirectory $_ })
if (!$ExtensionId) {
    $path = Resolve-LibraryDirectory $ExtensionPath
    $ext = Get-Content -LiteralPath (Join-Path $path 'manifest.json') -Raw -Encoding UTF8 | ConvertFrom-Json
    if ($ext.background.service_worker -ne 'background.js' -or $ext.permissions -notcontains 'nativeMessaging') { throw 'Select the img2comfy extension directory.' }
    $bytes = [Text.Encoding]::Unicode.GetBytes($path)
    if ($ext.key) { $bytes = [Convert]::FromBase64String($ext.key) }
    $sum = [Security.Cryptography.SHA256]::Create().ComputeHash($bytes)
    $ExtensionId = -join ($sum[0..15] | ForEach-Object { [char](97 + ($_ -shr 4)); [char](97 + ($_ -band 15)) })
}
$origin = "chrome-extension://$ExtensionId/"
$source = Join-Path $PSScriptRoot '..\target\release\differ-bridge.exe'
if (!(Test-Path -LiteralPath $source)) { throw 'Run cargo build --release --locked --bin differ-bridge first.' }
New-Item -Path $dir -ItemType Directory -Force | Out-Null
Copy-Item -LiteralPath $source -Destination $binary -Force
$utf8 = [Text.UTF8Encoding]::new($false)
$data = @{origin=$origin; input=$inputRoot; output=$outputRoot; libraries=$extras}
# Keep the options page's choices across upgrades of the same installation.
if ((Test-Path -LiteralPath $config) -and !$PSBoundParameters.ContainsKey('Libraries')) {
    $old = Get-Content -LiteralPath $config -Raw -Encoding UTF8 | ConvertFrom-Json
    if ($old.origin -eq $origin -and $old.input -ceq $inputRoot -and $old.output -ceq $outputRoot) {
        if ($old.selection) { $data.selection = @($old.selection) }
        elseif ($old.libraries) { $data.libraries = @($old.libraries) }
    }
}
[IO.File]::WriteAllText($config, ($data | ConvertTo-Json -Depth 6), $utf8)
$data = @{name=$name; description='Differ local image lookup'; path=$binary; type='stdio'; allowed_origins=@($origin)}
[IO.File]::WriteAllText($manifest, ($data | ConvertTo-Json -Depth 6), $utf8)
foreach ($key in $keys) {
    New-Item -Path $key -Force | Out-Null
    Set-Item -LiteralPath $key -Value $manifest
}
Write-Output "Registered $name for $origin (Chrome and Edge, current user)"
