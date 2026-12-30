#requires -Version 5.1
[CmdletBinding()]
param([string]$Output, [string]$CameraInstaller)
$ErrorActionPreference = 'Stop'
Add-Type -AssemblyName System.IO.Compression.FileSystem
Add-Type -AssemblyName System.IO.Compression
$dist = (Resolve-Path -LiteralPath "$PSScriptRoot\..\dist").Path
if (!$Output) {
    $Output = Join-Path $dist 'LumaSensor-Installer'
    if ($CameraInstaller) { $Output = Join-Path $dist 'LumaSensor-Setup-x64' }
}
$Output = [IO.Path]::GetFullPath($Output)
$driver = $null
if ($CameraInstaller) {
    $driver = (Get-Item -LiteralPath $CameraInstaller).FullName
    . "$PSScriptRoot\galaxy.ps1"
    Assert-GalaxyRuntime $driver
}
foreach ($item in 'bin\LumaLineSensor.exe','bin\config\camera.ini','bin\platforms\qwindows.dll','bin\customer.exe') {
    if (!(Test-Path -LiteralPath "$dist\$item" -PathType Leaf)) { throw "Missing dist\$item" }
}

# Only include application files. dist can also contain earlier extracted installers.
$tempZip = "$Output.$([guid]::NewGuid().ToString('N')).zip"
$archive = [IO.Compression.ZipFile]::Open($tempZip, 'Create')
try {
    foreach ($name in 'Install.bat','Uninstall.bat','install.ps1','uninstall.ps1','galaxy.ps1','README.md') {
        [void][IO.Compression.ZipFileExtensions]::CreateEntryFromFile($archive, "$PSScriptRoot\$name", $name)
    }
    foreach ($part in 'bin','sdk','docs','licenses','README-Windows.txt') {
        foreach ($file in Get-ChildItem -LiteralPath "$dist\$part" -File -Recurse) {
            $path = $file.FullName.Substring($dist.Length + 1).Replace('\','/')
            [void][IO.Compression.ZipFileExtensions]::CreateEntryFromFile($archive, $file.FullName, "payload/$path")
        }
    }
    if ($driver) {
        [void][IO.Compression.ZipFileExtensions]::CreateEntryFromFile(
            $archive, $driver, "drivers/$GalaxyFileName", [IO.Compression.CompressionLevel]::NoCompression)
    }
    $metadata = [ordered]@{
        product = 'LumaLineSensor'
        version = '0.1.0'
        cameraInstallerIncluded = [bool]$driver
        usage = 'Extract the entire archive and double-click Install.bat'
    }
    if ($driver) { $metadata['driverSHA256'] = $GalaxyHash }
    $json = $metadata | ConvertTo-Json
    $writer = [IO.StreamWriter]::new($archive.CreateEntry('package.json').Open())
    try { $writer.Write($json) } finally { $writer.Dispose() }
} finally {
    $archive.Dispose()
}
Move-Item -LiteralPath $tempZip -Destination "$Output.zip" -Force
Set-Content -LiteralPath "$Output.manifest.json" -Value $json -Encoding UTF8
Write-Host "Created $Output.zip"
