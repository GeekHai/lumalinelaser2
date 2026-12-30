$GalaxyFileName = 'Galaxy_Windows_Runtime_CN_32bits-64bits_2.6.2611.9241.exe'
$GalaxyHash = '46DDED39C4BC7657ADBA345D9B21382AF5B25E675E5856F54E156404B50975D5'

function Assert-GalaxyRuntime([string]$Path) {
    if (!(Test-Path -LiteralPath $Path -PathType Leaf)) { throw "Missing Galaxy Runtime: $Path" }
    $sha = [Security.Cryptography.SHA256]::Create()
    $file = [IO.File]::OpenRead($Path)
    try {
        $hash = [BitConverter]::ToString($sha.ComputeHash($file)).Replace('-', '')
    } finally {
        $file.Dispose()
        $sha.Dispose()
    }
    if ($hash -ne $GalaxyHash) {
        throw "Galaxy Runtime failed SHA-256 verification. Setup stopped."
    }
}

function Get-GalaxyInstallation {
    $keys = 'HKLM:\SOFTWARE\Microsoft\Windows\CurrentVersion\Uninstall',
            'HKLM:\SOFTWARE\WOW6432Node\Microsoft\Windows\CurrentVersion\Uninstall',
            'HKCU:\SOFTWARE\Microsoft\Windows\CurrentVersion\Uninstall'
    foreach ($key in $keys) {
        if (!(Test-Path -LiteralPath $key)) { continue }
        foreach ($entry in Get-ItemProperty -Path "$key\*") {
            if ($entry.DisplayName -match '^(DAHENG\s+)?Galaxy\s*(Windows\s*)?(Runtime|SDK)') {
                return $entry.DisplayName
            }
        }
    }
}

function Install-GalaxyRuntime([string]$Path) {
    $existing = Get-GalaxyInstallation
    if ($existing) {
        Write-Host "Keeping existing $existing. Skipping Galaxy Runtime."
        return 0
    }
    Assert-GalaxyRuntime $Path
    $log = Join-Path ([IO.Path]::GetTempPath()) "Luma-Galaxy-$PID.log"
    Write-Host "Installing Galaxy Runtime 2.6.2611.9241. Log: $log"
    $options = '/SP- /VERYSILENT /NORESTART /RESTARTEXITCODE=3010 /LOG="' + $log + '"'
    $proc = Start-Process -FilePath $Path -WorkingDirectory (Split-Path -Parent $Path) `
        -ArgumentList $options -Wait -PassThru
    if ($proc.ExitCode -notin 0,3010) {
        throw "Galaxy Runtime returned $($proc.ExitCode). See $log"
    }
    return $proc.ExitCode
}
