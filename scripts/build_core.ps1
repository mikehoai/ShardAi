<#
.SYNOPSIS
    Build `core-engine/main.py` into a standalone PyInstaller Onefile binary
    and rename it to Tauri's externalBin target-triple convention on Windows.
.EXAMPLE
    .\scripts\build_core.ps1
    .\scripts\build_core.ps1 -TargetTriple x86_64-pc-windows-msvc -PythonExe core-engine\.venv\Scripts\python.exe
#>
[CmdletBinding()]
param(
    [string]$TargetTriple = "",
    [string]$PythonExe = "",
    [switch]$InstallPyInstaller
)

$ErrorActionPreference = "Stop"

$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$CoreDir = Join-Path $RepoRoot "core-engine"
$BinariesDir = Join-Path $RepoRoot "src-tauri\binaries"
$CliDistDir = Join-Path $RepoRoot "dist\cli"
$PyInstallerDistDir = Join-Path $CoreDir "dist"
$PyInstallerWorkDir = Join-Path $CoreDir "build\pyinstaller"

if (-not $PythonExe) {
    $VenvPython = Join-Path $CoreDir ".venv\Scripts\python.exe"
    if (Test-Path $VenvPython) {
        $PythonExe = $VenvPython
    } else {
        $PythonExe = "python"
    }
}

if (-not $TargetTriple) {
    $Arch = $env:PROCESSOR_ARCHITECTURE
    if ($env:PROCESSOR_ARCHITEW6432) {
        $Arch = $env:PROCESSOR_ARCHITEW6432
    }
    switch -Regex ($Arch) {
        "ARM64" { $TargetTriple = "aarch64-pc-windows-msvc" }
        default { $TargetTriple = "x86_64-pc-windows-msvc" }
    }
}

Write-Host "==> Target Triple : $TargetTriple"
Write-Host "==> Python        : $PythonExe"

if ($InstallPyInstaller) {
    & $PythonExe -m pip install "pyinstaller>=6.10.0"
}

& $PythonExe -m PyInstaller --version | Out-Null
if ($LASTEXITCODE -ne 0) {
    throw "PyInstaller is not installed in $PythonExe. Run 'pip install pyinstaller' or pass -InstallPyInstaller."
}

New-Item -ItemType Directory -Force -Path $BinariesDir, $CliDistDir, $PyInstallerWorkDir | Out-Null

$PyInstallerArgs = @(
    "-m", "PyInstaller",
    "--noconfirm",
    "--clean",
    "--onefile",
    "--name", "core-engine",
    "--distpath", $PyInstallerDistDir,
    "--workpath", $PyInstallerWorkDir,
    "--specpath", $PyInstallerWorkDir,
    "--paths", $CoreDir,
    "--hidden-import", "uvicorn.logging",
    "--hidden-import", "uvicorn.loops",
    "--hidden-import", "uvicorn.loops.auto",
    "--hidden-import", "uvicorn.protocols",
    "--hidden-import", "uvicorn.protocols.http",
    "--hidden-import", "uvicorn.protocols.http.auto",
    "--hidden-import", "uvicorn.protocols.websockets",
    "--hidden-import", "uvicorn.protocols.websockets.auto",
    "--hidden-import", "uvicorn.lifespan",
    "--hidden-import", "uvicorn.lifespan.on",
    "--hidden-import", "typer",
    "--hidden-import", "click",
    "--hidden-import", "zeroconf",
    "--hidden-import", "zeroconf._utils.ipaddress",
    "--hidden-import", "zeroconf._handlers.answers",
    "--hidden-import", "llama_cpp",
    "--hidden-import", "iroh",
    "--hidden-import", "diffusers",
    "--hidden-import", "transformers",
    "--hidden-import", "accelerate",
    "--hidden-import", "gguf",
    "--hidden-import", "safetensors",
    "--hidden-import", "sentencepiece",
    "--hidden-import", "google.protobuf",
    "--hidden-import", "PIL",
    "--hidden-import", "imageio",
    "--hidden-import", "imageio_ffmpeg",
    "--collect-all", "llama_cpp",
    "--collect-all", "iroh",
    "--collect-data", "imageio_ffmpeg",
    "--collect-submodules", "diffusers",
    "--collect-submodules", "transformers",
    "--collect-submodules", "accelerate",
    "--collect-submodules", "gguf",
    "--collect-submodules", "safetensors",
    "--collect-submodules", "sentencepiece",
    "--collect-submodules", "zeroconf",
    "--collect-submodules", "shard_engine",
    "--collect-submodules", "models",
    "--collect-submodules", "p2p",
    "--copy-metadata", "diffusers",
    "--copy-metadata", "transformers",
    "--copy-metadata", "accelerate",
    "--copy-metadata", "gguf",
    "--copy-metadata", "safetensors",
    "--copy-metadata", "huggingface-hub",
    "--copy-metadata", "tokenizers",
    "--copy-metadata", "sentencepiece",
    "--copy-metadata", "protobuf",
    "--copy-metadata", "torch",
    "--copy-metadata", "numpy",
    "--copy-metadata", "Pillow",
    "--copy-metadata", "regex",
    "--copy-metadata", "packaging",
    "--copy-metadata", "requests",
    "--copy-metadata", "tqdm",
    "--copy-metadata", "filelock",
    "--copy-metadata", "pyyaml",
    "--copy-metadata", "imageio",
    "--copy-metadata", "imageio-ffmpeg",
    (Join-Path $CoreDir "main.py")
)

Push-Location $CoreDir
try {
    & $PythonExe @PyInstallerArgs
    if ($LASTEXITCODE -ne 0) {
        throw "PyInstaller build failed with exit code $LASTEXITCODE"
    }
} finally {
    Pop-Location
}

$BuiltBinary = Join-Path $PyInstallerDistDir "core-engine.exe"
if (-not (Test-Path $BuiltBinary)) {
    throw "Expected PyInstaller output not found at $BuiltBinary"
}

$SidecarTarget = Join-Path $BinariesDir "core-engine-$TargetTriple.exe"
$CliTargetTriple = Join-Path $CliDistDir "shardai-$TargetTriple.exe"
$CliTargetShort = Join-Path $CliDistDir "shardai.exe"
$TauriReleaseDir = Join-Path $RepoRoot "src-tauri\target\release"

Copy-Item -Force -Path $BuiltBinary -Destination $SidecarTarget
Copy-Item -Force -Path $BuiltBinary -Destination $CliTargetTriple
Copy-Item -Force -Path $BuiltBinary -Destination $CliTargetShort
if (Test-Path $TauriReleaseDir) {
    $ReleaseSidecar = Join-Path $TauriReleaseDir "core-engine.exe"
    Copy-Item -Force -Path $BuiltBinary -Destination $ReleaseSidecar
    Write-Host "==> Tauri Release Sidecar updated: $ReleaseSidecar"
}

Write-Host "==> Tauri Sidecar binary ready   : $SidecarTarget"
Write-Host "==> Standalone CLI binary ready  : $CliTargetShort"
Write-Host "==> Target-triple CLI binary     : $CliTargetTriple"
Write-Host "==> Usage: shardai --help | shardai create --model llama-3.1-8b --ram 4"
