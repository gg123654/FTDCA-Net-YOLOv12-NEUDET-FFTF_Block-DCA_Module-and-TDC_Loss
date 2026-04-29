param(
  # Parent folder (as you requested): D:\...\555...-77
  [string]$SourceRoot = "D:\55555555555555555555555555555555\5555555555555555555555555555555\555555555-77",
  # Project folder inside SourceRoot. Set to "" to copy SourceRoot directly.
  [string]$SourceSubdir = "yolov12-main - 2",
  [string]$RepoUrl = "https://github.com/gg123654/FTDCA-Net-YOLOv12-NEUDET-FFTF_Block-DCA_Module-and-TDC_Loss.git",
  [string]$Branch = "main",
  # If set, will mirror (delete remote extra files not present locally). Default: safer "copy without delete".
  [switch]$Mirror,
  # If set, tries to skip large training outputs / model artifacts.
  [switch]$SkipLarge
  # Force TLS version for HTTPS clone/push on Windows (e.g., tlsv1.2).
  [string]$GitSslVersion = "tlsv1.2"
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

function Test-Git {
  $null = & git --version 2>$null
  if ($LASTEXITCODE -ne 0) { throw "git is not available in PATH. Please install Git for Windows or restart your shell." }
}

function Ensure-Dir($path) {
  if (-not (Test-Path -LiteralPath $path)) { throw "Directory not found: $path" }
}

Test-Git
Ensure-Dir -path $SourceRoot

$srcDir = if ([string]::IsNullOrWhiteSpace($SourceSubdir)) {
  $SourceRoot
} else {
  Join-Path $SourceRoot $SourceSubdir
}
Ensure-Dir -path $srcDir

$tempDir = Join-Path $env:TEMP ("ftdca-publish-" + [guid]::NewGuid().ToString("N"))
New-Item -ItemType Directory -Path $tempDir | Out-Null

Write-Host "Source: $srcDir"
Write-Host "Repo:   $RepoUrl"
Write-Host "Branch: $Branch"

try {
  # Clone remote repo into temp directory
  $cloneDir = Join-Path $tempDir "repo"
  Write-Host "Cloning to: $cloneDir"
  & git -c ("http.sslVersion={0}" -f $GitSslVersion) clone --depth 1 $RepoUrl $cloneDir | Out-Null

  # Create/switch to target branch locally
  Write-Host "Checking out branch: $Branch"
  & git -C $cloneDir checkout -B $Branch | Out-Null

  # Copy local files into the cloned repo
  $robocopyArgs = @()
  $robocopyArgs += $srcDir
  $robocopyArgs += $cloneDir

  if ($Mirror) {
    $robocopyArgs += "/MIR"
  } else {
    $robocopyArgs += "/E"
  }

  $robocopyArgs += "/R:2" "/W:2" "/NFL" "/NDL" "/NP"

  # Always avoid copying git metadata
  $robocopyArgs += "/XD" ".git"

  # Always avoid copying common model/weight artifacts to prevent GitHub size-limit rejections.
  $robocopyArgs += "/XF" "*.pt" "*.pth" "*.onnx" "*.engine" "*.tflite"

  if ($SkipLarge) {
    # Common heavy folders/artifacts for YOLO training
    $robocopyArgs += "/XD" "runs" "__pycache__" ".venv" "venv" ".idea"
    # Common large model artifacts
    $robocopyArgs += "/XF" "*.zip"
  }

  Write-Host "Copying files (robocopy)..."
  & robocopy @robocopyArgs | Out-Null

  # Commit & push
  Write-Host "Staging changes..."
  & git -C $cloneDir add -A | Out-Null

  # If there is nothing to commit, exit gracefully.
  & git -C $cloneDir diff --cached --quiet
  if ($LASTEXITCODE -eq 0) {
    Write-Host "No changes to commit. Exiting."
    return
  }

  $commitMsg = "Update YOLOv12-NEUDET code ($(Get-Date -Format 'yyyy-MM-dd HH:mm:ss'))"
  Write-Host "Committing..."
  & git -C $cloneDir commit -m $commitMsg | Out-Null

  Write-Host "Pushing..."
  & git -c ("http.sslVersion={0}" -f $GitSslVersion) -C $cloneDir push -u origin $Branch | Out-Null

  Write-Host "Done."
} finally {
  Write-Host "Cleaning temp directory..."
  Remove-Item -LiteralPath $tempDir -Recurse -Force | Out-Null
}

