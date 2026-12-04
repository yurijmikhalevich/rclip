param (
    [string]$Version,
    [ValidateSet("x64", "arm64")]
    [string]$Arch
)
if (-not $Version -or -not $Arch) {
    throw "Usage: build-msi.ps1 <version> <x64|arm64>"
}

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"
$currentDir = Get-Location

$templatePath = Join-Path -Path $currentDir -ChildPath "release-utils\windows\template.aip"

$advinst = New-Object -ComObject AdvancedInstaller
$project = $advinst.LoadProject($templatePath)
# MSI versions are numeric; manual runs build the MSIs of pre-releases too
$project.ProductDetails.Version = $Version -replace "-.*"
$project.ProductDetails.UpgradeCode.UpgradeCode = "{7C6C2996-8E43-4D30-8D67-1A347DCFEEBF}"

$packageType, $target = @{ x64 = "amd64", "x86_64-pc-windows-msvc"; arm64 = "arm64", "aarch64-pc-windows-msvc" }[$Arch]
$project.InstallParameters.PackageType = $packageType

$buildPath = Join-Path -Path $currentDir -ChildPath "dist\rclip-$target"
$project.FilesComponent.AddFolderContentS("appdir", $buildPath)

$pathEnvVar = $project.Environment.NewVariable("PATH", "[APPDIR]")
$pathEnvVar.InstallOperationType = "CreateOrUpdate"
$pathEnvVar.RemoveOnUninstall = $true
$pathEnvVar.IsSystemVariable = $false
$pathEnvVar.UpdateOperationType = "Append"
$pathEnvVar.Separator = ";"

$msiBuildPath = Join-Path -Path $currentDir -ChildPath "build-msi"
if (-not (Test-Path -Path $msiBuildPath -PathType Container)) {
    New-Item -Path $msiBuildPath -ItemType Directory
}

$projectFile = Join-Path -Path $msiBuildPath -ChildPath "rclip.aip"
$project.SaveAs($projectFile)
$project.Build()
Move-Item -Force -Path (Join-Path -Path $msiBuildPath -ChildPath "rclip-SetupFiles\rclip.msi") -Destination (Join-Path -Path $msiBuildPath -ChildPath "rclip-$Arch.msi")
