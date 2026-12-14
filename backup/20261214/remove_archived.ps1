$ErrorActionPreference = 'Stop'
$taskRoot = (Resolve-Path -LiteralPath 'D:\CV_FinalProject').Path.TrimEnd('\')
$backupRoot = Join-Path $taskRoot 'delivery\cloud_backup_20261214'
$plan = Get-Content -LiteralPath (Join-Path $backupRoot 'archive_cleanup_plan.json') -Raw | ConvertFrom-Json
if ($plan.status -ne 'PASS_COMPLETE_REMOTE_BACKUP_AND_UNCHANGED_LOCAL_SOURCES') { throw 'Pre-delete verification did not pass.' }
$verification = Get-Content -LiteralPath (Join-Path $backupRoot 'full_download_verification\RESTORE_VERIFICATION.json') -Raw | ConvertFrom-Json
if ($verification.status -ne 'PASS_ANONYMOUS_FULL_PAYLOAD_VERIFICATION') { throw 'Full anonymous remote verification missing.' }
$manifestHash = (Get-FileHash -LiteralPath (Join-Path $backupRoot 'backup_manifest.json') -Algorithm SHA256).Hash.ToLowerInvariant()
if ($manifestHash -ne $plan.manifest_sha256 -or $manifestHash -ne $verification.manifest_sha256) { throw 'Manifest hash differs.' }
$beforeFree = (Get-PSDrive -Name D).Free
foreach ($target in $plan.targets) {
    $absolute = [IO.Path]::GetFullPath($target.path)
    if (-not $absolute.StartsWith($taskRoot + '\', [StringComparison]::OrdinalIgnoreCase)) { throw "Outside workspace: $absolute" }
    if ($absolute.StartsWith($backupRoot, [StringComparison]::OrdinalIgnoreCase)) { throw "Backup tool is protected: $absolute" }
    $resolved = (Resolve-Path -LiteralPath $absolute).Path.TrimEnd('\')
    if ($resolved -ne $absolute) { throw "Unexpected resolved path: $resolved" }
    if ((Get-Item -LiteralPath $resolved -Force).Attributes -band [IO.FileAttributes]::ReparsePoint) { throw "Reparse point: $resolved" }
}
$removed = @()
foreach ($target in $plan.targets) {
    if ($target.recursive) { Remove-Item -LiteralPath $target.path -Recurse -Force }
    else { Remove-Item -LiteralPath $target.path -Force }
    if (Test-Path -LiteralPath $target.path) { throw "Removal incomplete: $($target.path)" }
    $removed += $target.path
}
$result = [PSCustomObject]@{ status = 'PASS_ARCHIVED_FILES_REMOVED_AFTER_REMOTE_VERIFICATION'; free_before = $beforeFree; free_after = (Get-PSDrive -Name D).Free; bytes_from_plan = $plan.bytes; files_from_plan = $plan.files; manifest_sha256 = $manifestHash; removed_targets = $removed }
$result | ConvertTo-Json -Depth 6 | Set-Content -LiteralPath (Join-Path $backupRoot 'archive_cleanup_receipt.json') -Encoding utf8
$result | Select-Object status,free_before,free_after,bytes_from_plan,files_from_plan | ConvertTo-Json -Compress
