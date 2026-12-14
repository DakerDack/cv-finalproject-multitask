$ErrorActionPreference = 'Stop'
$taskRoot = (Resolve-Path -LiteralPath 'D:\CV_FinalProject').Path.TrimEnd('\')
$backupRoot = (Resolve-Path -LiteralPath (Join-Path $taskRoot 'delivery\cloud_backup_20261214')).Path.TrimEnd('\')
$records = @()
foreach ($name in @('full_download_verification', 'sample_restore', 'local_fixture_restored')) {
    $target = [IO.Path]::GetFullPath((Join-Path $backupRoot $name))
    if (-not $target.StartsWith($backupRoot + '\', [StringComparison]::OrdinalIgnoreCase)) { throw 'Unsafe target' }
    if (-not (Test-Path -LiteralPath $target)) { continue }
    if ((Resolve-Path -LiteralPath $target).Path.TrimEnd('\') -ne $target) { throw 'Unexpected resolved path' }
    if ((Get-Item -LiteralPath $target -Force).Attributes -band [IO.FileAttributes]::ReparsePoint) { throw 'Reparse point' }
    $receipt = Join-Path $target 'RESTORE_VERIFICATION.json'
    if (Test-Path -LiteralPath $receipt) {
        $record = Get-Content -LiteralPath $receipt -Raw | ConvertFrom-Json
        if ($name -ne 'local_fixture_restored') {
            $record.status = 'CANCELLED_BY_USER_NO_FURTHER_DOWNLOADS'
            $record | Add-Member -NotePropertyName cancellation_reason -NotePropertyValue 'User explicitly requested upload only and no recovery downloads because local space is limited' -Force
        }
        $record | ConvertTo-Json -Depth 12 | Set-Content -LiteralPath (Join-Path $backupRoot ($name + '_partial_receipt.json')) -Encoding utf8
    }
    $children = @(Get-ChildItem -LiteralPath $target -Force -Recurse)
    if ($children | Where-Object { $_.Attributes -band [IO.FileAttributes]::ReparsePoint } | Select-Object -First 1) { throw 'Nested reparse point' }
    $records += [PSCustomObject]@{ path = $target; bytes = ($children | Where-Object { -not $_.PSIsContainer } | Measure-Object -Property Length -Sum).Sum }
    Remove-Item -LiteralPath $target -Recurse -Force
}
$benchmark = [IO.Path]::GetFullPath((Join-Path $backupRoot 'benchmark_download.pt.download'))
if (-not $benchmark.StartsWith($backupRoot + '\', [StringComparison]::OrdinalIgnoreCase)) { throw 'Unsafe benchmark target' }
if (Test-Path -LiteralPath $benchmark) {
    $records += [PSCustomObject]@{ path = $benchmark; bytes = (Get-Item -LiteralPath $benchmark).Length }
    Remove-Item -LiteralPath $benchmark -Force
}
$result = [PSCustomObject]@{ status = 'PASS_USER_CANCELLED_DOWNLOADS_AND_TEMPORARIES_REMOVED'; removed = $records; free_after = (Get-PSDrive -Name D).Free }
$result | ConvertTo-Json -Depth 6 | Set-Content -LiteralPath (Join-Path $backupRoot 'download_work_cleanup_receipt.json') -Encoding utf8
$result | ConvertTo-Json -Depth 6
