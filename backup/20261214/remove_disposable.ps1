$ErrorActionPreference = 'Stop'
$taskRoot = (Resolve-Path -LiteralPath 'D:\CV_FinalProject').Path.TrimEnd('\')
$backupRoot = Join-Path $taskRoot 'delivery\cloud_backup_20261214'
$relativeTargets = @(
    'delivery\final_20261214_v2\reproduction\.venv',
    'delivery\final_20261214_v2\wheelhouse',
    'delivery\final_20261214_v2\temp',
    'delivery\final_20261214_v2\pip_cache'
)
$inventory = Get-Content -LiteralPath (Join-Path $backupRoot 'inventory_before.json') -Raw | ConvertFrom-Json
$beforeFree = (Get-PSDrive -Name D).Free
$records = @()
foreach ($relativeTarget in $relativeTargets) {
    $candidate = [IO.Path]::GetFullPath((Join-Path $taskRoot $relativeTarget))
    if (-not $candidate.StartsWith($taskRoot + '\', [StringComparison]::OrdinalIgnoreCase)) { throw "Outside workspace: $candidate" }
    if (-not (Test-Path -LiteralPath $candidate)) { continue }
    $resolved = (Resolve-Path -LiteralPath $candidate).Path.TrimEnd('\')
    if ($resolved -ne $candidate) { throw "Unexpected resolved path: $resolved" }
    $item = Get-Item -LiteralPath $resolved -Force
    if ($item.Attributes -band [IO.FileAttributes]::ReparsePoint) { throw "Reparse point: $resolved" }
    $reparse = Get-ChildItem -LiteralPath $resolved -Force -Recurse | Where-Object { $_.Attributes -band [IO.FileAttributes]::ReparsePoint } | Select-Object -First 1
    if ($reparse) { throw "Nested reparse point: $($reparse.FullName)" }
    $prefix = $relativeTarget.Replace('\', '/') + '/'
    $members = @($inventory.files | Where-Object { $_.path.StartsWith($prefix, [StringComparison]::Ordinal) })
    $records += [PSCustomObject]@{ path = $resolved; files = $members.Count; bytes = ($members | Measure-Object -Property bytes -Sum).Sum; reason = 'Reinstallable dependency environment, duplicate verified wheels, or failed pip temporary downloads'; deleted = $false }
}
Copy-Item -LiteralPath (Join-Path $taskRoot 'delivery\final_20261214_v2\reproduction\.venv\pyvenv.cfg') -Destination (Join-Path $backupRoot 'removed_venv_pyvenv.cfg')
$records | ConvertTo-Json -Depth 5 | Set-Content -LiteralPath (Join-Path $backupRoot 'disposable_cleanup_plan.json') -Encoding utf8
foreach ($record in $records) {
    Remove-Item -LiteralPath $record.path -Recurse -Force
    if (Test-Path -LiteralPath $record.path) { throw "Removal incomplete: $($record.path)" }
    $record.deleted = $true
}
$result = [PSCustomObject]@{ status = 'PASS_DISPOSABLE_ONLY'; free_before = $beforeFree; free_after = (Get-PSDrive -Name D).Free; records = $records; preserved = @('All original inputs, experiments and checkpoints', 'Installation versions, official download URLs and verified hashes', 'Fresh-environment verification logs and receipts') }
$result | ConvertTo-Json -Depth 8 | Set-Content -LiteralPath (Join-Path $backupRoot 'disposable_cleanup_receipt.json') -Encoding utf8
$result | ConvertTo-Json -Depth 8
