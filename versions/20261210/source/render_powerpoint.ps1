$ErrorActionPreference = 'Stop'
$taskRoot = $PSScriptRoot
$export = Get-ChildItem -LiteralPath "$taskRoot/template_work/exports" -Filter '*.pptx' | Sort-Object LastWriteTime -Descending | Select-Object -First 1
$taskDelivery = Join-Path $taskRoot '交付文件'
$taskRender = Join-Path $taskRoot 'rendered'
New-Item -ItemType Directory -Path $taskDelivery,$taskRender -Force | Out-Null
$taskPptx = Join-Path $taskDelivery '会议论文式汇报_共享多任务视觉_38页_20261210.pptx'
$taskPdf = [System.IO.Path]::ChangeExtension($taskPptx,'.pdf')
Copy-Item -LiteralPath $export.FullName -Destination $taskPptx
$preexisting = @(Get-Process POWERPNT -ErrorAction SilentlyContinue).Count
$taskApp = New-Object -ComObject PowerPoint.Application
$taskPres = $null
try {
    $taskPres = $taskApp.Presentations.Open($taskPptx,-1,0,0)
    for ($taskIndex=1; $taskIndex -le $taskPres.Slides.Count; $taskIndex++) {
        $taskFile = Join-Path $taskRender ('slide_{0:d2}.png' -f $taskIndex)
        $taskPres.Slides.Item($taskIndex).Export($taskFile,'PNG',1600,900)
    }
    $taskPres.SaveAs($taskPdf,32)
    [ordered]@{status='POWERPOINT_RENDERED_PENDING_VISUAL_REVIEW';slides=$taskPres.Slides.Count;png_width=1600;png_height=900;pptx=$taskPptx;pdf=$taskPdf;preexisting_powerpoint_processes=$preexisting} | ConvertTo-Json | Set-Content -LiteralPath "$taskRoot/powerpoint_render.json" -Encoding utf8
    Write-Output "Rendered $($taskPres.Slides.Count) slides and PDF."
} finally {
    if ($null -ne $taskPres) { $taskPres.Close() }
    if ($preexisting -eq 0) { $taskApp.Quit() }
}
