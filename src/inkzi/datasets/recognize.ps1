param(
    [Parameter(Mandatory)][string]$Inks,
    [Parameter(Mandatory)][string]$Out
)

$ErrorActionPreference = 'Stop'
Add-Type -AssemblyName System.Runtime.WindowsRuntime
$recognizerType = [Windows.UI.Input.Inking.InkRecognizerContainer, Windows.Foundation, ContentType=WindowsRuntime]
$containerType = [Windows.UI.Input.Inking.InkStrokeContainer, Windows.Foundation, ContentType=WindowsRuntime]
$builderType = [Windows.UI.Input.Inking.InkStrokeBuilder, Windows.Foundation, ContentType=WindowsRuntime]
$all = [Windows.UI.Input.Inking.InkRecognitionTarget, Windows.Foundation, ContentType=WindowsRuntime]::All
$pointType = $builderType.GetMethod('CreateStroke').GetParameters()[0].ParameterType.GetGenericArguments()[0]
$resultType = $recognizerType.GetMethod('RecognizeAsync').ReturnType.GetGenericArguments()[0]
$asTask = [System.WindowsRuntimeSystemExtensions].GetMethods() | Where-Object {
    $_.Name -eq 'AsTask' -and $_.IsGenericMethodDefinition -and $_.GetParameters().Count -eq 1 `
        -and $_.GetParameters()[0].ParameterType.Name -eq 'IAsyncOperation`1'
} | Select-Object -First 1
$awaitResults = $asTask.MakeGenericMethod($resultType)

$engine = $recognizerType::new()
$recognizer = $engine.GetRecognizers() | Where-Object { $_.Name -match '\u4e2d\u6587.*\u7b80\u4f53|Chinese.*Simplified' } | Select-Object -First 1
if ($null -eq $recognizer) { throw 'Windows Simplified Chinese handwriting recognizer is unavailable.' }
$engine.SetDefaultRecognizer($recognizer)
$builder = $builderType::new()
$destination = [IO.StreamWriter]::new($Out, $false, [Text.UTF8Encoding]::new($false))
$sw = [Diagnostics.Stopwatch]::StartNew()
$count = 0
try {
    foreach ($line in [IO.File]::ReadLines($Inks, [Text.Encoding]::UTF8)) {
        $row = ConvertFrom-Json -InputObject $line
        $ink = $containerType::new()
        foreach ($stroke in $row.strokes) {
            $points = [Array]::CreateInstance($pointType, $stroke.Count)
            for ($i = 0; $i -lt $stroke.Count; $i++) {
                $points[$i] = $pointType::new([double]$stroke[$i][0], [double]$stroke[$i][1])
            }
            $ink.AddStroke($builder.CreateStroke($points))
        }
        $operation = $engine.RecognizeAsync($ink, $all)
        $task = $awaitResults.Invoke($null, @($operation))
        $recognized = $task.GetAwaiter().GetResult()
        $words = @(foreach ($group in $recognized) { $group.GetTextCandidates() | Select-Object -First 1 })
        $destination.WriteLine((@{ id = $row.id; text = $words -join ' ' } | ConvertTo-Json -Compress))
        $count++
        if ($count % 200 -eq 0) {
            $destination.Flush()
            Write-Host "$count rows in $([int]$sw.Elapsed.TotalSeconds) s"
        }
    }
} finally {
    $destination.Dispose()
}
Write-Host "$count rows in $([math]::Round($sw.Elapsed.TotalSeconds, 1)) s"
