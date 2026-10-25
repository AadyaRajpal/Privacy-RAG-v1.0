$ErrorActionPreference = "Stop"

$userId = "d26955fd-7ae0-5c15-b457-fa83a9bc7af2"
$project = "research"
$folder = Join-Path (Get-Location) "data\corpus\AI"
$logPath = Join-Path (Get-Location) "scripts\ai_ingestion_log.csv"

# Read database paths and content hashes.
$sql = "SELECT file_path, content_hash FROM documents WHERE user_id = '$userId' AND project = '$project' AND file_path LIKE '/app/data/corpus/AI/%';"
$rows = @(docker compose exec -T db psql -U rag -d rag_db -t -A -F "|" -c $sql)

if ($LASTEXITCODE -ne 0) {
    throw "Database query failed. Stopping without ingestion."
}

$indexedNames = @{}
$indexedHashes = @{}

foreach ($row in $rows) {
    $parts = $row.Trim() -split "\|", 2
    if ($parts.Count -eq 2) {
        $indexedNames[(($parts[0] -split "/")[-1]).ToLowerInvariant()] = $true
        if ($parts[1].Trim()) {
            $indexedHashes[$parts[1].Trim().ToLowerInvariant()] = $true
        }
    }
}

$missing = @(
    Get-ChildItem $folder -Filter "*.pdf" -File |
    Where-Object {
        $name = $_.Name.ToLowerInvariant()
        $hash = (Get-FileHash -LiteralPath $_.FullName -Algorithm SHA256).Hash.ToLowerInvariant()
        (-not $indexedNames.ContainsKey($name)) -and
        (-not $indexedHashes.ContainsKey($hash))
    }
)

Write-Host "PDFs to process: $($missing.Count)"
if ($missing.Count -eq 0) {
    Write-Host "No missing PDFs found."
    return
}

if (-not (Test-Path $logPath)) {
    "timestamp,filename,status,chunks,document_id,details" |
        Set-Content $logPath -Encoding UTF8
}

for ($i = 0; $i -lt $missing.Count; $i += 3) {
    $batch = @($missing | Select-Object -Skip $i -First 3)
    Write-Host "`nProcessing batch $([int]($i / 3) + 1) of $([Math]::Ceiling($missing.Count / 3))"

    $body = @{
        project = $project
        paths = @($batch | ForEach-Object { "/app/data/corpus/AI/$($_.Name)" })
        force = $false
    } | ConvertTo-Json -Depth 5

    try {
        $response = Invoke-RestMethod -Method Post `
            -Uri "http://localhost:8000/api/v1/ingest" `
            -Headers @{"X-Dev-User" = $userId} `
            -ContentType "application/json" `
            -Body $body `
            -TimeoutSec 900

        $results = @($response.results)
        if ($results.Count -eq 0) {
            Write-Warning "No per-file results returned. Check the database before retrying this batch."
        }

        foreach ($r in $results) {
            $status = if ($r.document_id -and [int]$r.chunk_count -gt 0) { "success" } else { "check" }
            [PSCustomObject]@{
                timestamp = (Get-Date).ToString("s")
                filename = [string]$r.file_path
                status = $status
                chunks = [string]$r.chunk_count
                document_id = [string]$r.document_id
                details = ""
            } | Export-Csv $logPath -Append -NoTypeInformation

            Write-Host "  $status | chunks=$($r.chunk_count)"
        }

        if ($response.errors) {
            Write-Warning "API reported errors: $($response.errors | ConvertTo-Json -Compress)"
        }
    }
    catch {
        Write-Warning "Batch request failed: $($_.Exception.Message)"
        [PSCustomObject]@{
            timestamp = (Get-Date).ToString("s")
            filename = ($batch.Name -join "; ")
            status = "request_error_check_db"
            chunks = ""
            document_id = ""
            details = $_.Exception.Message
        } | Export-Csv $logPath -Append -NoTypeInformation
    }

    Write-Host "Batch request finished. Check any warnings before retrying failed files."
}
