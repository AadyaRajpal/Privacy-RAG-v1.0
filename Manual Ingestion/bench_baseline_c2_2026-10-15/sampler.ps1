$ErrorActionPreference = 'SilentlyContinue'
$dir = 'c:\Users\AADYA\Desktop\Privacy RAG v1.0\phase4\bench_baseline_c2_2026-10-15'
$csv = Join-Path $dir 'ram_sampler.csv'
'elapsed_s,ts_utc,free_mb,ollama_rss_mb,model_resident,docker_mem,docker_cpu' | Out-File $csv -Encoding utf8
$t0 = Get-Date
$i = 0
while ($true) {
    $i++
    $elapsed = [int]((Get-Date) - $t0).TotalSeconds
    $os = Get-CimInstance Win32_OperatingSystem
    $free = [math]::Round($os.FreePhysicalMemory/1KB,1)
    $oll = (Get-Process ollama -ErrorAction SilentlyContinue | Measure-Object WorkingSet64 -Sum).Sum
    $ollmb = [math]::Round($oll/1MB,1)
    $res = 'no'
    if ($elapsed % 10 -eq 0) {
        $ps = Invoke-RestMethod -Uri 'http://localhost:11434/api/ps' -TimeoutSec 5
        if ($ps.models | Where-Object { $_.name -like 'nomic-embed*' }) { $res = 'yes' }
    }
    $dm = ''; $dc = ''
    if ($elapsed % 30 -eq 0) {
        $s = docker stats --no-stream --format '{{.MemUsage}};{{.CPUPerc}}' rag-backend rag-db rag-ollama 2>$null
        $dm = ($s -join ' | ')
    }
    $line = "$elapsed,$((Get-Date).ToString('o')),$free,$ollmb,$res,$dm,$dc"
    Add-Content -Path $csv -Value $line
    if ($free -lt 300) {
        Add-Content -Path (Join-Path $dir 'HALT.txt') -Value "$(Get-Date -Format o): HALT - free RAM ${free}MB below 300MB floor"
    }
    Start-Sleep -Seconds 5
}
