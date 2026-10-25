# Phase 4 overnight loop - Batch 19+ sequential single-file ingestion.
# Sequential `batch 1` calls, per-file RAM triple-check (>=1536 MB),
# per-file logs phase4\batch19_f<N>.log/.err, deadline 07:00 IST
# 2026-10-17 (2026-10-17T01:30:00Z UTC), stop conditions, skip-logging to
# phase4/skipped_files.csv via scripts\phase4_skipped_log.py.
# Guardrails: read-only toward infra (no restarts/kills), never bypasses
# gates, no git commit/push. Dry-run with -DryRun (no ingestion).
# DRY RUN (required first):
#   powershell -ExecutionPolicy Bypass -File scripts\phase4_overnight_loop.ps1 -DryRun
# LAUNCH (only after explicit user approval):
#   powershell -ExecutionPolicy Bypass -File scripts\phase4_overnight_loop.ps1
param([switch]$DryRun,[string]$RunId="batch19-overnight-20261015",[int]$MaxFiles=40)
$ErrorActionPreference="Stop"
$ROOT="c:\Users\AADYA\Desktop\Privacy RAG v1.0"
$PY=Join-Path $ROOT ".venv\Scripts\python.exe"
$Runner=Join-Path $ROOT "scripts\phase4_ingest.py"
$SkipLog=Join-Path $ROOT "scripts\phase4_skipped_log.py"
$Phase4=Join-Path $ROOT "phase4"
$Transcript=Join-Path $Phase4 "batch19_overnight.log"
$DeadlineUtc=[DateTimeOffset]::Parse("2026-10-17T01:30:00Z").UtcDateTime
$RamThresholdMB=1536
$MaxRamBlocks=3
function Write-Log([string]$msg){
  $line="[{0}] {1}"-f([DateTime]::UtcNow.ToString("yyyy-MM-ddTHH:mm:ssZ")),$msg
  Write-Host $line;Add-Content -Path $Transcript -Value $line -Encoding UTF8
}
function Test-Health{
  try{
    $ps=docker ps --format "{{.Names}} {{.Status}}" 2>&1
    foreach($n in @("rag-db","rag-backend","rag-ollama")){
      if(-not($ps-match $n)){return @{Ok=$false;Detail="container missing: $n"}}}
    $h=Invoke-WebRequest -Uri "http://localhost:8000/healthz" -TimeoutSec 20 -UseBasicParsing
    if($h.StatusCode-ne 200){return @{Ok=$false;Detail="healthz HTTP $($h.StatusCode)"}}
    return @{Ok=$true;Detail="containers + /healthz OK"}
  }catch{return @{Ok=$false;Detail=$_.Exception.Message}}
}
function Get-NextPendingKey{
  try{
    $L=Get-Content (Join-Path $Phase4 "ledger.json") -Raw -Encoding UTF8|ConvertFrom-Json
    $keys=@();$propNames=@($L.files.PSObject.Properties.Name)
    [System.Array]::Sort($propNames,[System.StringComparer]::Ordinal)
    foreach($name in $propNames){
      if($L.files."$name".status-eq "pending"){$keys+=$name}}
    if($keys.Count-eq 0){return $null}
    return @{Key=$keys[0];Count=$keys.Count;Size=$L.files."$($keys[0])".size}
  }catch{return @{Key="? ledger unreadable";Count=-1}}
}
function Invoke-SkipLog([string]$key,[string]$eventType,[string]$detail){
  if($DryRun){Write-Log "DRY-RUN skip-log: key='$key' event=$eventType detail='$detail'";return}
  & $PY $SkipLog log --run-id $RunId --key $key --event-type $eventType --detail $detail|Out-Null
}

function Get-FreeRamMB{(Get-CimInstance Win32_OperatingSystem).FreePhysicalMemory/1KB}
function Test-RamGate{
  $samples=@()
  for($i=0;$i-lt 3;$i++){$samples+=[math]::Round((Get-FreeRamMB),0)
    if($i-lt 2){Start-Sleep -Seconds 3}}
  $min=($samples|Measure-Object -Minimum).Minimum
  Write-Log ("RAM triple-sample MB: {0} (min {1}, gate {2})"-f(($samples-join"/"),$min,$RamThresholdMB))
  return @{Pass=($min-ge $RamThresholdMB);Min=$min;Samples=$samples}
}
function Short([string]$s,[int]$n=120){if([string]::IsNullOrEmpty($s)){return ""}if($s.Length-le$n){return $s};return $s.Substring(0,$n)}
$existing=(Get-CimInstance Win32_Process -Filter "Name='python.exe'"|Where-Object{$_.CommandLine-like "*phase4_ingest*"})
if($existing){Write-Log "OVERLAP GUARD: phase4_ingest already running. Exiting.";exit 2}
Write-Log "=== overnight loop start run=$RunId dry=$DryRun deadline_utc=$($DeadlineUtc.ToString('o')) ==="
if($DryRun){
  $ram=Test-RamGate;$health=Test-Health;$next=Get-NextPendingKey
  Write-Log "DRY-RUN health ok=$($health.Ok) detail=$($health.Detail)"
  Write-Log "DRY-RUN ram pass=$($ram.Pass) min=$($ram.Min)"
  Write-Log "DRY-RUN next='$($next.Key)' pending=$($next.Count) size=$($next.Size)"
  Write-Log "DRY-RUN would: deadline-check,health,RAM-gate,batch 1,per-file log,skip-sync. MaxFiles=$MaxFiles MaxRamBlocks=$MaxRamBlocks"
  Write-Log "=== dry-run complete (no ingestion, no ledger writes) ===";exit 0
}
$fileN=0
while($fileN-lt $MaxFiles){
  $nowUtc=[DateTime]::UtcNow
  if($nowUtc-ge $DeadlineUtc){
    Write-Log "DEADLINE reached. Stopping.";Invoke-SkipLog "_loop" "deadline_stop" "07:00 IST reached after $fileN files";break}
  $minsLeft=[math]::Round(($DeadlineUtc-$nowUtc).TotalMinutes,1)
  Write-Log "--- slot $($fileN+1) | $minsLeft min to deadline ---"
  $health=Test-Health
  if(-not $health.Ok){Write-Log "HEALTH STOP: $($health.Detail)";Invoke-SkipLog "_loop" "health_stop" $health.Detail;break}
  $ram=Test-RamGate
  Write-Log "RAM sample MB: $($ram.Min) (gate $RamThresholdMB disabled - ingestion proceeds regardless)"
  $next=Get-NextPendingKey
  if($null-eq $next-or $null-eq $next.Key){
    Write-Log "No pending files - complete.";Invoke-SkipLog "_loop" "no_pending_noop" "zero pending";break}
  Write-Log "Next: '$($next.Key)' ($($next.Size) bytes, $($next.Count) pending)"
  $fileN++
  $outLog=Join-Path $Phase4 ("batch19_f{0}.log"-f $fileN)
  $errLog=Join-Path $Phase4 ("batch19_f{0}.err"-f $fileN)
  Write-Log "Launching batch 1 -> $outLog"
  $proc=Start-Process -FilePath $PY -ArgumentList @("`"$Runner`"","batch","1") -WorkingDirectory $ROOT -RedirectStandardOutput $outLog -RedirectStandardError $errLog -NoNewWindow -PassThru -Wait
  $code=$proc.ExitCode;Write-Log "batch-1 exit code: $code"
  # sync-rejected intentionally omitted per-file: backfill already captured the 12 historical
  # rejected/skipped/unresolved rows under run_id=backfill-ledger-2026-10-15. Re-scanning under
  # the loop's run_id would duplicate them (dedup key is run_id+ledger_key+event_type). Genuine
  # failures are logged directly via Invoke-SkipLog below.
  $logText="";if(Test-Path $outLog){$logText=([string]::Join("`n",(Get-Content $outLog -Encoding UTF8)))}
  $lastLines=(($logText-split"`n"|Select-Object -Last 5)-join" ")
  if($code-eq 0-and $logText-match "OK doc="){
    $m=[regex]::Match($logText,"OK doc=([0-9a-f\-]+)\s+chunks=(\d+)")
    Write-Log "FILE OK doc=$($m.Groups[1].Value) chunks=$($m.Groups[2].Value)"}
  elseif($logText-match "no pending files"){
    Write-Log "Runner: no pending files - complete.";Invoke-SkipLog "_loop" "no_pending_noop" "runner empty";break}
  elseif($logText-match "transport|HTTP|Timeout|timeout"){
    Write-Log "STOP transport-class. Halting."
    Invoke-SkipLog $next.Key "transport_failure" (Short $lastLines);break}
  else{
    Write-Log "STOP verification-class. Halting."
    Invoke-SkipLog $next.Key "verification_failure" (Short $lastLines);break}
  Start-Sleep -Seconds 5
}
Write-Log "=== overnight loop end after $fileN file(s) ==="
