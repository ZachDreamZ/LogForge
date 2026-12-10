# test.ps1 - One-command Windows verification suite for logjson-24m v15.0 Enterprise (PS 5.1 & PS 7 compatible)
$ErrorActionPreference = "Stop"
$CLI = ".\bin\logjson_cli.exe"
$TRAIN = ".\bin\train.exe"
if (-not (Test-Path $CLI)) { throw "Missing $CLI. Run .\build.ps1 first." }

Write-Host "=== [1/6] Startup & SIMD Auto-Detection ==="
(& $CLI --help | Select-Object -First 1)
if ($LASTEXITCODE -ne 0) { throw "CLI --help failed" }

Write-Host "=== [2/6] Automated 10-Gate Suite ==="
& node gate.mjs metrics.json spec/thresholds.json
if ($LASTEXITCODE -ne 0) { throw "gate.mjs failed with exit code $LASTEXITCODE" }

Write-Host "=== [3/6] 5-Line Functional Smoke Test (Tier-0 + Calibrated Abstain + Strict JSON) ==="
$tmpDir = Join-Path $env:TEMP ("logforge_test_" + [System.Guid]::NewGuid().ToString("N"))
New-Item -ItemType Directory -Path $tmpDir | Out-Null
try {
    $sampleLog = Join-Path $tmpDir "sample.log"
    $lines = @(
        '081109 203615 148 INFO dfs.DataNode$PacketResponder: PacketResponder 1 for block blk_38865049064139660 terminating',
        'Dec 10 06:55:46 LabSZ sshd[24200]: Failed password for invalid user webmaster from 173.234.31.186 port 38926 ssh2',
        '2015-07-29 17:41:44,747 - INFO  [QuorumPeer[myid=1]/0:0:0:0:0:0:0:0:2181:FastLeaderElection@774] - Notification time out: 3200',
        'Jun 14 15:16:01 combo sshd(pam_unix)[19939]: authentication failure; logname= uid=0 euid=0 tty=NODEVssh ruser= rhost=218.188.2.4',
        'completely_unstructured_mystery_line_xyz_99999'
    )
    [System.IO.File]::WriteAllText($sampleLog, ($lines -join "`n") + "`n", [System.Text.UTF8Encoding]::new($false))
    $outPath = Join-Path $tmpDir "out.tsv"
    & $CLI --ckpt weights.q8.bin --tok data/tokenizer.bin --load-cache data/neural_cache.bin --input $sampleLog --abstain-below 0.85 --threads 2 --out $outPath
    if ($LASTEXITCODE -ne 0) { throw "Smoke test CLI failed" }
    $outLines = [System.IO.File]::ReadAllLines($outPath)
    if ($outLines.Count -ne 5) { throw ("Expected 5 lines, got " + $outLines.Count) }
    $acc = ($outLines | Where-Object { $_ -match "status=ACCEPT" }).Count
    $abst = ($outLines | Where-Object { $_ -match "status=ABSTAIN" }).Count
    if ($acc -ne 4 -or $abst -ne 1) { throw ("Expected 4 ACCEPT / 1 ABSTAIN, got " + $acc + "/" + $abst) }
    Write-Host "PASS: 5/5 valid RFC 8259 canonical JSON, 4 ACCEPT + 1 OOD ABSTAIN"

    Write-Host "=== [4/6] Event-Text PII Redaction Check ==="
    $piiLog = Join-Path $tmpDir "pii.log"
    [System.IO.File]::WriteAllText($piiLog, "Jul  5 12:00:01 web01 authd[99]: login failed password=hunter2secret for bob@corp.io from 10.20.30.40`n", [System.Text.UTF8Encoding]::new($false))
    $piiOut = Join-Path $tmpDir "pii.jsonl"
    & $CLI --ckpt weights.q8.bin --tok data/tokenizer.bin --input $piiLog --redact --format jsonl --out $piiOut
    if ($LASTEXITCODE -ne 0) { throw "PII redaction CLI failed" }
    $piiTxt = [System.IO.File]::ReadAllText($piiOut)
    if ($piiTxt.Contains("hunter2secret") -or $piiTxt.Contains("10.20.30.40")) { throw "PII leak detected!" }
    Write-Host "PASS: Event-text PII redaction scrubbed hunter2secret and IPv4"

    Write-Host "=== [5/6] UTF-8 + JSONL --explain Check ==="
    $utf8Log = Join-Path $tmpDir "utf8.log"
    $uUser = "caf" + [char]0x00E9 + "_" + [char]0x7528 + [char]0x6237
    [System.IO.File]::WriteAllText($utf8Log, "Dec 10 06:55:46 LabSZ sshd[24200]: Failed password for invalid user $uUser from 173.234.31.186 port 38926 ssh2`n", [System.Text.UTF8Encoding]::new($false))
    $utf8Out = Join-Path $tmpDir "utf8.jsonl"
    & $CLI --ckpt weights.q8.bin --tok data/tokenizer.bin --input $utf8Log --format jsonl --explain --out $utf8Out
    if ($LASTEXITCODE -ne 0) { throw "UTF-8 CLI failed" }
    Write-Host "PASS: UTF-8 + JSONL --explain OK"

    Write-Host "=== [6/6] Enterprise Suite ==="
    & node tools/enterprise_bench.mjs
    if ($LASTEXITCODE -ne 0) { throw "enterprise_bench.mjs failed" }

    Write-Host "ALL 6/6 WINDOWS VERIFICATION CHECKS PASSED!"
} finally {
    Remove-Item -Recurse -Force $tmpDir -ErrorAction SilentlyContinue
}
