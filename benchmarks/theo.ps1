<#
Long runs on Theo, the second Windows computer, over SSH (no GitHub). Run from the repo root on the desktop.

  .\benchmarks\theo.ps1 push                      send the committed develop branch to Theo (git push theo develop)
  .\benchmarks\theo.ps1 build                     build and install the package into Theo's venv
  .\benchmarks\theo.ps1 start NAME [-Threads N] SCRIPT ARGS...
                                                  start a run as a scheduled task (keeps going after disconnect)
  .\benchmarks\theo.ps1 status NAME [-Tail 30]    task state, start/exit lines, end of the log
  .\benchmarks\theo.ps1 list                      all runs and their task states
  .\benchmarks\theo.ps1 stop NAME                 stop a run (its whole process tree)
  .\benchmarks\theo.ps1 fetch NAME [-Dest DIR]    copy the run folder back (default .\theo_runs\NAME)

In ARGS, %BMP% is the PEtab collection's problems folder on Theo and %RUN% the run's own folder, e.g.
  .\benchmarks\theo.ps1 start chen_timing benchmarks/global_compare.py %BMP% --only Chen_MSB2009 --skip `
      --methods nominal --max-nfev 10 --timeout 7200 --out %RUN%\results.json

Options after SCRIPT pass through as they are, except single-dash ones that PowerShell takes for this script's own
parameters (-c, -n, -t, -d ...): the benchmark scripts use only --options.
A run's folder on Theo (C:\Users\hsaur\runs\NAME) holds run.cmd, log.txt (stdout and stderr) and status.txt.
Host and user: $env:THEO_HOST (default hsaur@192.168.0.119).
#>
param(
    [Parameter(Position = 0, Mandatory = $true)]
    [ValidateSet('push', 'build', 'start', 'status', 'list', 'stop', 'fetch')]
    [string]$Command,
    [Parameter(Position = 1)]
    [string]$Name,
    [int]$Threads = 0,
    [int]$Tail = 30,
    [string]$Dest = '',
    [Parameter(Position = 2, ValueFromRemainingArguments = $true)]
    [string[]]$Rest
)
$ErrorActionPreference = 'Stop'

$TheoHost = if ($env:THEO_HOST) { $env:THEO_HOST } else { 'hsaur@192.168.0.119' }
$Home_ = 'C:\Users\hsaur'
$Repo = "$Home_\nitro"
$Python = "$Home_\nitro_venv\Scripts\python.exe"
$Bmp = "$Home_\bmp\problems"
$Runs = "$Home_\runs"

function Lit([string]$s) { "'" + $s.Replace("'", "''") + "'" }  # a PowerShell single-quoted literal

function Invoke-Theo([string]$script) {
    # the script goes as -EncodedCommand (UTF-16LE base64): no quoting of its text through ssh and cmd
    $b64 = [Convert]::ToBase64String([Text.Encoding]::Unicode.GetBytes("`$ProgressPreference='SilentlyContinue'`n" + $script))
    & ssh -o BatchMode=yes $TheoHost "powershell -NoProfile -NonInteractive -EncodedCommand $b64"
    if ($LASTEXITCODE -ne 0) { throw "remote command failed (exit $LASTEXITCODE)" }
}

function Need-Name { if (-not $Name -or $Name -notmatch '^[A-Za-z0-9_.-]+$') { throw 'give a run NAME (letters, digits, _ . -)' } }

switch ($Command) {
    'push' {
        if (git status --porcelain --untracked-files=no) { Write-Warning 'uncommitted changes stay here: only commits are sent' }
        git push theo develop
        if ($LASTEXITCODE -ne 0) { throw 'git push theo develop failed' }
        Invoke-Theo "git -C $(Lit $Repo) log --oneline -1"
    }
    'build' {
        Invoke-Theo @"
`$env:PATH = "`$env:USERPROFILE\.cargo\bin;`$env:PATH"
Set-Location $(Lit $Repo)
git log --oneline -1
`$t = Get-Date
& $(Lit $Python) -m pip install --force-reinstall --no-deps . 2>&1 | Select-Object -Last 2
if (`$LASTEXITCODE -ne 0) { exit 1 }
'build minutes: ' + [math]::Round(((Get-Date) - `$t).TotalMinutes, 1)
"@
    }
    'start' {
        Need-Name
        if (-not $Rest) { throw 'give the script and its arguments' }
        $dir = "$Runs\$Name"
        $argv = foreach ($a in $Rest) {
            $a = $a.Replace('%BMP%', $Bmp).Replace('%RUN%', $dir)
            if ($a -match '\s') { '"' + $a + '"' } else { $a }
        }
        $threadsLine = if ($Threads -gt 0) { "set RAYON_NUM_THREADS=$Threads" } else { 'rem all cores' }
        $cmd = @"
@echo off
cd /d "$Repo"
set PYTHONUNBUFFERED=1
$threadsLine
echo started %DATE% %TIME% > "$dir\status.txt"
"$Python" $($argv -join ' ') > "$dir\log.txt" 2>&1
echo exit %ERRORLEVEL% %DATE% %TIME% >> "$dir\status.txt"
"@
        Invoke-Theo @"
`$ErrorActionPreference = 'Stop'
`$dir = $(Lit $dir)
if (Test-Path `$dir) { throw "run $Name exists on Theo: choose another name" }
New-Item -ItemType Directory -Force `$dir | Out-Null
Set-Content -Path "`$dir\run.cmd" -Value $(Lit $cmd) -Encoding ascii
`$action = New-ScheduledTaskAction -Execute 'cmd.exe' -Argument ('/c "' + `$dir + '\run.cmd"')
`$settings = New-ScheduledTaskSettingsSet -ExecutionTimeLimit ([TimeSpan]::Zero) -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries -Priority 5
`$principal = New-ScheduledTaskPrincipal -UserId `$env:USERNAME -LogonType S4U -RunLevel Limited
Register-ScheduledTask -TaskName 'nitro-$Name' -Action `$action -Settings `$settings -Principal `$principal -Force | Out-Null
Start-ScheduledTask -TaskName 'nitro-$Name'
'started nitro-$Name in ' + `$dir
"@
    }
    'status' {
        Need-Name
        Invoke-Theo @"
`$dir = $(Lit "$Runs\$Name")
`$t = Get-ScheduledTask -TaskName 'nitro-$Name' -ErrorAction SilentlyContinue
'task: ' + `$(if (`$t) { `$t.State } else { 'none' })
if (Test-Path "`$dir\status.txt") { Get-Content "`$dir\status.txt" }
if (Test-Path "`$dir\log.txt") { '--- log (last $Tail lines)'; Get-Content "`$dir\log.txt" -Tail $Tail }
"@
    }
    'list' {
        Invoke-Theo @"
if (Test-Path $(Lit $Runs)) {
    Get-ChildItem $(Lit $Runs) -Directory | ForEach-Object {
        `$t = Get-ScheduledTask -TaskName ('nitro-' + `$_.Name) -ErrorAction SilentlyContinue
        '{0,-30} {1,-8} {2}' -f `$_.Name, `$(if (`$t) { `$t.State } else { '-' }), `$_.LastWriteTime
    }
} else { 'no runs yet' }
"@
    }
    'stop' {
        Need-Name
        Invoke-Theo @"
`$dir = $(Lit "$Runs\$Name")
# the task's cmd.exe has the run folder on its command line: kill it with its tree (python and its children)
Get-CimInstance Win32_Process -Filter "Name='cmd.exe'" | Where-Object { `$_.CommandLine -like "*`$dir*" } |
    ForEach-Object { taskkill /PID `$_.ProcessId /T /F }
Stop-ScheduledTask -TaskName 'nitro-$Name' -ErrorAction SilentlyContinue
'stopped nitro-$Name'
"@
    }
    'fetch' {
        Need-Name
        $to = if ($Dest) { $Dest } else { Join-Path (Get-Location) 'theo_runs' }
        New-Item -ItemType Directory -Force $to | Out-Null
        & scp -q -r "${TheoHost}:C:/Users/hsaur/runs/$Name" $to
        if ($LASTEXITCODE -ne 0) { throw 'scp failed' }
        "copied to $(Join-Path $to $Name)"
    }
}
