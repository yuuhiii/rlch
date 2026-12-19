<#
.SYNOPSIS
Runs the RL CPU test gate in a clean out-of-tree Ninja build.

.DESCRIPTION
Enters the Visual Studio developer shell through Launch-VsDevShell.ps1,
configures a private build directory, builds every registered CPU test
target (auto-discovered from the fresh Ninja graph; test_carcar and oracle_*
are excluded), runs ctest (excluding carcar), runs the CPU Python tests, and
runs the host-side CUDA translation-unit check. It never writes to the
shared worktree build directory. Oracle/mesh cache values are taken from a
reference CMakeCache when available and may be overridden with explicit
parameters. Use -Targets to restrict the build to an explicit target list.
#>
[CmdletBinding()]
param(
    [string]$Worktree = '',
    [string]$BuildDir = '',
    [ValidateSet('Release', 'RelWithDebInfo', 'Debug', 'MinSizeRel')]
    [string]$BuildType = 'Release',
    [string]$ReferenceCache = '',
    [string]$VsInstallationPath = 'D:\Visual Studio',
    [string]$VsWherePath = '',
    [string]$MeshDir = '',
    [string]$OracleSrc = '',
    [string]$OracleLib = '',
    [string]$BallOracle = '',
    [string]$CarOracle = '',
    [string]$CarGroundOracle = '',
    [string]$HitOracle = '',
    [string]$WorldOracle = '',
    [string]$CarcarOracle = '',
    [string[]]$Targets = @(),
    [string]$Python = 'python',
    [string]$CudaCheckerSource = 'cuda/rl_kernel.cu',
    [int]$TestTimeoutSeconds = 1800,
    [switch]$Clean,
    [switch]$KeepBuild,
    [switch]$SkipPython,
    [switch]$SkipCudaCheck
)

$ErrorActionPreference = 'Stop'
$script:GateFatal = 0

if (-not $Worktree) {
    $Worktree = Split-Path -Parent $PSScriptRoot
}
if (-not (Test-Path -LiteralPath $Worktree -PathType Container)) {
    throw "Worktree directory not found: $Worktree"
}
$worktreePath = (Resolve-Path -LiteralPath $Worktree).Path.TrimEnd('\')

$autoBuild = $false
if (-not $BuildDir) {
    $autoBuild = $true
    $suffix = [Guid]::NewGuid().ToString('N').Substring(0, 8)
    $BuildDir = Join-Path ([System.IO.Path]::GetTempPath()) ("rl_cpu_gate_{0}_{1}" -f $PID, $suffix)
}
if (-not [System.IO.Path]::IsPathRooted($BuildDir)) {
    throw "BuildDir must be an absolute path: $BuildDir"
}
$buildFull = [System.IO.Path]::GetFullPath($BuildDir).TrimEnd('\')
$sharedBuild = [System.IO.Path]::GetFullPath((Join-Path $worktreePath 'build')).TrimEnd('\')
if ($buildFull -ieq $sharedBuild -or
    $buildFull.StartsWith($sharedBuild + '\', [StringComparison]::OrdinalIgnoreCase)) {
    throw "Refusing to use the shared worktree build directory: $buildFull"
}
$driveRoot = [System.IO.Path]::GetPathRoot($buildFull).TrimEnd('\')
$tempRoot = [System.IO.Path]::GetTempPath().TrimEnd('\')
if ($buildFull -ieq $driveRoot -or $buildFull -ieq $tempRoot -or $buildFull -ieq $worktreePath) {
    throw "Refusing unsafe BuildDir: $buildFull"
}
if (Test-Path -LiteralPath $buildFull -PathType Leaf) {
    throw "BuildDir is an existing file: $buildFull"
}
if (Test-Path -LiteralPath $buildFull) {
    $existing = @(Get-ChildItem -LiteralPath $buildFull -Force)
    if ($existing.Count -gt 0) {
        if ($Clean) {
            Write-Host "Removing existing build directory (-Clean): $buildFull"
            Remove-Item -LiteralPath $buildFull -Recurse -Force
        } else {
            throw "BuildDir exists and is not empty: $buildFull (pass -Clean to replace it, or choose a new directory)"
        }
    }
}

if (-not $ReferenceCache) {
    $ReferenceCache = Join-Path $worktreePath 'build\CMakeCache.txt'
}
$cacheValues = @{}
if (Test-Path -LiteralPath $ReferenceCache -PathType Leaf) {
    Write-Host "Reading reference oracle/mesh settings from $ReferenceCache"
    foreach ($line in [System.IO.File]::ReadAllLines($ReferenceCache)) {
        $match = [regex]::Match($line, '^(RSC_[A-Z0-9_]+):[^=]*=(.*)$')
        if ($match.Success) {
            $cacheValues[$match.Groups[1].Value] = $match.Groups[2].Value
        }
    }
} else {
    Write-Host "Reference CMakeCache not found at $ReferenceCache; using built-in oracle/mesh defaults"
}
function Get-GateSetting {
    param([string]$Explicit, [string]$CacheKey, [string]$Fallback)
    if ($Explicit) { return $Explicit }
    if ($cacheValues.ContainsKey($CacheKey) -and $cacheValues[$CacheKey]) {
        return $cacheValues[$CacheKey]
    }
    return $Fallback
}
$MeshDir = Get-GateSetting $MeshDir 'RSC_MESH_DIR' 'E:/rl-bot/collision_meshes/soccar'
$OracleSrc = Get-GateSetting $OracleSrc 'RSC_ORACLE_SRC' 'E:/rl-bot/src/RocketSim'
$OracleLib = Get-GateSetting $OracleLib 'RSC_ORACLE_LIB' 'E:/rl-bot/build/oracle/RocketSim.lib'
$BallOracle = Get-GateSetting $BallOracle 'RSC_BALL_ORACLE' 'E:/rl-bot/build/data/ball_oracle.bin'
$CarOracle = Get-GateSetting $CarOracle 'RSC_CAR_ORACLE' 'E:/rl-bot/build/data/car_oracle.bin'
$CarGroundOracle = Get-GateSetting $CarGroundOracle 'RSC_CAR_GROUND_ORACLE' 'E:/rl-bot/build/data/car_ground_oracle.bin'
$HitOracle = Get-GateSetting $HitOracle 'RSC_HIT_ORACLE' 'E:/rl-bot/build/data/hit_oracle.bin'
$WorldOracle = Get-GateSetting $WorldOracle 'RSC_WORLD_ORACLE' 'E:/rl-bot/build/data/world_oracle_s7.bin'
$CarcarOracle = Get-GateSetting $CarcarOracle 'RSC_CARCAR_ORACLE' 'E:/rl-bot/build/data/carcar_oracle.bin'

$logDir = Join-Path $buildFull 'gate_logs'
New-Item -ItemType Directory -Path $logDir -Force | Out-Null
$results = New-Object System.Collections.ArrayList
function Add-GateResult {
    param([string]$Stage, [string]$Status, [int]$ExitCode, [string]$Log)
    [void]$results.Add([pscustomobject]@{
        Stage = $Stage
        Status = $Status
        ExitCode = $ExitCode
        Log = $Log
    })
}

function Invoke-GateCommand {
    param(
        [string]$Label,
        [string]$LogFile,
        [string]$Command,
        [string[]]$Arguments = @(),
        [string]$WorkingDirectory = $worktreePath,
        [hashtable]$Environment = @{}
    )
    $writer = $null
    $pushed = $false
    $oldEap = $ErrorActionPreference
    $savedEnv = @{}
    $code = 1
    try {
        foreach ($key in $Environment.Keys) {
            $savedEnv[$key] = [Environment]::GetEnvironmentVariable($key, 'Process')
            [Environment]::SetEnvironmentVariable($key, [string]$Environment[$key], 'Process')
        }
        $writer = [System.IO.StreamWriter]::new($LogFile, $false, [System.Text.UTF8Encoding]::new($false))
        $display = 'PS> ' + $Command + ' ' + ($Arguments -join ' ')
        Write-Host ''
        Write-Host "==> [$Label] $display"
        $writer.WriteLine($display)
        Push-Location -LiteralPath $WorkingDirectory
        $pushed = $true
        $ErrorActionPreference = 'Continue'
        $global:LASTEXITCODE = 0
        & $Command @Arguments 2>&1 | ForEach-Object {
            $line = if ($_ -is [System.Management.Automation.ErrorRecord]) { $_.Exception.Message } else { [string]$_ }
            Write-Host $line
            $writer.WriteLine($line)
        }
        $code = $global:LASTEXITCODE
        if ($null -eq $code) { $code = 0 }
        $writer.WriteLine("[exit code: $code]")
    } catch {
        $code = 1
        $message = "GATE INVOCATION ERROR: $($_.Exception.Message)"
        Write-Host $message
        if ($writer) { $writer.WriteLine($message) }
    } finally {
        $ErrorActionPreference = $oldEap
        if ($writer) { $writer.Dispose() }
        if ($pushed) { Pop-Location }
        foreach ($key in $savedEnv.Keys) {
            [Environment]::SetEnvironmentVariable($key, $savedEnv[$key], 'Process')
        }
    }
    Add-GateResult -Stage $Label -Status $(if ($code -eq 0) { 'PASS' } else { 'FAIL' }) -ExitCode $code -Log $LogFile
    return [int]$code
}

Write-Host "Worktree:  $worktreePath"
Write-Host "Build dir: $buildFull ($BuildType, fresh out-of-tree Ninja)"
if ($Targets.Count -gt 0) {
    Write-Host "Targets:   $($Targets -join ', ')"
} else {
    Write-Host 'Targets:   auto-discover registered test_* targets (excluding test_carcar)'
}

if (-not (Test-Path -LiteralPath $VsInstallationPath -PathType Container)) {
    throw "Visual Studio installation not found: $VsInstallationPath"
}
$launcher = Join-Path $VsInstallationPath 'Common7\Tools\Launch-VsDevShell.ps1'
if (-not (Test-Path -LiteralPath $launcher -PathType Leaf)) {
    throw "Launch-VsDevShell.ps1 not found: $launcher"
}
if (-not $VsWherePath) {
    $VsWherePath = Join-Path ${env:ProgramFiles(x86)} 'Microsoft Visual Studio\Installer\vswhere.exe'
}
Write-Host "Entering VS dev shell via $launcher"
$oldEap = $ErrorActionPreference
$ErrorActionPreference = 'Continue'
try {
    & $launcher -VsInstallationPath $VsInstallationPath -VsWherePath $VsWherePath -Arch amd64 -HostArch amd64 -SkipAutomaticLocation
} finally {
    $ErrorActionPreference = $oldEap
}
$cl = Get-Command cl.exe -ErrorAction SilentlyContinue
if (-not $cl) { throw 'cl.exe was not found after Launch-VsDevShell' }
$cmake = (Get-Command cmake.exe -ErrorAction Stop).Source
$ctest = (Get-Command ctest.exe -ErrorAction Stop).Source
$ninja = (Get-Command ninja.exe -ErrorAction Stop).Source
$pythonExe = (Get-Command $Python -ErrorAction Stop).Source
Write-Host "cl:    $($cl.Source)"
Write-Host "cmake: $cmake"
Write-Host "ctest: $ctest"
Write-Host "ninja: $ninja"
Write-Host "python: $pythonExe"

$configureArgs = @(
    '-S', $worktreePath,
    '-B', $buildFull,
    '-G', 'Ninja',
    "-DCMAKE_BUILD_TYPE=$BuildType",
    "-DRSC_MESH_DIR=$MeshDir",
    "-DRSC_ORACLE_SRC=$OracleSrc",
    "-DRSC_ORACLE_LIB=$OracleLib",
    "-DRSC_BALL_ORACLE=$BallOracle",
    "-DRSC_CAR_ORACLE=$CarOracle",
    "-DRSC_CAR_GROUND_ORACLE=$CarGroundOracle",
    "-DRSC_HIT_ORACLE=$HitOracle",
    "-DRSC_WORLD_ORACLE=$WorldOracle",
    "-DRSC_CARCAR_ORACLE=$CarcarOracle"
)
$configureCode = Invoke-GateCommand -Label 'cmake configure' -LogFile (Join-Path $logDir 'configure.log') -Command $cmake -Arguments $configureArgs

if ($configureCode -eq 0) {
    if ($Targets.Count -eq 0) {
        $oldEap = $ErrorActionPreference
        $ErrorActionPreference = 'Continue'
        try {
            $targetListing = @(& $ninja -C $buildFull -t targets all 2>&1 | ForEach-Object { [string]$_ })
            $targetCode = $global:LASTEXITCODE
        } finally {
            $ErrorActionPreference = $oldEap
        }
        if ($targetCode -ne 0) {
            throw "Could not enumerate Ninja targets in $buildFull (exit $targetCode)"
        }
        $discovered = @($targetListing |
            ForEach-Object { if ($_ -match '^(test_[A-Za-z0-9_]+)\.exe:') { $Matches[1] } } |
            Where-Object { $_ -ne 'test_carcar' } |
            Select-Object -Unique)
        if ($discovered.Count -eq 0) {
            throw "No registered test_* targets were found in $buildFull"
        }
        $Targets = @($discovered)
        Write-Host "Discovered targets: $($Targets -join ', ')"
    }
    $buildArgs = @('--build', $buildFull, '--target') + $Targets + @('--', '-k', '0')
    [void](Invoke-GateCommand -Label 'ninja build' -LogFile (Join-Path $logDir 'build.log') -Command $cmake -Arguments $buildArgs)

    $ctestArgs = @(
        '--test-dir', $buildFull,
        '-C', $BuildType,
        '-E', '^carcar$',
        '--output-on-failure',
        '--no-tests=error',
        '--timeout', [string]$TestTimeoutSeconds
    )
    [void](Invoke-GateCommand -Label 'ctest' -LogFile (Join-Path $logDir 'ctest.log') -Command $ctest -Arguments $ctestArgs)
} else {
    Write-Host 'Skipping build and ctest because cmake configure failed.'
    Add-GateResult -Stage 'ninja build' -Status 'SKIP' -ExitCode -1 -Log (Join-Path $logDir 'build.log')
    Add-GateResult -Stage 'ctest' -Status 'SKIP' -ExitCode -1 -Log (Join-Path $logDir 'ctest.log')
}

if ($SkipPython) {
    Add-GateResult -Stage 'python py_compile' -Status 'SKIP' -ExitCode -1 -Log ''
    Add-GateResult -Stage 'python trainer' -Status 'SKIP' -ExitCode -1 -Log ''
    Add-GateResult -Stage 'python schema' -Status 'SKIP' -ExitCode -1 -Log ''
} else {
    $pyEnv = @{
        PYTHONPYCACHEPREFIX = (Join-Path $buildFull 'gate_pycache')
        PYTHONDONTWRITEBYTECODE = '1'
        PYTHONUTF8 = '1'
        PYTHONIOENCODING = 'utf-8'
    }
    $compileFiles = @('python/rl_trainer.py', 'python/rl_schema.py', 'tests/test_rl_trainer.py', 'tests/test_rl_schema.py') |
        Where-Object { Test-Path -LiteralPath (Join-Path $worktreePath $_) -PathType Leaf }
    if ($compileFiles.Count -gt 0) {
        [void](Invoke-GateCommand -Label 'python py_compile' -LogFile (Join-Path $logDir 'python_py_compile.log') -Command $pythonExe -Arguments (@('-m', 'py_compile') + @($compileFiles)) -Environment $pyEnv)
    } else {
        Write-Host 'No RL Python files found to py_compile.'
        Add-GateResult -Stage 'python py_compile' -Status 'SKIP' -ExitCode -1 -Log ''
    }
    foreach ($spec in @(@('python trainer', 'tests/test_rl_trainer.py'), @('python schema', 'tests/test_rl_schema.py'))) {
        $label = $spec[0]
        $relative = $spec[1]
        $logName = 'python_' + [System.IO.Path]::GetFileNameWithoutExtension($relative) + '.log'
        if (Test-Path -LiteralPath (Join-Path $worktreePath $relative) -PathType Leaf) {
            [void](Invoke-GateCommand -Label $label -LogFile (Join-Path $logDir $logName) -Command $pythonExe -Arguments @($relative) -Environment $pyEnv)
        } else {
            Write-Host "Python test not present, skipping: $relative"
            Add-GateResult -Stage $label -Status 'SKIP' -ExitCode -1 -Log ''
        }
    }
}

if ($SkipCudaCheck) {
    Add-GateResult -Stage 'cuda host compile check' -Status 'SKIP' -ExitCode -1 -Log ''
} else {
    $checkArgs = @('tools/check_rl_cuda_compile.py', '--source', $CudaCheckerSource, '--no-device-branch')
    [void](Invoke-GateCommand -Label 'cuda host compile check' -LogFile (Join-Path $logDir 'cuda_check.log') -Command $pythonExe -Arguments $checkArgs)
}

$cmakeLists = Join-Path $worktreePath 'CMakeLists.txt'
if (Test-Path -LiteralPath $cmakeLists -PathType Leaf) {
    $cmakeText = [System.IO.File]::ReadAllText($cmakeLists)
    $testsDir = Join-Path $worktreePath 'tests'
    if (Test-Path -LiteralPath $testsDir -PathType Container) {
        $unregistered = @(Get-ChildItem -LiteralPath $testsDir -Filter '*.cpp' | Where-Object { $cmakeText -notmatch [regex]::Escape($_.Name) } | ForEach-Object { $_.Name })
        if ($unregistered.Count -gt 0) {
            Write-Host ''
            Write-Host "NOTE: test sources not referenced by CMakeLists.txt (NOT built or run by this gate): $($unregistered -join ', ')"
        }
    }
}

$failures = @($results | Where-Object { $_.Status -eq 'FAIL' })
$skips = @($results | Where-Object { $_.Status -eq 'SKIP' })
Write-Host ''
Write-Host '===== RL CPU GATE SUMMARY ====='
foreach ($result in $results) {
    $logText = if ($result.Log) { $result.Log } else { '-' }
    Write-Host ("{0,-5} {1,-26} exit={2,-4} log={3}" -f $result.Status, $result.Stage, $result.ExitCode, $logText)
}
$summaryPath = Join-Path $logDir 'summary.txt'
try {
    $summaryLines = @($results | ForEach-Object { "{0}`t{1}`texit={2}`t{3}" -f $_.Status, $_.Stage, $_.ExitCode, $_.Log })
    [System.IO.File]::WriteAllLines($summaryPath, [string[]]$summaryLines)
} catch {
    Write-Host "WARNING: could not write summary: $($_.Exception.Message)"
}
Write-Host ("Failures: {0}; skipped: {1}" -f $failures.Count, $skips.Count)
Write-Host "Logs: $logDir"

$exitCode = if ($failures.Count -gt 0) { 1 } else { 0 }
if ($exitCode -eq 0 -and $autoBuild -and -not $KeepBuild) {
    try {
        Remove-Item -LiteralPath $buildFull -Recurse -Force
        $buildFull = ''
    } catch {
        Write-Host "WARNING: could not remove temporary build directory ${buildFull}: $($_.Exception.Message)"
    }
} elseif ($buildFull) {
    Write-Host "Build directory kept at $buildFull"
}
exit $exitCode
