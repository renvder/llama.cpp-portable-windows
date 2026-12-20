# =====================================================================
#  llama.cpp One-Click Portable Launcher (Windows 11 / PowerShell 5.1+)
#
#  First run:
#    1. Detect Windows architecture + GPU + NVIDIA driver/CUDA capability.
#    2. Select the best official llama.cpp Windows backend.
#    3. Download the latest stable release directly from ggml-org/llama.cpp.
#       Downloads use curl.exe (built into Windows 11) with 16 parallel
#       Range requests per file, so a single slow connection cannot cap
#       the whole download the way Invoke-WebRequest does. If curl.exe is
#       missing, or a server refuses Range requests, it falls back to a
#       single-threaded Invoke-WebRequest download.
#    4. Install it under THIS SCRIPT'S directory (portable; no winget/CUDA toolkit required).
#
#  Later runs:
#    - Reuse the locally installed runtime when it matches the detected hardware.
#    - If the PC/backend changes, automatically install the appropriate runtime.
#
#  Updating (separate, manual step; launching never checks for updates):
#    - Double-click update.bat, or run: powershell -File llama-oneclick.ps1 -UpdateOnly
#    - It compares the installed release (runtime\<backend>\runtime-info.json)
#      with the newest official release for the detected backend.
#    - Already up to date -> nothing is downloaded, it just exits.
#    - Newer online -> downloads to a temp folder, verifies SHA-256, extracts
#      to a staging folder, then swaps it in. The old runtime is kept as a
#      backup until the new one is in place, so a failed download never
#      leaves you with no runtime. Offline / API failure -> skip, keep local.
#    - start.bat also creates update.bat in the package root if it is missing.
#
#  Backends:
#    NVIDIA + driver >= 580  -> CUDA 13
#    NVIDIA + driver >= 525  -> CUDA 12
#    AMD / Intel             -> Vulkan
#    Otherwise               -> CPU
#
#  presets.ini: if the file does not exist, the launcher generates it once
#  (at first install / after an update / on the next launch) from the
#  detected hardware and the models in models\, then never touches it
#  again, except when a model/mmproj path in it is missing or the .gguf
#  files in models\ change: then the old file is saved as presets.ini.bak
#  and a new one is generated. Per-model ctx-size is a fixed number measured by llama.cpp's
#  own llama-fit-params tool for this GPU + model, with the mmproj file
#  size added to the fit reserve (auto-fit does NOT count mmproj VRAM).
#  Launching never recalculates it: a ctx-size written in presets.ini
#  is explicit, so --fit leaves it alone. Edit the file freely afterwards.
#
#  DSpark speculative decoding (Inkling-2-Mini, mainline GGUF + dspark-* drafter):
#    A dspark-*.gguf drafter anywhere under models\ (renamed from .gguf_file to
#    .gguf) is moved to models\_drafters\ so llama.cpp never pairs it by itself.
#    If the runtime cannot use it (no draft-dspark support, or the drafter file
#    does not load), the launcher tries runtime\dspark\, then one official
#    update, and otherwise warns and writes the model WITHOUT a drafter; other
#    models are never affected.
#    Where DSpark is usable, the launcher MEASURES it once per model/GPU/llama.cpp
#    build (no DSpark vs n-max 2 and 3; English writing, Chinese writing, code)
#    and writes one of: DSpark on (faster on all three), the normal entry plus
#    an extra "<model>-dspark" entry (faster on code only), or no DSpark.
#    Results are cached in dspark-tune.json. presets.ini is also regenerated
#    when the GPU, backend or llama.cpp build changes (env-signature line).
#    Set $DSPARK = "off" below to disable all of this.
#    The drafter is a sidecar: it is never listed as a selectable model.
#
#  The script keeps the existing model/router/VRAM/preset logic below.
# =====================================================================

param([switch]$UpdateOnly)

$ErrorActionPreference = "Stop"
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8

$ROOT       = (Resolve-Path $PSScriptRoot).Path
$MODELS_DIR = Join-Path $ROOT "models"
$RUNTIME_DIR = Join-Path $ROOT "runtime"
$PORT_PREF  = 8080
$MAX_PREDICT = 16384
$THINKING = "off"
$YARN_CTX = 0
$YARN_ORIG_CTX = 32768
$DSPARK = "auto"                  # auto | off
$DSPARK_FAMILIES = @("Inkling-2-Mini")   # model families that have a dspark-* drafter
$DSPARK_NMAX_CANDIDATES = @(2, 3)   # --spec-draft-n-max values the auto-tune compares (5 measured worst on every test so far)
$DSPARK_MIN_GAIN = 1.10           # DSpark counts as "faster" only if >= 10% above the no-DSpark speed
# Three workloads. DSpark helps predictable text (code) but can HURT long free-form writing, and how much
# depends on the output language (measured: English writing ~1.5x faster, Chinese writing ~0.7x). The launcher
# cannot know which language will be used, so it tests both and requires DSpark to win on all of them.
$DSPARK_WRITING_TEXT_EN = "Write a very long speech, at least 1500 words, analysing whether AI could cause mass unemployment by the end of 2027. Use several sections and concrete examples."
$DSPARK_WRITING_TEXT_ZH = -join ([char[]]@(0x7D66,0x6211,0x5BEB,0x4E00,0x7BC7,0x0020,0x0031,0x0035,0x0030,0x0030,0x0020,0x5B57,0x5DE6,0x53F3,0x7684,0x6F14,0x8B1B,0x7A3F,0xFF0C,0x4E3B,0x8981,0x5167,0x5BB9,0x4EE5,0x5206,0x6790,0x0020,0x0041,0x0049,0x0020,0x662F,0x5426,0x6703,0x5728,0x0020,0x0032,0x0030,0x0032,0x0037,0x0020,0x5E74,0x5E95,0x9020,0x6210,0x5168,0x4EBA,0x985E,0x5931,0x696D,0x70BA,0x8A71,0x984C,0x3002))   # Chinese prompt, stored as code points to keep this file ASCII
$DSPARK_TUNE_PROMPTS = @(
    @{ name = "writing-en"; tokens = 600; text = $DSPARK_WRITING_TEXT_EN },
    @{ name = "writing-zh"; tokens = 600; text = $DSPARK_WRITING_TEXT_ZH },
    @{ name = "code";       tokens = 300; text = "Write a Python function that reads a CSV file and returns the average of every numeric column. Add comments and a short usage example." }
)
$DSPARK_DRAFT_NGL = 99            # -ngld
$DRAFT_PREFIX_RE = '^(dspark|mtp|dflash)-'   # sidecar drafter file names (same rule as llama.cpp)
$script:DsparkActive = $false
$script:DsparkCaps = $null
$script:ProbeDraft = $null
$script:HelpCache = @{}

function Say($msg, $color = "White") { Write-Host $msg -ForegroundColor $color }
function Fail($msg) { Say ""; Say "  $msg" Red; Read-Host "  Press Enter to exit"; exit 1 }

Set-Location $ROOT

Say ""
Say "  llama.cpp Portable One-Click Launcher" Cyan
Say "  ---------------------------------------------" DarkGray

# ---------------------------------------------------------------------
# 0. Windows / architecture detection
# ---------------------------------------------------------------------
$osArch = $env:PROCESSOR_ARCHITECTURE
if ($env:PROCESSOR_ARCHITEW6432) { $osArch = $env:PROCESSOR_ARCHITEW6432 }
if ($osArch -notmatch "AMD64|x64") {
    Fail "This portable package currently targets Windows x64. Detected architecture: $osArch"
}

# ---------------------------------------------------------------------
# 1. Hardware detection + automatic backend selection
# ---------------------------------------------------------------------
$gpuName = "No supported discrete GPU"
$vramGB = 0
$vendor = "cpu"
$driverVersion = $null
$cudaReported = $null

if (Get-Command nvidia-smi -ErrorAction SilentlyContinue) {
    try {
        $line = (& nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader,nounits 2>$null | Select-Object -First 1)
        if ($line) {
            $parts = $line -split ","
            $gpuName = $parts[0].Trim()
            $vramGB = [math]::Round([double]$parts[1].Trim() / 1024, 1)
            $driverVersion = $parts[2].Trim()
            $vendor = "cuda"
            try {
                $smi = (& nvidia-smi 2>$null | Out-String)
                if ($smi -match "CUDA Version:\s*([0-9]+\.[0-9]+)") { $cudaReported = $Matches[1] }
            } catch { }
        }
    } catch { }
}

# AMD / Intel: Vulkan is the portable Windows GPU fallback.
if ($vendor -eq "cpu") {
    $cards = Get-CimInstance Win32_VideoController -ErrorAction SilentlyContinue |
             Where-Object { $_.Name -notmatch "Basic Display|Remote|Meta|Parsec|Virtual" }
    foreach ($c in $cards) {
        $n = $c.Name
        if ($n -match "Radeon|AMD|Intel\s+Arc|Intel\(R\)\s+Arc") {
            $gpuName = $n
            if ($n -match "Radeon|AMD") { $vendor = "vulkan" }
            elseif ($n -match "Arc") { $vendor = "vulkan" }
            break
        }
    }
    if ($vendor -eq "vulkan") {
        $key = "HKLM:\SYSTEM\CurrentControlSet\Control\Class\{4d36e968-e325-11ce-bfc1-08002be10318}"
        Get-ChildItem $key -ErrorAction SilentlyContinue | ForEach-Object {
            $sz = (Get-ItemProperty $_.PSPath -Name "HardwareInformation.qwMemorySize" -ErrorAction SilentlyContinue)."HardwareInformation.qwMemorySize"
            if ($sz -and ($sz / 1GB) -gt $vramGB) { $vramGB = [math]::Round($sz / 1GB, 1) }
        }
    }
}

$ramGB = [math]::Round((Get-CimInstance Win32_ComputerSystem).TotalPhysicalMemory / 1GB, 1)
# Virtual memory (RAM + pagefile). Pagefile is only a safety net: it is
# never used to size ctx, because a model spilling to disk is too slow
# to count as usable. It is shown here and used only as a guardrail
# (warn when even RAM + pagefile cannot hold a model).
$pageGB = 0
try {
    $osInfo = Get-CimInstance Win32_OperatingSystem -ErrorAction SilentlyContinue
    if ($osInfo -and $osInfo.TotalVirtualMemorySize -and $osInfo.TotalVisibleMemorySize) {
        $pageGB = [math]::Round(($osInfo.TotalVirtualMemorySize - $osInfo.TotalVisibleMemorySize) / 1MB, 1)
        if ($pageGB -lt 0) { $pageGB = 0 }
    }
} catch { }
$cores = (Get-CimInstance Win32_Processor | Measure-Object -Property NumberOfCores -Sum).Sum
if (-not $cores) { $cores = [Environment]::ProcessorCount / 2 }
$threads = [math]::Max(4, [math]::Min($cores, 16))

# NVIDIA driver major determines CUDA family. CUDA 13.x requires R580+;
# CUDA 12.x supports R525+ under NVIDIA's minor-version compatibility rules.
if ($vendor -eq "cuda") {
    $driverMajor = 0
    if ($driverVersion -match "^(\d+)") { $driverMajor = [int]$Matches[1] }
    if ($driverMajor -ge 580) {
        $backend = "cuda13"
        $backendLabel = "NVIDIA CUDA 13"
    } elseif ($driverMajor -ge 525) {
        $backend = "cuda12"
        $backendLabel = "NVIDIA CUDA 12"
    } else {
        $backend = "vulkan"
        $backendLabel = "NVIDIA Vulkan fallback (driver too old for CUDA 12)"
        $vendor = "vulkan"
    }
} elseif ($vendor -eq "vulkan") {
    $backend = "vulkan"
    $backendLabel = "Vulkan"
} else {
    $backend = "cpu"
    $backendLabel = "CPU"
}

Say ""
Say "  GPU          : $gpuName" White
Say "  VRAM         : $(if ($vramGB -gt 0) { "$vramGB GB" } else { "-" })" White
Say "  RAM          : $ramGB GB" White
if ($pageGB -gt 0) { Say "  Virtual mem  : $([math]::Round($ramGB + $pageGB, 1)) GB (RAM $ramGB GB + pagefile $pageGB GB)" White }
Say "  CPU cores    : $cores" White
if ($driverVersion) { Say "  NVIDIA driver: $driverVersion (nvidia-smi CUDA $cudaReported)" White }
Say "  Selected     : $backendLabel" Green

# ---------------------------------------------------------------------
# 2. Portable llama.cpp runtime installation / reuse
# ---------------------------------------------------------------------
function Get-LocalRuntime {
    $preferred = @(
        (Join-Path $RUNTIME_DIR $backend),
        (Join-Path $ROOT "llama-$backend"),
        (Join-Path $ROOT "llama.cpp")
    )
    foreach ($d in $preferred) {
        $e = Join-Path $d "llama-server.exe"
        if (Test-Path $e) { return $e }
    }
    # Preserve compatibility with an existing llama-server.exe directly under the package.
    $rootExe = Join-Path $ROOT "llama-server.exe"
    if (Test-Path $rootExe) { return $rootExe }
    return $null
}

function Get-TagNumber($tag) {
    if ($tag -match '^b(\d+)$') { return [int]$Matches[1] }
    return $null
}

function Get-LocalReleaseTag($ExePath) {
    $candidates = @()
    $candidates += (Join-Path (Join-Path $RUNTIME_DIR $backend) "runtime-info.json")
    if ($ExePath) { $candidates += (Join-Path (Split-Path $ExePath -Parent) "runtime-info.json") }
    foreach ($f in $candidates) {
        if (Test-Path $f) {
            try {
                $info = Get-Content $f -Raw -Encoding UTF8 | ConvertFrom-Json
                if ($info.release) { return [string]$info.release }
            } catch { }
        }
    }
    return $null
}

function Get-LatestReleaseForBackend($Backend) {
    switch ($Backend) {
        "cuda13" {
            $mainPattern = '^llama-.*-bin-win-cuda-13\.\d+-x64\.zip$'
            $cudartPattern = '^cudart-llama-bin-win-cuda-13\.\d+-x64\.zip$'
        }
        "cuda12" {
            $mainPattern = '^llama-.*-bin-win-cuda-12\.\d+-x64\.zip$'
            $cudartPattern = '^cudart-llama-bin-win-cuda-12\.\d+-x64\.zip$'
        }
        "vulkan" { $mainPattern = '^llama-.*-bin-win-vulkan-x64\.zip$' }
        default   { $mainPattern = '^llama-.*-bin-win-cpu-x64\.zip$' }
    }
    # Do not assume /releases/latest contains binaries. Since v0.5.0 the
    # newest stable release can point to a nightly build while carrying only
    # a marker asset. Search the official release list for the newest release
    # that actually contains the backend we need.
    $releases = Get-ReleasesWithAssets
    foreach ($r in ($releases | Where-Object { -not $_.draft } | Sort-Object { [datetime]$_.published_at } -Descending)) {
        $assets = @($r.assets)
        $candidate = Find-Asset $assets $mainPattern
        if (-not $candidate) { continue }
        $candidateCudart = $null
        if ($Backend -eq "cuda13" -or $Backend -eq "cuda12") {
            $candidateCudart = Find-Asset $assets $cudartPattern
            if (-not $candidateCudart) { continue }
        }
        return @{ Release = $r; Main = $candidate; Cudart = $candidateCudart; Tag = $r.tag_name }
    }
    return $null
}

function Ensure-UpdateLauncher {
    $bat = Join-Path $ROOT "update.bat"
    if (Test-Path $bat) { return }
    $lines = @(
        '@echo off',
        'chcp 65001 >nul',
        'cd /d "%~dp0"',
        '',
        'rem Update the installed llama.cpp runtime to the latest release, then exit.',
        'rem It does not start the server.',
        '"%SystemRoot%\System32\WindowsPowerShell\v1.0\powershell.exe" -NoProfile -ExecutionPolicy Bypass -File "%~dp0llama-oneclick.ps1" -UpdateOnly'
    )
    $lines | Set-Content -Path $bat -Encoding ASCII
}

function Get-ReleasesWithAssets {
    $headers = @{ "User-Agent" = "llama.cpp-portable-launcher"; "Accept" = "application/vnd.github+json" }
    try {
        [Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12
        # The newest stable release may not carry binary assets.  Search the
        # official release list and select the newest release that actually
        # contains the required Windows x64 backend.
        return Invoke-RestMethod -Uri "https://api.github.com/repos/ggml-org/llama.cpp/releases?per_page=100" -Headers $headers -UseBasicParsing
    } catch {
        throw "Cannot query the official llama.cpp GitHub release API: $($_.Exception.Message)"
    }
}

function Find-Asset($assets, $pattern) {
    return $assets | Where-Object { $_.name -match $pattern } | Select-Object -First 1
}

# GitHub exposes "sha256:<hex>" in asset.digest. Verify the download when it is available.
function Test-AssetHash($asset, $path) {
    if ($asset.digest -and ($asset.digest -match '^sha256:([0-9a-fA-F]{64})$')) {
        $actual = (Get-FileHash -Path $path -Algorithm SHA256).Hash
        if ($actual -ne $Matches[1]) {
            throw "SHA-256 mismatch for $($asset.name). The download may be corrupted; please run again."
        }
    }
}


# ---------------------------------------------------------------------
# Parallel download (curl.exe, built into Windows 11)
#   Why: a single Invoke-WebRequest connection to GitHub Release assets
#   is often capped at ~100-200 KB/s from China, while the broadband
#   itself is idle. IDM proves the point: 32 connections saturate it.
#   Each file is split into 16 Range chunks, downloaded by 16 separate
#   curl.exe processes in parallel, then merged in order. The two files
#   (main + cudart) run at the same time, so 32 connections in total.
#   Verified: curl -K config files do NOT work for this -- the `range`
#   option leaks across transfers in --parallel mode, so every chunk
#   downloads the same (last) range. Separate curl.exe processes, each
#   with its own --range argument, download the correct bytes (checked
#   against the official SHA-256 of b12282).
#   Fallback: no curl.exe, unknown file size, or a chunk that keeps
#   failing -> the caller falls back to Invoke-WebRequest.
# ---------------------------------------------------------------------
function Get-CurlExe {
    $cmd = Get-Command curl.exe -ErrorAction SilentlyContinue | Select-Object -First 1
    if ($cmd -and $cmd.Source) { return $cmd.Source }
    $cmd = Get-Command curl -ErrorAction SilentlyContinue | Select-Object -First 1
    if ($cmd -and $cmd.Source) { return $cmd.Source }
    if ($env:SystemRoot) {
        $sysCurl = Join-Path $env:SystemRoot "System32\curl.exe"
        if (Test-Path $sysCurl) { return $sysCurl }
    }
    return $null
}

function Start-CurlChunk($curl, $url, $start, $end, $outFile) {
    $psi = New-Object System.Diagnostics.ProcessStartInfo
    $psi.FileName = $curl
    $psi.Arguments = '-sL --fail --retry 3 --retry-delay 2 -o "' + $outFile + '" --range "' + $start + '-' + $end + '" "' + $url + '"'
    $psi.UseShellExecute = $false
    $psi.CreateNoWindow = $true
    $psi.RedirectStandardOutput = $false
    $psi.RedirectStandardError = $false
    $proc = New-Object System.Diagnostics.Process
    $proc.StartInfo = $psi
    [void]$proc.Start()
    return $proc
}

function Invoke-CurlChunkOnce($curl, $url, $start, $end, $outFile) {
    $psi = New-Object System.Diagnostics.ProcessStartInfo
    $psi.FileName = $curl
    $psi.Arguments = '-sL --fail --retry 3 --retry-delay 2 -o "' + $outFile + '" --range "' + $start + '-' + $end + '" "' + $url + '"'
    $psi.UseShellExecute = $false
    $psi.CreateNoWindow = $true
    $psi.RedirectStandardOutput = $false
    $psi.RedirectStandardError = $false
    $proc = New-Object System.Diagnostics.Process
    $proc.StartInfo = $psi
    [void]$proc.Start()
    $proc.WaitForExit()
    $code = $proc.ExitCode
    $proc.Close()
    return $code
}

function Merge-Chunks($chunks, $outFile) {
    $outStream = [System.IO.File]::Create($outFile)
    try {
        foreach ($c in $chunks) {
            $inStream = [System.IO.File]::OpenRead($c.Path)
            try { $inStream.CopyTo($outStream) } finally { $inStream.Close() }
        }
    } finally { $outStream.Close() }
}

# Downloads every file in $downloads in parallel: 16 Range chunks per
# file, all files at once (16 + 16 = 32 connections when cudart exists).
# $downloads is an array of @{ Asset = <GitHub asset>; OutFile = <path> }.
# Returns $true on success, $false if parallel download is not possible
# (no curl.exe / unknown size / tiny file) so the caller can fall back.
# Throws if a chunk keeps failing after retries.
function Invoke-ParallelDownloads($downloads, $curl) {
    foreach ($d in $downloads) {
        if (-not $d.Asset.size -or [long]$d.Asset.size -lt 20MB) { return $false }
    }
    $threadsPerFile = 16
    $plans = @()
    foreach ($d in $downloads) {
        $totalSize = [long]$d.Asset.size
        $chunkSize = [Math]::Ceiling($totalSize / $threadsPerFile)
        $chunkDir = $d.OutFile + ".parts"
        if (Test-Path $chunkDir) { Remove-Item $chunkDir -Recurse -Force }
        New-Item -ItemType Directory -Path $chunkDir | Out-Null
        $chunks = @()
        for ($i = 0; $i -lt $threadsPerFile; $i++) {
            $start = $i * $chunkSize
            if ($start -ge $totalSize) { break }
            $end = [Math]::Min($start + $chunkSize - 1, $totalSize - 1)
            $chunks += @{ Index = $i; Start = $start; End = $end; ExpectedSize = ($end - $start + 1); Path = (Join-Path $chunkDir ("part{0:D2}" -f $i)) }
        }
        $plans += @{ Asset = $d.Asset; OutFile = $d.OutFile; TotalSize = $totalSize; ChunkDir = $chunkDir; Chunks = $chunks; Procs = @() }
    }
    try {
        foreach ($plan in $plans) {
            foreach ($c in $plan.Chunks) {
                $plan.Procs += (Start-CurlChunk $curl $plan.Asset.browser_download_url $c.Start $c.End $c.Path)
            }
        }
        # Progress: curl runs with -s, so it prints nothing. Poll the chunk
        # files every 500 ms and show one progress bar: total MB, percent,
        # current speed and ETA. This is only a display; the downloads run
        # in the curl processes above.
        $totalBytes = 0
        foreach ($plan in $plans) { $totalBytes += $plan.TotalSize }
        $sw = [System.Diagnostics.Stopwatch]::StartNew()
        $allDone = $false
        while (-not $allDone) {
            $allDone = $true
            foreach ($plan in $plans) {
                foreach ($proc in $plan.Procs) {
                    if (-not $proc.HasExited) { $allDone = $false }
                }
            }
            $doneBytes = 0
            foreach ($plan in $plans) {
                foreach ($c in $plan.Chunks) {
                    if (Test-Path $c.Path) { $doneBytes += (Get-Item $c.Path).Length }
                }
            }
            $elapsed = $sw.Elapsed.TotalSeconds
            if ($elapsed -lt 1) { $elapsed = 1 }
            $speedMB = ($doneBytes / 1MB) / $elapsed
            $pct = 0
            if ($totalBytes -gt 0) { $pct = [Math]::Min(100, [int](($doneBytes * 100) / $totalBytes)) }
            $eta = ""
            if ($speedMB -gt 0 -and $doneBytes -lt $totalBytes) {
                $etaSec = [int]((($totalBytes - $doneBytes) / 1MB) / $speedMB)
                $eta = " ETA ${etaSec}s"
            }
            $status = ("{0:N1} / {1:N1} MB ({2}%)  {3:N2} MB/s{4}" -f ($doneBytes / 1MB), ($totalBytes / 1MB), $pct, $speedMB, $eta)
            Write-Progress -Activity "Downloading llama.cpp" -Status $status -PercentComplete $pct
            if (-not $allDone) { Start-Sleep -Milliseconds 500 }
        }
        Write-Progress -Activity "Downloading llama.cpp" -Completed
        Say ("  Downloaded {0:N1} MB in {1:N1}s ({2:N2} MB/s)" -f ($totalBytes / 1MB), $sw.Elapsed.TotalSeconds, (($totalBytes / 1MB) / $sw.Elapsed.TotalSeconds)) Green
        foreach ($plan in $plans) {
            for ($i = 0; $i -lt $plan.Chunks.Count; $i++) {
                $c = $plan.Chunks[$i]
                $proc = $plan.Procs[$i]
                $code = $proc.ExitCode
                $proc.Close()
                $ok = ($code -eq 0) -and (Test-Path $c.Path) -and ((Get-Item $c.Path).Length -eq $c.ExpectedSize)
                $tries = 0
                while (-not $ok -and $tries -lt 2) {
                    $tries++
                    $code = Invoke-CurlChunkOnce $curl $plan.Asset.browser_download_url $c.Start $c.End $c.Path
                    $ok = ($code -eq 0) -and (Test-Path $c.Path) -and ((Get-Item $c.Path).Length -eq $c.ExpectedSize)
                }
                if (-not $ok) { throw "Parallel download failed for $($plan.Asset.name) part $($c.Index) (chunk $($c.Start)-$($c.End))." }
            }
            Merge-Chunks $plan.Chunks $plan.OutFile
            if ((Get-Item $plan.OutFile).Length -ne $plan.TotalSize) { throw "Parallel download of $($plan.Asset.name) finished, but the merged size is wrong." }
        }
        return $true
    } finally {
        foreach ($plan in $plans) {
            if (Test-Path $plan.ChunkDir) { Remove-Item $plan.ChunkDir -Recurse -Force -ErrorAction SilentlyContinue }
        }
    }
}

function Install-PortableRuntime {
    param([switch]$IsUpdate)
    if (-not (Test-Path $RUNTIME_DIR)) { New-Item -ItemType Directory -Path $RUNTIME_DIR | Out-Null }

    Say ""
    if (-not $IsUpdate) {
        Say "  No suitable local llama.cpp runtime found." Yellow
    }
    Say "  Selecting the official Windows x64 build for: $backendLabel" Yellow
    Say "  Downloading from ggml-org/llama.cpp ..." Cyan

    $latest = Get-LatestReleaseForBackend $backend
    if (-not $latest -or -not $latest.Main) {
        throw "No official Windows x64 build for $backend was found in the latest 100 llama.cpp releases."
    }
    $release = $latest.Release
    $main = $latest.Main
    $cudart = $latest.Cudart
    $tag = $latest.Tag

    $target = Join-Path $RUNTIME_DIR $backend
    $temp = Join-Path $env:TEMP ("llama-cpp-portable-" + [guid]::NewGuid().ToString("N"))
    New-Item -ItemType Directory -Path $temp | Out-Null

    try {
        $mainZip = Join-Path $temp $main.name
        Say "  Release      : $tag" White
        Say "  Binary       : $($main.name)" White
        $allZips = @($mainZip)
        if ($cudart) {
            $cudaZip = Join-Path $temp $cudart.name
            Say "  CUDA runtime : $($cudart.name)" White
            $allZips += $cudaZip
        }
        $parallelOk = $false
        $curl = Get-CurlExe
        if ($curl) {
            Say "  Downloading with 32 connections (16 per file) ..." Cyan
            $downloads = @(@{ Asset = $main; OutFile = $mainZip })
            if ($cudart) { $downloads += @{ Asset = $cudart; OutFile = $cudaZip } }
            try { $parallelOk = Invoke-ParallelDownloads $downloads $curl }
            catch {
                Say "  Parallel download failed ($($_.Exception.Message)) Falling back to single-threaded download." Yellow
                $parallelOk = $false
            }
        }
        if (-not $parallelOk) {
            Say "  Downloading single-threaded ..." Cyan
            Invoke-WebRequest -Uri $main.browser_download_url -OutFile $mainZip -UseBasicParsing
            if ($cudart) { Invoke-WebRequest -Uri $cudart.browser_download_url -OutFile $cudaZip -UseBasicParsing }
        }
        Test-AssetHash $main $mainZip
        if ($cudart) { Test-AssetHash $cudart $cudaZip }

        # Safe replace: extract to a staging folder inside $temp first, verify
        # the new build, and only then swap it in. The old runtime is moved
        # aside as a backup until the swap succeeds, so a failed download or
        # extraction never leaves you with no runtime.
        $staging = Join-Path $temp "extracted"
        New-Item -ItemType Directory -Path $staging | Out-Null

        foreach ($z in $allZips) {
            Expand-Archive -Path $z -DestinationPath $staging -Force
        }

        # Some releases put binaries in a nested directory. Flatten one level when needed.
        $found = Get-ChildItem $staging -Recurse -Filter "llama-server.exe" -File | Select-Object -First 1
        if (-not $found) { throw "Download completed, but llama-server.exe was not found after extraction." }

        # If nested, move the extracted contents to the staging root.
        if ($found.Directory.FullName -ne $staging) {
            $nested = $found.Directory.FullName
            Get-ChildItem $nested -Force | Move-Item -Destination $staging -Force
            if (Test-Path $nested) { Remove-Item $nested -Recurse -Force -ErrorAction SilentlyContinue }
        }

        $info = [ordered]@{
            backend = $backend
            backend_label = $backendLabel
            release = $tag
            asset = $main.name
            cuda_runtime_asset = if ($cudart) { $cudart.name } else { $null }
            installed_at = (Get-Date).ToString("o")
        }
        $info | ConvertTo-Json | Set-Content -Path (Join-Path $staging "runtime-info.json") -Encoding UTF8

        # Copy (not Move) the staging folder into place: $staging lives
        # under $env:TEMP, $target may be on another drive, and Move-Item
        # across volumes is not reliable in Windows PowerShell 5.1.
        # Copy-Item works across drives. $temp is cleaned up by the
        # finally block below, so the staging folder does not linger.
        $backup = $null
        if (Test-Path $target) {
            $backup = "$target.old"
            if (Test-Path $backup) { Remove-Item $backup -Recurse -Force }
            Move-Item $target $backup
        }
        try {
            New-Item -ItemType Directory -Path $target | Out-Null
            Copy-Item (Join-Path $staging "*") $target -Recurse -Force
            if (-not (Test-Path (Join-Path $target "llama-server.exe"))) { throw "Copy to $target completed, but llama-server.exe was not found." }
        } catch {
            if (Test-Path $target) { Remove-Item $target -Recurse -Force -ErrorAction SilentlyContinue }
            if ($backup -and (Test-Path $backup)) { Move-Item $backup $target -ErrorAction SilentlyContinue }
            throw
        }
        if ($backup -and (Test-Path $backup)) { Remove-Item $backup -Recurse -Force -ErrorAction SilentlyContinue }
        return (Join-Path $target "llama-server.exe")
    } finally {
        if (Test-Path $temp) { Remove-Item $temp -Recurse -Force -ErrorAction SilentlyContinue }
    }
}


# ---------------------------------------------------------------------
# 2a. DSpark helpers
# ---------------------------------------------------------------------
function Get-ExeHelp($exePath) {
    if ($script:HelpCache.ContainsKey($exePath)) { return $script:HelpCache[$exePath] }
    $prev = $ErrorActionPreference
    $ErrorActionPreference = "Continue"     # PS 5.1: native stderr + Stop would abort here
    $txt = ""
    try { $txt = (& $exePath --help 2>&1 | ForEach-Object { "$_" }) -join "`n" } catch { }
    $ErrorActionPreference = $prev
    $script:HelpCache[$exePath] = $txt
    return $txt
}

# Returns the preset key names this runtime uses for DSpark, or $null when
# the runtime cannot do DSpark (older build / build without PR #32218).
function Get-DsparkCaps($exePath) {
    if (-not $exePath -or -not (Test-Path $exePath)) { return $null }
    $h = Get-ExeHelp $exePath
    if (-not $h) { return $null }
    if ($h -notmatch 'draft-dspark') { return $null }
    if ($h -notmatch '--spec-type') { return $null }
    if ($h -notmatch '--spec-draft-n-max') { return $null }
    $model = $null
    foreach ($f in @("--spec-draft-model", "--model-draft")) { if ($h -match [regex]::Escape($f)) { $model = $f; break } }
    $ngl = $null
    foreach ($f in @("--spec-draft-ngl", "--n-gpu-layers-draft", "--gpu-layers-draft")) { if ($h -match [regex]::Escape($f)) { $ngl = $f; break } }
    if (-not $model -or -not $ngl) { return $null }
    return @{ Model = $model.TrimStart('-'); Ngl = $ngl.TrimStart('-'); Type = "spec-type"; NMax = "spec-draft-n-max" }
}

# Does this runtime accept the drafter's tensor shapes? The only reliable
# test is the loader the server itself uses, so start llama-server briefly with
# the drafter as its model (CPU only, tiny context) and read its log. Only a
# clear shape / load error counts as "incompatible"; anything unclear (timeout,
# other error) is treated as OK so a false alarm cannot disable DSpark.
function Read-SharedText($path) {
    try {
        $fs = [System.IO.File]::Open($path, 'Open', 'Read', 'ReadWrite')
        try { $sr = New-Object System.IO.StreamReader($fs); return $sr.ReadToEnd() } finally { $fs.Close() }
    } catch { return "" }
}

function Test-DraftLoads($exePath, $draftPath) {
    if (-not $draftPath -or -not (Test-Path $draftPath)) { return $true }
    $listener = New-Object System.Net.Sockets.TcpListener([System.Net.IPAddress]::Loopback, 0)
    $listener.Start(); $port = $listener.LocalEndpoint.Port; $listener.Stop()
    $tag = [guid]::NewGuid().ToString("N")
    $outF = Join-Path $env:TEMP "llama-probe-$tag.out"
    $errF = Join-Path $env:TEMP "llama-probe-$tag.err"
    $proc = $null
    $verdict = $true
    try {
        $argLine = '-m "' + $draftPath + '" -ngl 0 -c 64 --host 127.0.0.1 --port ' + $port
        $proc = Start-Process -FilePath $exePath -ArgumentList $argLine -PassThru -WindowStyle Hidden `
                -RedirectStandardOutput $outF -RedirectStandardError $errF
        $sw = [System.Diagnostics.Stopwatch]::StartNew()
        while ($sw.Elapsed.TotalSeconds -lt 40) {
            Start-Sleep -Milliseconds 500
            $txt = (Read-SharedText $outF) + "`n" + (Read-SharedText $errF)
            if ($txt -match 'wrong shape|check_tensor_dims') { $verdict = $false; break }
            if ($txt -match 'listening on|server is listening') { break }
            if ($proc.HasExited) { break }
        }
    } catch { $verdict = $true }
    finally {
        if ($proc -and -not $proc.HasExited) { try { $proc.Kill() } catch { } }
        Remove-Item $outF, $errF -Force -ErrorAction SilentlyContinue
    }
    return $verdict
}

# Returns the DSpark flag names when this runtime has DSpark AND can read
# the drafter, otherwise $null.
function Test-DsparkRuntime($exePath) {
    $c = Get-DsparkCaps $exePath
    if (-not $c) { return $null }
    if (-not (Test-DraftLoads $exePath $script:ProbeDraft)) {
        Say "  This build knows DSpark but cannot read the drafter file (format mismatch)." Yellow
        return $null
    }
    return $c
}

function Test-DsparkFamily($name) {
    foreach ($fam in $DSPARK_FAMILIES) { if ($name -match [regex]::Escape($fam)) { return $true } }
    return $false
}

# Best drafter for one main model file: same folder first, then anywhere
# under models\. Only dspark-* files of the same family. Q8_0 is the
# recommended drafter (smallest, least VRAM); a BF16 drafter is only a
# fallback, so prefer Q8_0, then the smallest file.
function Find-DsparkDraft($mainFile) {
    if (-not (Test-DsparkFamily $mainFile.Name)) { return $null }
    $all = @(Get-ChildItem $MODELS_DIR -Recurse -Filter "dspark-*.gguf" -File -ErrorAction SilentlyContinue |
             Where-Object { Test-DsparkFamily $_.Name })
    if ($all.Count -eq 0) { return $null }
    $best = $all | Sort-Object -Property @(
        @{ Expression = { if ($_.DirectoryName -eq $mainFile.DirectoryName) { 0 } else { 1 } } },
        @{ Expression = { if ($_.Name -match 'Q8_0') { 0 } else { 1 } } },
        @{ Expression = { $_.Length } },
        @{ Expression = { $_.Name } }
    ) | Select-Object -First 1
    return $best
}

function Get-RelToRoot($fullPath) {
    $r = $ROOT.TrimEnd('\', '/')
    if ($fullPath.StartsWith($r, [System.StringComparison]::OrdinalIgnoreCase)) {
        return "./" + $fullPath.Substring($r.Length).TrimStart('\', '/').Replace('\', '/')
    }
    return $fullPath.Replace('\', '/')
}


# update.bat path: after the runtime update, also settle DSpark (compat probe,
# custom build, source build) so one double-click fixes everything.
function Invoke-DsparkAfterUpdate($exePath) {
    $script:exe = $exePath
    $script:HelpCache = @{}
    Initialize-Dspark
    if ($script:DsparkActive) { Say "  DSpark ready. Start the server with start.bat." Green }
}

# llama.cpp's router auto-pairs a dspark-* file that sits next to a model and
# then tries to load it, even when presets.ini asks for no drafter (a bad
# drafter then kills the whole model). Keep all drafters in models\_drafters\,
# where they are never paired automatically; presets.ini points to them
# explicitly when DSpark is usable.
function Move-DraftersAside {
    $dest = Join-Path $MODELS_DIR "_drafters"
    $files = @(Get-ChildItem $MODELS_DIR -Recurse -Filter "dspark-*.gguf" -File -ErrorAction SilentlyContinue |
               Where-Object { $_.DirectoryName -ne $dest })
    foreach ($f in $files) {
        try {
            if (-not (Test-Path $dest)) { New-Item -ItemType Directory -Path $dest | Out-Null }
            $target = Join-Path $dest $f.Name
            if (Test-Path $target) { Say "  Drafter $($f.Name) already exists in models\_drafters; left in place." Yellow; continue }
            Move-Item -LiteralPath $f.FullName -Destination $target
            Say "  Moved drafter $($f.Name) to models\_drafters\ (stops llama.cpp from auto-loading it)." Cyan
        } catch { Say "  Could not move $($f.Name): $($_.Exception.Message)" Yellow }
    }
}

# ---------------------------------------------------------------------
# DSpark auto-tune: measure, do not guess. For each model + drafter the
# launcher starts a temporary llama-server a few times (no DSpark, then each
# n-max candidate) and generates two workloads (long free-form writing, and
# code), reading the server's own speed numbers. Result modes:
#   on      DSpark is >= 10% faster on BOTH workloads -> the normal model entry uses it
#   variant DSpark only wins on code -> normal entry stays plain, and an extra
#           "<model>-dspark" entry is offered in the model list
#   off     no clear win -> no DSpark
# Results are cached in dspark-tune.json (keyed by GPU, backend, llama.cpp
# build, model and drafter files), so later launches cost nothing.
# ---------------------------------------------------------------------
function Join-ProcArgs($list) {
    $parts = @()
    foreach ($x in $list) {
        $s = [string]$x
        if ($s -match '[\s"]') { $s = '"' + ($s -replace '"', '\"') + '"' }
        $parts += $s
    }
    return ($parts -join ' ')
}

function Get-FreePort {
    $l = New-Object System.Net.Sockets.TcpListener([System.Net.IPAddress]::Loopback, 0)
    $l.Start(); $p = $l.LocalEndpoint.Port; $l.Stop()
    return $p
}

function Invoke-TuneRequest($port, $prompt, $maxTokens) {
    $body = @{ model = "tune"; messages = @(@{ role = "user"; content = $prompt }); max_tokens = $maxTokens; stream = $false; cache_prompt = $false } |
            ConvertTo-Json -Depth 6 -Compress
    $bytes = [System.Text.Encoding]::UTF8.GetBytes($body)
    $sw = [System.Diagnostics.Stopwatch]::StartNew()
    $resp = Invoke-RestMethod -Uri "http://127.0.0.1:$port/v1/chat/completions" -Method Post -Body $bytes -ContentType "application/json" -TimeoutSec 900
    return @{ Resp = $resp; Sec = $sw.Elapsed.TotalSeconds }
}

# Start one temporary server, run both workloads, return tokens/s per workload (+ draft counters), or $null on any failure.
function Measure-ServerSpeed($argLine, $port) {
    $tmp = [System.IO.Path]::GetTempPath()
    $id = [guid]::NewGuid().ToString("N")
    $outF = Join-Path $tmp "llama-tune-$id.out"
    $errF = Join-Path $tmp "llama-tune-$id.err"
    $proc = $null
    $result = $null
    try {
        $proc = Start-Process -FilePath $script:exe -ArgumentList $argLine -PassThru -WindowStyle Hidden `
                -RedirectStandardOutput $outF -RedirectStandardError $errF
        $ready = $false
        $sw = [System.Diagnostics.Stopwatch]::StartNew()
        while ($sw.Elapsed.TotalSeconds -lt 300) {
            if ($proc.HasExited) { break }
            try {
                $r = Invoke-WebRequest -Uri "http://127.0.0.1:$port/health" -UseBasicParsing -TimeoutSec 3
                if ($r.StatusCode -eq 200) { $ready = $true; break }
            } catch { }
            Start-Sleep -Milliseconds 700
        }
        if ($ready) {
            [void](Invoke-TuneRequest $port "Say hello." 8)    # warm-up (graph build, caches)
            $rates = @{}; $drafted = 0; $accepted = 0
            foreach ($p in $DSPARK_TUNE_PROMPTS) {
                $t = Invoke-TuneRequest $port $p.text $p.tokens
                $resp = $t.Resp
                $v = $null
                if ($resp.usage -and $resp.usage.completion_tokens -and $t.Sec -gt 0) { $v = [double]$resp.usage.completion_tokens / $t.Sec }
                if ($resp.timings -and $resp.timings.predicted_per_second) { $v = [double]$resp.timings.predicted_per_second }
                if ($v) { $rates[$p.name] = $v }
                if ($resp.timings -and $resp.timings.draft_n) { $drafted += [int]$resp.timings.draft_n }
                if ($resp.timings -and $resp.timings.draft_n_accepted) { $accepted += [int]$resp.timings.draft_n_accepted }
            }
            if ($rates.Count -eq @($DSPARK_TUNE_PROMPTS).Count) {
                $result = @{ Rates = $rates; Drafted = $drafted; Accepted = $accepted }
            }
        }
    } catch {
        $result = $null
    } finally {
        if ($proc) {
            if (-not $proc.HasExited) { try { $proc.Kill() } catch { } }
            try { [void]$proc.WaitForExit(8000) } catch { }
        }
        Remove-Item $outF, $errF -Force -ErrorAction SilentlyContinue
    }
    return $result
}

function Get-TuneArgs($mainPath, $mmprojPath, $ctxN, $draftPath, $nmax, $sampling, $port) {
    $a = @("-m", $mainPath, "--host", "127.0.0.1", "--port", "$port", "-t", "$threads", "-c", "$ctxN")
    if ($mmprojPath) { $a += @("--mmproj", $mmprojPath) }
    if (Has "--parallel")     { $a += @("-np", "1") }
    if (Has "--ubatch-size")  { $a += @("-ub", "1024") }
    if (Has "--batch-size")   { $a += @("-b", "2048") }
    if     ($faMode -eq "value") { $a += @("-fa", "on") }
    elseif ($faMode -eq "flag")  { $a += "-fa" }
    if ($kvq -and (Has "--cache-type-k")) {
        $a += @("--cache-type-k", "q8_0")
        if ($kvqV) { $a += @("--cache-type-v", "q8_0") }
    }
    if (Has "--jinja") { $a += "--jinja" }
    if ($THINKING -eq "off" -and (Has "--reasoning-budget")) { $a += @("--reasoning-budget", "0") }
    if (Has "--fit-target") { $a += @("--fit-target", $(if ($vramGB -ge 16) { "2048" } else { "1024" })) }
    elseif ($vendor -ne "cpu") { $a += @("-ngl", "99") }
    if ($sampling) {
        $a += @("--temp", $sampling.temp, "--top-p", $sampling["top-p"], "--top-k", $sampling["top-k"], "--min-p", $sampling["min-p"])
    }
    if ($draftPath) {
        $c = $script:DsparkCaps
        $a += @("--$($c.Model)", $draftPath, "--$($c.Type)", "draft-dspark", "--$($c.NMax)", "$nmax", "--$($c.Ngl)", "$DSPARK_DRAFT_NGL")
    }
    return $a
}

function Measure-TuneConfig($mainPath, $mmprojPath, $ctxN, $draftPath, $nmax, $sampling) {
    $port = Get-FreePort
    $a = Get-TuneArgs $mainPath $mmprojPath $ctxN $draftPath $nmax $sampling $port
    return (Measure-ServerSpeed (Join-ProcArgs $a) $port)
}

function Get-DsparkTune($mainFile, $mmprojPath, $draftFile, $ctxBase, $ctxDraft, $sampling) {
    $cachePath = Join-Path $PSScriptRoot "dspark-tune.json"
    $tag = ""
    try { $tag = [string](Get-LocalReleaseTag $script:exe) } catch { }
    $cands = ($DSPARK_NMAX_CANDIDATES -join ",")
    $key = ("v5|{0}|{1}|{2}|{3}|{4}:{5}|{6}:{7}|{8}|{9}|nmax={10}|minGain={11}" -f $gpuName, $vramGB, $backend, $tag, $mainFile.Name, $mainFile.Length, $draftFile.Name, $draftFile.Length, $ctxBase, $ctxDraft, $cands, $DSPARK_MIN_GAIN)
    $entries = @()
    if (Test-Path $cachePath) {
        try {
            $obj = Get-Content $cachePath -Raw -Encoding UTF8 | ConvertFrom-Json
            if ($obj.entries) { $entries = @($obj.entries) }
        } catch { $entries = @() }
    }
    foreach ($e in $entries) {
        if ($e.key -eq $key) {
            Say "  DSpark tune (cached) for $($mainFile.Name): $($e.summary)" Cyan
            return @{ Mode = [string]$e.mode; NMax = [int]$e.nmax; Summary = [string]$e.summary }
        }
    }
    Say ""
    Say "  DSpark auto-tune for $($mainFile.Name): first run only, takes several minutes (English + Chinese writing, code) ..." Cyan
    $fail = @{ Mode = "off"; NMax = 0; Summary = "DSpark tune failed; DSpark off" }
    try {
        $names = @($DSPARK_TUNE_PROMPTS | ForEach-Object { $_.name })
        $base = Measure-TuneConfig $mainFile.FullName $mmprojPath $ctxBase $null 0 $sampling
        if (-not $base) {
            Say "    baseline measurement failed; DSpark left off for now (will retry next time presets.ini is generated)." Yellow
            return $fail
        }
        $baseTxt = ($names | ForEach-Object { "{0} {1:N1}" -f $_, $base.Rates[$_] }) -join " | "
        Say ("    without DSpark   : {0} t/s" -f $baseTxt) Green
        $results = @()
        $cands = @()
        foreach ($n in $DSPARK_NMAX_CANDIDATES) {
            $m = Measure-TuneConfig $mainFile.FullName $mmprojPath $ctxDraft $draftFile.FullName $n $sampling
            if (-not $m) { Say "    DSpark n-max $n   : measurement failed" Yellow; continue }
            $gains = @{}
            $parts = @()
            foreach ($nm in $names) {
                $gains[$nm] = $m.Rates[$nm] / $base.Rates[$nm]
                $parts += ("{0} {1:N1} (x{2:N2})" -f $nm, $m.Rates[$nm], $gains[$nm])
            }
            $acc = 0.0
            if ($m.Drafted -gt 0) { $acc = 100.0 * $m.Accepted / $m.Drafted }
            Say ("    DSpark n-max {0}    : {1} | accepted {2:N0}%" -f $n, ($parts -join " | "), $acc) Green
            $rec = [ordered]@{ nmax = $n; accepted_pct = [math]::Round($acc, 1) }
            foreach ($nm in $names) { $rec[$nm + "_tps"] = [math]::Round($m.Rates[$nm], 2) }
            $results += $rec
            $minG = ($names | ForEach-Object { $gains[$_] } | Measure-Object -Minimum).Minimum
            $cands += @{ N = $n; Gains = $gains; MinGain = $minG; CodeGain = $gains["code"] }
        }
        $mode = "off"; $nmax = 0
        $bothBest = $null; $codeBest = $null
        foreach ($c in $cands) {
            if ($c.MinGain -ge $DSPARK_MIN_GAIN -and (-not $bothBest -or $c.MinGain -gt $bothBest.MinGain)) { $bothBest = $c }
            if ($c.CodeGain -ge $DSPARK_MIN_GAIN -and (-not $codeBest -or $c.CodeGain -gt $codeBest.CodeGain)) { $codeBest = $c }
        }
        if ($bothBest) {
            $mode = "on"; $nmax = $bothBest.N
            $summary = ("DSpark ON, n-max {0}: at least x{1:N2} on every workload (English/Chinese writing, code)" -f $nmax, $bothBest.MinGain)
        } elseif ($codeBest) {
            $mode = "variant"; $nmax = $codeBest.N
            $worst = ($names | Where-Object { $_ -ne "code" -and $codeBest.Gains[$_] -lt $DSPARK_MIN_GAIN } | ForEach-Object { "{0} x{1:N2}" -f $_, $codeBest.Gains[$_] }) -join ", "
            $summary = ("DSpark helps code (x{0:N2}, n-max {1}) but not for ({2}); normal entry stays plain, extra -dspark entry offered" -f $codeBest.CodeGain, $nmax, $worst)
        } else {
            $summary = "DSpark OFF: not >= 10% faster on code or writing"
        }
        Say "    -> $summary" Cyan
        $entry = [ordered]@{ key = $key; mode = $mode; nmax = $nmax; summary = $summary; baseline = $base.Rates; results = $results; date = (Get-Date).ToString("o") }
        $keep = @($entries | Where-Object { $_.key -ne $key })
        $list = @($keep) + @($entry)
        if ($list.Count -gt 20) { $list = $list[($list.Count - 20)..($list.Count - 1)] }
        try {
            ConvertTo-Json -InputObject ([ordered]@{ entries = [object[]]$list }) -Depth 8 | Set-Content -Path $cachePath -Encoding UTF8
        } catch { }
        return @{ Mode = $mode; NMax = $nmax; Summary = $summary }
    } catch {
        Say "    auto-tune failed: $($_.Exception.Message)" Yellow
        return $fail
    }
}

# Decide once per launch whether DSpark can be used, and make $script:exe
# a runtime that supports it when possible. Never throws; any failure
# degrades to "no drafter" so normal models keep working.
function Initialize-Dspark {
    $script:DsparkActive = $false
    $script:DsparkCaps = $null
    if (-not (Test-Path $MODELS_DIR)) { return }
    Move-DraftersAside
    if ($DSPARK -eq "off") { return }

    $mains = @(Get-ChildItem $MODELS_DIR -Recurse -Filter "*.gguf" -File -ErrorAction SilentlyContinue |
               Where-Object { $_.Name -notmatch '^mmproj' -and $_.Name -notmatch $DRAFT_PREFIX_RE -and (Test-DsparkFamily $_.Name) })
    $pairs = @()
    foreach ($m in $mains) {
        $d = Find-DsparkDraft $m
        if ($d) { $pairs += @{ Main = $m; Draft = $d } }
    }
    $stray = @(Get-ChildItem $MODELS_DIR -Recurse -Filter "dspark-*.gguf_file" -File -ErrorAction SilentlyContinue)
    if ($stray.Count -gt 0) {
        Say ""
        Say "  Found $($stray[0].Name): rename it from .gguf_file to .gguf to use DSpark." Yellow
    }
    if ($pairs.Count -eq 0) { return }

    Say ""
    Say "  DSpark drafter found: $($pairs[0].Draft.Name)" Cyan
    $script:ProbeDraft = $pairs[0].Draft.FullName

    $caps = Test-DsparkRuntime $script:exe
    # Custom build (e.g. self-compiled PR #32218) dropped into runtime\dspark\
    if (-not $caps) {
        foreach ($d in @((Join-Path $RUNTIME_DIR "dspark"), (Join-Path $RUNTIME_DIR "dspark-$backend"))) {
            $e = Join-Path $d "llama-server.exe"
            if (Test-Path $e) {
                $c = Test-DsparkRuntime $e
                if ($c) { $script:exe = $e; $caps = $c; Say "  Using custom DSpark build: $e" Green; break }
            }
        }
    }
    # One official update attempt (router children run the same exe, so the
    # whole runtime must support DSpark, not just one model).
    if (-not $caps) {
        Say "  Current llama.cpp build cannot use this DSpark drafter (needs PR #32218 support and a matching format)." Yellow
        Say "  Checking for a newer official build ..." Yellow
        try {
            $latest = Get-LatestReleaseForBackend $backend
            $localTag = Get-LocalReleaseTag $script:exe
            $newer = $true
            if ($latest -and $localTag) {
                $ln = Get-TagNumber $localTag; $rn = Get-TagNumber $latest.Tag
                if ($ln -and $rn) { $newer = ($rn -gt $ln) } else { $newer = ($latest.Tag -ne $localTag) }
            }
            if ($latest -and $newer) {
                $running = Get-Process -Name "llama-server" -ErrorAction SilentlyContinue
                if ($running) { throw "llama-server is already running; close it and start again." }
                $script:exe = Install-PortableRuntime -IsUpdate
                $script:HelpCache = @{}
                $caps = Test-DsparkRuntime $script:exe
            } else {
                Say "  Already on the newest official build ($localTag)." Yellow
            }
        } catch {
            Say "  Official update skipped: $($_.Exception.Message)" Yellow
        }
    }
    if (-not $caps) {
        Say ""
        Say "  DSpark is NOT enabled: no runtime that supports AND can read this drafter was found." Yellow
        Say "  If the drafter is from a different llama.cpp revision, re-download it from the model page when it is updated." Yellow
        Say "  The model will still load normally, just without speculative decoding." Yellow
        Say "  To enable it: run update.bat for the newest official build (PR #32218 is merged upstream)," Yellow
        Say "  or put a llama-server.exe that supports it (with its DLLs) into runtime\dspark\ ." Yellow
        return
    }
    $script:DsparkCaps = $caps
    $script:DsparkActive = $true
    Say "  DSpark available; it is auto-tuned per model and used only where it measures faster." Green
}

$exe = Get-LocalRuntime
$script:exe = $exe

# ---------------------------------------------------------------------
# 2b. Update-only mode (update.bat / -UpdateOnly)
#      Never starts the server. Launching (start.bat) never reaches here
#      with -UpdateOnly, so launching never checks for updates and never
#      blocks on a missing network.
# ---------------------------------------------------------------------
if ($UpdateOnly) {
    $running = Get-Process -Name "llama-server" -ErrorAction SilentlyContinue
    if ($running) {
        Say ""
        Say "  llama-server is still running. Close it first, then run update.bat again." Yellow
        Read-Host "  Press Enter to exit"; exit 1
    }

    if (-not $exe) {
        Say ""
        Say "  No local runtime found. Installing the latest release..." Cyan
        try { $exe = Install-PortableRuntime }
        catch { Fail "Automatic llama.cpp installation failed.`n`n$($_.Exception.Message)" }
        Say ""
        Say "  Installed: $exe" Green
        Invoke-DsparkAfterUpdate $exe
        Read-Host "  Press Enter to exit"; exit 0
    }

    $localTag = Get-LocalReleaseTag $exe
    if (-not $localTag) {
        Say ""
        Say "  Local version is unknown (no runtime-info.json). This may be a manual install." Yellow
        $ans = Read-Host "  Replace it with the latest official build? (y/N)"
        if ($ans -notmatch '^[Yy]$') { Say "  Update cancelled. Local runtime left unchanged." Yellow; exit 0 }
        try { $exe = Install-PortableRuntime -IsUpdate }
        catch { Fail "Update failed. Local runtime was left unchanged.`n`n$($_.Exception.Message)" }
        Say ""
        Say "  Updated: $exe" Green
        Invoke-DsparkAfterUpdate $exe
        Read-Host "  Press Enter to exit"; exit 0
    }

    Say ""
    Say "  Local version : $localTag" White
    try {
        $latest = Get-LatestReleaseForBackend $backend
    } catch {
        Say ""
        Say "  Cannot reach GitHub ($($_.Exception.Message)). Update skipped; local runtime is unchanged." Yellow
        Read-Host "  Press Enter to exit"; exit 0
    }
    if (-not $latest) {
        Say "  No official Windows x64 build for $backend was found. Update skipped; local runtime is unchanged." Yellow
        Read-Host "  Press Enter to exit"; exit 0
    }
    Say "  Latest online : $($latest.Tag)" White

    $localNum = Get-TagNumber $localTag
    $latestNum = Get-TagNumber $latest.Tag
    if ($localNum -and $latestNum) { $isLatest = ($latestNum -le $localNum) }
    else { $isLatest = ($latest.Tag -eq $localTag) }

    if ($isLatest) {
        Say ""
        Say "  Already up to date ($localTag). Nothing to download." Green
        Invoke-DsparkAfterUpdate $exe
        Read-Host "  Press Enter to exit"; exit 0
    }

    Say ""
    Say "  Updating $localTag -> $($latest.Tag) ..." Cyan
    try { $exe = Install-PortableRuntime -IsUpdate }
    catch { Fail "Update failed. Local runtime was left unchanged.`n`n$($_.Exception.Message)" }
    Say ""
    Say "  Updated to $($latest.Tag): $exe" Green
    Invoke-DsparkAfterUpdate $exe
    # New-PresetsFile is defined further down; it is not available yet here.
    # presets.ini is generated / refreshed on the next normal launch.
    if (Get-Command New-PresetsFile -ErrorAction SilentlyContinue) {
        if (New-PresetsFile) { Say "  presets.ini auto-generated (fixed ctx-size, measured for this GPU + model)" Green }
    }
    Read-Host "  Press Enter to exit"; exit 0
}

if (-not $exe) {
    try { $exe = Install-PortableRuntime }
    catch { Fail "Automatic llama.cpp installation failed.`n`n$($_.Exception.Message)" }
}

if (-not $exe -or -not (Test-Path $exe)) {
    Fail "llama-server.exe was not found after installation."
}
$script:exe = $exe

# Create update.bat in the package root if it is missing, so an older
# copy of this package gains the updater on its next launch.
Ensure-UpdateLauncher

# DSpark: may switch $exe to a DSpark-capable runtime (custom build or one
# official update). Must run before the --help probe below.
Initialize-Dspark
$exe = $script:exe

Say ""
Say "  llama.cpp    : $exe" Green

# ---------------------------------------------------------------------
# 3. Choose port
#    On Windows, 8080 is frequently inside Hyper-V / WSL reserved ranges
#    (visible via netsh). Binding then fails with an obscure error,
#    so we probe first and fall back.
# ---------------------------------------------------------------------
$reserved = @()
try {
    $out = & netsh int ipv4 show excludedportrange protocol=tcp 2>$null
    foreach ($l in $out) {
        if ($l -match "^\s*(\d+)\s+(\d+)\s*$") { $reserved += ,@([int]$Matches[1], [int]$Matches[2]) }
    }
} catch { }

function Test-PortFree($p) {
    foreach ($r in $reserved) { if ($p -ge $r[0] -and $p -le $r[1]) { return $false } }
    if (Get-NetTCPConnection -LocalPort $p -State Listen -ErrorAction SilentlyContinue) { return $false }
    return $true
}

$PORT = $null
foreach ($cand in @($PORT_PREF, 8090, 8081, 8188, 11434, 18080)) {
    if (Test-PortFree $cand) { $PORT = $cand; break }
}
if (-not $PORT) { $PORT = 18080 }
if ($PORT -ne $PORT_PREF) { Say ""; Say "  Port $PORT_PREF is occupied or system-reserved, using $PORT instead" Yellow }


# ---------------------------------------------------------------------
# 4. Probe which flags the current version supports
#    (flag names change between versions; probe first to avoid immediate crash)
# ---------------------------------------------------------------------
$prevEAP = $ErrorActionPreference
$ErrorActionPreference = "Continue"     # PS 5.1: native stderr + Stop would abort here
$help = (& $exe --help 2>&1 | ForEach-Object { "$_" }) -join "`n"
$ErrorActionPreference = $prevEAP
function Has($flag) { return $help -match [regex]::Escape($flag) }

if (-not (Has "--models-dir")) {
    Say ""
    Say "  Your llama.cpp version is too old and does not support router mode (hot model switching)." Red
    Say "  Delete the runtime\$backend folder and run start.bat again to download the latest build." Yellow
    Read-Host "  Press Enter to exit"; exit 1
}

# Flash Attention: new syntax is -fa on/off/auto, old syntax is a pure flag
$faMode = "none"
if (Has "--flash-attn") {
    if ($help -match "flash-attn.*\[on\|off\|auto\]") { $faMode = "value" } else { $faMode = "flag" }
}

# ---------------------------------------------------------------------
# 5. Calculate parameters according to VRAM tier
#    Note: -ngl / layer offloading is left to llama.cpp's own --fit,
#    which measures free VRAM before loading and automatically drops layers
#    / offloads MoE experts to system RAM. Far more accurate than manual -ngl.
#    Here we only decide the strategy: context length and whether to quantize KV.
# ---------------------------------------------------------------------
if ($vramGB -ge 32)     { $ctx = 32768; $kvq = $false; $maxModels = 2; $tier = "32G+ (5090 / pro cards)" }
elseif ($vramGB -ge 24) { $ctx = 32768; $kvq = $true;  $maxModels = 1; $tier = "24G tier (4090 / 3090)" }
elseif ($vramGB -ge 16) { $ctx = 32768; $kvq = $true;  $maxModels = 1; $tier = "16G tier (4080 / 5070Ti / 7900XT)" }
elseif ($vramGB -ge 11) { $ctx = 16384; $kvq = $true;  $maxModels = 1; $tier = "12G tier (3060 12G / 4070)" }
elseif ($vramGB -ge 7)  { $ctx = 8192;  $kvq = $true;  $maxModels = 1; $tier = "8G tier (3060Ti / 4060)" }
elseif ($vramGB -ge 4)  { $ctx = 4096;  $kvq = $true;  $maxModels = 1; $tier = "6G and below (entry / laptop)" }
else                    { $ctx = 4096;  $kvq = $true;  $maxModels = 1; $tier = "Pure CPU mode (will be slow)" }

# Cap context if system RAM is low
if ($ramGB -lt 16 -and $ctx -gt 8192) { $ctx = 8192 }

# V-cache quantization requires Flash Attention; without it we only quantize K
$kvqV = $kvq -and ($faMode -ne "none")

# YaRN: if enabled, override the tier-calculated ctx with the target length
$yarnOn = $false
if ($YARN_CTX -gt $YARN_ORIG_CTX) {
    if (Has "--rope-scaling") {
        $yarnOn = $true
        $ctx    = $YARN_CTX
        $yarnScale = [math]::Round($YARN_CTX / $YARN_ORIG_CTX, 2)
        Say ""
        Say "  YaRN enabled: $YARN_ORIG_CTX -> $YARN_CTX (scale $yarnScale)" Yellow
        Say "  KV cache will grow proportionally; if VRAM is insufficient a large amount will spill to RAM and speed will drop noticeably." Yellow
        Say "  Short-conversation quality is also affected. Set YARN_CTX back to 0 when you do not need long context." Yellow
    } else {
        Say ""
        Say "  This version does not support --rope-scaling; YaRN setting ignored." Yellow
    }
}

# Thinking mode interaction: raise generation limit when thinking is on so <think> has room
if ($THINKING -ne "off" -and $MAX_PREDICT -lt 16384) { $MAX_PREDICT = 16384 }

Say ""
Say "  Matched tier : $tier" Green
Say "  Backend      : $backendLabel" Green
Say "  Port         : $PORT" Green
Say "  Thinking     : $(switch ($THINKING) { 'off' { 'off (answer directly)' } 'on' { 'on' } default { 'follow model default' } })" Green
Say "  Max predict  : $MAX_PREDICT tokens" Green
Say "  DSpark       : $(if ($script:DsparkActive) { 'available (used only where measured faster)' } elseif ($DSPARK -eq 'off') { 'off (disabled in script)' } else { 'off / no drafter found' })" Green

# ---------------------------------------------------------------------
# 6. Models directory
# ---------------------------------------------------------------------
if (-not (Test-Path $MODELS_DIR)) { New-Item -ItemType Directory -Path $MODELS_DIR | Out-Null }
# Sidecar drafters (dspark-*, mtp-*, dflash-*) are not models on their own.
$ggufs = @(Get-ChildItem $MODELS_DIR -Recurse -Filter "*.gguf" -ErrorAction SilentlyContinue |
           Where-Object { $_.Name -notmatch $DRAFT_PREFIX_RE })

Say ""
if ($ggufs.Count -eq 0) {
    Say "  models folder is empty." Yellow
    Say "  Recommended models for your VRAM (place them into the models folder):" Yellow
    if     ($vramGB -ge 24) { Say "    - Qwen3 32B Instruct  Q4_K_M   (~20 GB)" }
    elseif ($vramGB -ge 16) { Say "    - Qwen3 14B Instruct  Q4_K_M   (~9 GB)" }
    elseif ($vramGB -ge 11) { Say "    - Qwen3 14B Instruct  Q4_K_M   (~9 GB)" }
    elseif ($vramGB -ge 7)  { Say "    - Qwen3 8B Instruct   Q4_K_M   (~5 GB)" }
    else                    { Say "    - Qwen3 4B Instruct   Q4_K_M   (~2.5 GB)" }
    Say ""
    Say "  Multi-part GGUFs or multimodal models with mmproj should each go into their own sub-folder." DarkGray
    Say "  After placing the files, re-run this script." DarkGray
    Read-Host "  Press Enter to exit"; exit 0
}

Say "  Found $($ggufs.Count) model(s):" Green
$ggufs | Select-Object -First 8 | ForEach-Object {
    Say ("    - {0}  ({1} GB)" -f $_.Name, [math]::Round($_.Length / 1GB, 1)) DarkGray
}
if ($ggufs.Count -gt 8) { Say "    - ...and $($ggufs.Count - 8) more" DarkGray }

# ---------------------------------------------------------------------
# 6b. Auto-generate presets.ini (once, only when the file is missing)
#      Rules:
#      - Never overwrites an existing presets.ini. A hand-written file
#        always wins; delete it yourself if you want a fresh one.
#      - Model / mmproj paths come from scanning models\: one section
#        per folder, section name = folder name, mmproj-*.gguf in the
#        same folder is paired automatically.
#      - ctx-size is a FIXED number, measured once by llama.cpp's own
#        llama-fit-params tool (it reads the GGUF header and measures
#        this GPU): the largest ctx that fits with all layers on GPU.
#        The mmproj file size is added to the fit reserve, because
#        auto-fit does not count mmproj VRAM (known llama.cpp issue:
#        fit can look successful and still OOM while loading mmproj).
#        Cache type matches the launcher (q8_0 K+V) so the measured
#        number matches what the server will actually use.
#      - If the tool is missing or fails, fall back to the VRAM-tier
#        ctx already calculated above ($ctx). Still fixed, still safe.
#      - Sampling comes from the model family's official table
#        (Qwen3 non-thinking: temp 0.7, top-p 0.8, top-k 20, min-p 0,
#        presence-penalty 1.5 for quantized models). Unknown families
#        get no sampling lines, so the server defaults apply.
#      - Pagefile is NOT used to size ctx. It only guards: if the
#        model file alone is larger than RAM + pagefile, generation
#        warns and still writes the file with the tier ctx.
# ---------------------------------------------------------------------
function Get-SamplingForModel($modelName) {
    # Inkling-2-Mini: model card recommends temp 1.0 with no truncation.
    if ($modelName -match "Inkling-2-Mini") {
        return @{ temp = "1.0"; "top-p" = "1.0"; "top-k" = "0"; "min-p" = "0.0" }
    }
    if ($modelName -match "Qwen3") {
        return @{ temp = "0.7"; "top-p" = "0.8"; "top-k" = "20"; "min-p" = "0"; "presence-penalty" = "1.5" }
    }
    return $null
}

function Get-FittedCtx($modelPath, $mmprojPath, $draftPath) {
    if (-not $exe -or -not (Test-Path $exe)) { return $null }
    $fitExe = Join-Path (Split-Path $exe -Parent) "llama-fit-params.exe"
    if (-not (Test-Path $fitExe)) { return $null }
    $reserveMiB = 2048   # headroom for compute buffers / fragmentation; fit-params only checks that weights + KV fit on paper
    if ($mmprojPath -and (Test-Path $mmprojPath)) {
        $reserveMiB += [int][Math]::Ceiling((Get-Item $mmprojPath).Length / 1MB)
    }
    # The drafter sits fully on the GPU (-ngld 99) and fit-params does not know about it.
    if ($draftPath -and (Test-Path $draftPath)) {
        $reserveMiB += [int][Math]::Ceiling((Get-Item $draftPath).Length / 1MB) + 256
    }
    $out = $null
    # PS 5.1: this script runs with $ErrorActionPreference = "Stop", and
    # a native program writing log lines to stderr aborts the call under
    # Stop (same trap as the --help probe in section 4). Run it under
    # Continue so stderr is captured instead of throwing, then restore.
    $prevEAP = $ErrorActionPreference
    $ErrorActionPreference = "Continue"
    try {
        $out = (& $fitExe -m $modelPath --cache-type-k q8_0 --cache-type-v q8_0 --fit-target $reserveMiB 2>&1 | Out-String)
    } catch { return $null } finally {
        $ErrorActionPreference = $prevEAP
    }
    if (-not $out) { return $null }
    if ($out -match "-c\s+(\d+)") {
        $n = [int]$Matches[1]
        # fit-params reports the largest ctx that fits on paper; for MoE
        # models with small per-token KV that can be far beyond what runs
        # well (observed: 72704 on a 16 GB card, generation stalled and
        # the WebUI dropped the connection). The measurement may only
        # lower the VRAM-tier ctx, never raise it.
        if ($n -gt $ctx) { $n = $ctx }
        if ($n -ge 4096) { return $n }
    }
    return $null
}

function Get-ModelsSignature {
    if (-not (Test-Path $MODELS_DIR)) { return "none" }
    $root = $MODELS_DIR.TrimEnd('\', '/')
    $items = @(Get-ChildItem $MODELS_DIR -Filter "*.gguf" -File -Recurse -ErrorAction SilentlyContinue |
        Sort-Object FullName |
        ForEach-Object { "{0}|{1}" -f $_.FullName.Substring($root.Length).TrimStart('\', '/').ToLower(), $_.Length })
    $sha = [System.Security.Cryptography.SHA256]::Create()
    $bytes = $sha.ComputeHash([System.Text.Encoding]::UTF8.GetBytes(($items -join "`n")))
    return ((($bytes | ForEach-Object { $_.ToString("x2") }) -join "").Substring(0, 16))
}

# Returns a reason string when presets.ini no longer matches models\, else $null.
#  - any model / mmproj path in the file does not exist  -> stale (always)
#  - file was auto-generated (has a models-signature line) and the set of
#    .gguf files in models\ changed (added / removed / replaced)  -> stale
#  A hand-written file without the signature line is only checked for missing paths.
function Get-EnvSignature {
    $tag = ""
    try { $tag = [string](Get-LocalReleaseTag $exe) } catch { }
    $s = "{0}|{1}|{2}|{3}|tune6|nmax={4}|minGain={5}" -f $gpuName, $vramGB, $backend, $tag, ($DSPARK_NMAX_CANDIDATES -join ","), $DSPARK_MIN_GAIN   # tune6 = DSpark auto-tune format + fitted-ctx cap; bump to force a one-time regeneration
    $sha = [System.Security.Cryptography.SHA256]::Create()
    $h = $sha.ComputeHash([System.Text.Encoding]::UTF8.GetBytes($s))
    return (($h[0..7] | ForEach-Object { $_.ToString("x2") }) -join "")
}

function Get-PresetsStaleReason {
    $presetsPath = Join-Path $PSScriptRoot "presets.ini"
    if (-not (Test-Path $presetsPath)) { return $null }
    $content = @(Get-Content $presetsPath -ErrorAction SilentlyContinue)
    $sig = $null
    $envSeen = $null
    $dsparkSeen = "off"
    foreach ($line in $content) {
        if ($line -match '^\s*(model|mmproj)\s*=\s*(.+?)\s*$') {
            $rel = $Matches[2]
            if ([System.IO.Path]::IsPathRooted($rel)) { $full = $rel } else { $full = Join-Path $PSScriptRoot $rel }
            if (-not (Test-Path -LiteralPath $full)) { return "file not found: $rel" }
        }
        elseif ($line -match '^;\s*models-signature:\s*(\w+)') { $sig = $Matches[1] }
        elseif ($line -match '^;\s*dspark:\s*(\w+)') { $dsparkSeen = $Matches[1] }
        elseif ($line -match '^;\s*env-signature:\s*(\w+)') { $envSeen = $Matches[1] }
    }
    if ($sig -and ($sig -ne (Get-ModelsSignature))) { return "models folder changed" }
    if ($sig -and -not $envSeen) { return "created by an older launcher; re-measuring for this machine" }
    if ($sig -and ($envSeen -ne (Get-EnvSignature))) { return "GPU, backend, llama.cpp build or launcher tuning format changed; re-measuring" }
    $dsparkNow = if ($script:DsparkActive) { "on" } else { "off" }
    if ($sig -and ($dsparkSeen -ne $dsparkNow)) { return "DSpark availability changed ($dsparkSeen -> $dsparkNow)" }
    return $null
}

function New-PresetSection($name, $comment, $modelRel, $mmprojRel, $ctxN, $draftFile, $nmax, $sampling) {
    $o = @()
    $o += ("[{0}]" -f $name)
    if ($comment) { $o += ("; {0}" -f $comment) }
    $o += ("model = {0}" -f $modelRel)
    if ($mmprojRel) { $o += ("mmproj = {0}" -f $mmprojRel) }
    $o += ("ctx-size = {0}" -f $ctxN)
    if ($draftFile) {
        # Explicit paths + flags: works whether or not this build auto-pairs sidecar drafters.
        $o += ("{0} = {1}" -f $script:DsparkCaps.Model, (Get-RelToRoot $draftFile.FullName))
        $o += ("{0} = draft-dspark" -f $script:DsparkCaps.Type)
        $o += ("{0} = {1}" -f $script:DsparkCaps.NMax, $nmax)
        $o += ("{0} = {1}" -f $script:DsparkCaps.Ngl, $DSPARK_DRAFT_NGL)
    }
    if ($sampling) {
        $o += ("temp = {0}" -f $sampling.temp)
        $o += ("top-p = {0}" -f $sampling["top-p"])
        $o += ("top-k = {0}" -f $sampling["top-k"])
        $o += ("min-p = {0}" -f $sampling["min-p"])
        if ($sampling.ContainsKey("presence-penalty")) { $o += ("presence-penalty = {0}" -f $sampling["presence-penalty"]) }
    }
    return $o
}

function New-PresetsFile {
    $presetsPath = Join-Path $PSScriptRoot "presets.ini"
    if (Test-Path $presetsPath) { return $false }
    if (-not (Test-Path $MODELS_DIR)) { return $false }
    $folders = Get-ChildItem $MODELS_DIR -Directory -ErrorAction SilentlyContinue | Where-Object {
        @(Get-ChildItem $_.FullName -Filter "*.gguf" -File -ErrorAction SilentlyContinue | Where-Object { $_.Name -notmatch "^mmproj" -and $_.Name -notmatch $DRAFT_PREFIX_RE }).Count -gt 0
    }
    if (-not $folders -or $folders.Count -eq 0) { return $false }
    $lines = @()
    $lines += "; Auto-generated by llama-oneclick.ps1 on $(Get-Date -Format 'yyyy-MM-dd HH:mm')"
    $lines += "; Hardware at generation time: $gpuName, VRAM $vramGB GB, RAM $ramGB GB, pagefile $pageGB GB, backend $backendLabel"
    $lines += "; ctx-size per model is a FIXED number measured by llama-fit-params for this GPU + model."
    $lines += "; Regenerated automatically (old file saved as presets.ini.bak) when a model/mmproj path here is missing"
    $lines += "; or the .gguf files in models\ change. To stop that, delete the models-signature line below."
    $lines += "; models-signature: $(Get-ModelsSignature)"
    $lines += "; env-signature: $(Get-EnvSignature)"
    $lines += "; dspark: $(if ($script:DsparkActive) { 'on' } else { 'off' })"
    $lines += ""
    $lines += "version = 1"
    $lines += ""
    $lines += "[*]"
    $lines += "ctx-size = 0"
    foreach ($folder in $folders) {
        $mainFiles = @(Get-ChildItem $folder.FullName -Filter "*.gguf" -File -ErrorAction SilentlyContinue | Where-Object { $_.Name -notmatch "^mmproj" -and $_.Name -notmatch $DRAFT_PREFIX_RE } | Sort-Object Length -Descending)
        $main = $mainFiles[0]
        $mmprojFile = @(Get-ChildItem $folder.FullName -Filter "mmproj*.gguf" -File -ErrorAction SilentlyContinue | Sort-Object Length -Descending | Select-Object -First 1)
        $mmprojPath = $null
        if ($mmprojFile) { $mmprojPath = $mmprojFile.FullName }
        $modelRel = ("./models/{0}/{1}" -f $folder.Name, $main.Name)
        $draftFile = $null
        if ($script:DsparkActive) { $draftFile = Find-DsparkDraft $main }
        $sampling = Get-SamplingForModel $main.Name
        if (-not $sampling) { $sampling = Get-SamplingForModel $folder.Name }
        $fitted = Get-FittedCtx $main.FullName $mmprojPath $null
        $modelCtx = $ctx
        if ($fitted) { $modelCtx = $fitted }
        $mode = "off"; $nmax = 0; $tuneSummary = $null; $ctxDraft = $modelCtx
        if ($draftFile) {
            $fittedDraft = Get-FittedCtx $main.FullName $mmprojPath $draftFile.FullName
            $ctxDraft = $ctx
            if ($fittedDraft) { $ctxDraft = $fittedDraft }
            $tune = Get-DsparkTune $main $mmprojPath $draftFile $modelCtx $ctxDraft $sampling
            $mode = $tune.Mode; $nmax = $tune.NMax; $tuneSummary = $tune.Summary
        }
        if ($main.Length -gt (($ramGB + $pageGB) * 1GB)) {
            Say ("  Warning: {0} ({1:N1} GB) is larger than RAM + pagefile; it may not load." -f $main.Name, ($main.Length / 1GB)) Yellow
        }
        $mmprojRel = $null
        if ($mmprojFile) { $mmprojRel = ("./models/{0}/{1}" -f $folder.Name, $mmprojFile.Name) }
        $how = if ($fitted) { "measured by llama-fit-params" } else { "VRAM-tier fallback" }
        $lines += ""
        if ($mode -eq "on") {
            $lines += (New-PresetSection $folder.Name $tuneSummary $modelRel $mmprojRel $ctxDraft $draftFile $nmax $sampling)
            Say ("  presets.ini: [{0}] ctx-size = {1} ({2}) + DSpark n-max {3}" -f $folder.Name, $ctxDraft, $how, $nmax) Green
        } else {
            $lines += (New-PresetSection $folder.Name $tuneSummary $modelRel $mmprojRel $modelCtx $null 0 $sampling)
            Say ("  presets.ini: [{0}] ctx-size = {1} ({2})" -f $folder.Name, $modelCtx, $how) Green
            if ($mode -eq "variant") {
                $lines += ""
                $vName = $folder.Name + "-dspark"
                $lines += (New-PresetSection $vName "Same model with DSpark: faster for code / structured output, slower for long free-form writing. Pick it in the model list when you need it." $modelRel $mmprojRel $ctxDraft $draftFile $nmax $sampling)
                Say ("  presets.ini: [{0}] ctx-size = {1} + DSpark n-max {2} (extra entry for code / structured output)" -f $vName, $ctxDraft, $nmax) Green
            }
        }
    }
    $lines | Set-Content -Path $presetsPath -Encoding ASCII
    return $true
}

# ---------------------------------------------------------------------
# 7. presets.ini (optional)
#    Precedence in llama-server: CLI args > per-model section > [*] global section.
#    Anything passed on the CLI therefore overrides presets.ini, so this launcher
#    does NOT pass ctx-size (>=16 GB VRAM) or sampling params on the CLI.
#    Put those in presets.ini instead.
# ---------------------------------------------------------------------
$presets    = Join-Path $PSScriptRoot "presets.ini"
# If models were added / removed / replaced (or a path in the file no longer
# exists), move the old file to presets.ini.bak and regenerate it below.
$staleReason = Get-PresetsStaleReason
if ($staleReason) {
    Say ""
    Say "  presets.ini is out of date ($staleReason); regenerating. Old file saved as presets.ini.bak" Yellow
    Move-Item -LiteralPath $presets -Destination "$presets.bak" -Force
}
# Generate once when missing (first install / after an update / after
# the user deletes it). An existing file is never touched, and a normal
# launch never rewrites it.
if (-not (Test-Path $presets)) {
    if (New-PresetsFile) {
        Say ""
        Say "  presets.ini auto-generated (fixed ctx-size, measured for this GPU + model)" Green
    }
}
$usePresets = (Test-Path $presets) -and (Has "--models-preset")

if ($usePresets) {
    Say ""
    Say "  presets.ini loaded (per-model ctx-size / sampling live here)" Green
    Say "  Note: [Section] names must equal the model names shown in 'Available models' in the log." DarkGray
    Say "  Check the log for 'Loaded N custom model presets'; N=0 means no section name matched." DarkGray
} elseif (Test-Path $presets) {
    Say ""
    Say "  presets.ini detected, but this version does not support --models-preset; ignored." Yellow
}


# ---------------------------------------------------------------------
# 8. Assemble launch arguments
# ---------------------------------------------------------------------
$srvArgs = @(
    "--models-dir", $MODELS_DIR
    "--host", "127.0.0.1"
    "--port", "$PORT"
    "-t", "$threads"
)
if (Has "--ctx-shift") { $srvArgs += "--ctx-shift" }

if ($usePresets) { $srvArgs += @("--models-preset", $presets) }

# ctx-size: only forced from the CLI when needed (YaRN, or <16 GB VRAM / <16 GB RAM safety cap).
# Otherwise presets.ini decides; with ctx-size = 0 (native) llama.cpp's --fit shrinks it to fit VRAM.
$cliCtx = $yarnOn -or ($vramGB -lt 16) -or ($ramGB -lt 16)
if ($cliCtx) { $srvArgs += @("-c", "$ctx") }
if ($yarnOn) {
    $srvArgs += @("--rope-scaling", "yarn", "--rope-scale", "$yarnScale")
    if (Has "--yarn-orig-ctx") { $srvArgs += @("--yarn-orig-ctx", "$YARN_ORIG_CTX") }
    Say "  Context    : $ctx tokens (YaRN extrapolated)" Green
} elseif ($cliCtx) {
    Say "  Context    : $ctx tokens (from launcher)" Green
} else {
    Say "  Context    : decided by presets.ini / --fit (see 'fit' lines in the log)" Green
}

if (Has "--models-max") { $srvArgs += @("--models-max", "$maxModels") }

# Single-user setup: one slot; larger physical batch speeds up prompt processing (uses a bit more VRAM)
if (Has "--parallel")     { $srvArgs += @("-np", "1") }
if ($vendor -ne "cpu") {
    if (Has "--ubatch-size") { $srvArgs += @("-ub", "1024") }
    if (Has "--batch-size")  { $srvArgs += @("-b", "2048") }
}

# * Generation limit: llama-server defaults to --predict -1 (unlimited).
#   Once the model starts repeating it will fill the entire context and hang at 0 remaining.
#   We therefore impose a hard ceiling.
#   Note that the max-tokens setting in the web UI overrides this; set both.
if     (Has "--predict")   { $srvArgs += @("-n", "$MAX_PREDICT") }
elseif (Has "--n-predict") { $srvArgs += @("--n-predict", "$MAX_PREDICT") }

# Flash Attention (also required for V-cache quantization to take effect)
if     ($faMode -eq "value") { $srvArgs += @("-fa", "on") }
elseif ($faMode -eq "flag")  { $srvArgs += "-fa" }

# KV quantization
if ($kvq -and (Has "--cache-type-k")) {
    $srvArgs += @("--cache-type-k", "q8_0")
    if ($kvqV) { $srvArgs += @("--cache-type-v", "q8_0") }
}
Say "  KV cache   : $(if ($kvq) { if ($kvqV) { 'K+V q8_0 quantized' } else { 'K only q8_0 (no FA, V stays f16)' } } else { 'f16 full precision' })" Green

if (Has "--jinja") { $srvArgs += "--jinja" }          # Correctly apply the model's built-in chat template + tool calling

# Thinking-mode switch. Different llama.cpp versions implement it differently; probe in priority order:
#   1) --reasoning-budget 0   most direct (newer versions)
#   2) --chat-template-kwargs via template variable enable_thinking
# If neither is available the only way is to append /no_think in the chat itself.
if ($THINKING -eq "off") {
    if (Has "--reasoning-budget") {
        $srvArgs += @("--reasoning-budget", "0")
    } elseif (Has "--chat-template-kwargs") {
        $srvArgs += @("--chat-template-kwargs", '{"enable_thinking":false}')
    } else {
        Say "  This version cannot disable thinking from the server side; append /no_think to your prompts" Yellow
    }
} elseif ($THINKING -eq "on") {
    if (Has "--reasoning-budget") { $srvArgs += @("--reasoning-budget", "-1") }
    # Put thinking content into a separate field so the web UI can collapse it
    if (Has "--reasoning-format") { $srvArgs += @("--reasoning-format", "auto") }
}

# Sampling (temp / top-p / top-k / min-p / presence-penalty) is intentionally NOT passed here:
# CLI args would override per-model values in presets.ini. Set them per model there.
# Qwen3 reference: thinking on  -> temp 0.6, top-p 0.95, presence 0.5
#                  thinking off -> temp 0.7, top-p 0.8,  presence 1.0   (top-k 20, min-p 0)

# VRAM allocation: prefer --fit auto-calculation; fall back to full offload if the version lacks it
if (Has "--fit-target") {
    $srvArgs += @("--fit-target", $(if ($vramGB -ge 16) { "2048" } else { "1024" }))
} elseif ($vendor -ne "cpu") {
    $srvArgs += @("-ngl", "99")
    Say "  VRAM alloc : this version has no --fit, fell back to -ngl 99 (full offload)" Yellow
}

if ($vendor -eq "cpu" -and (Has "--no-warmup")) { $srvArgs += "--no-warmup" }

Say ""
Say "  Launch command:" DarkGray
Say "  $exe $($srvArgs -join ' ')" DarkGray
Say ""
Say "  Starting... Browser will open automatically at http://127.0.0.1:$PORT" Cyan
Say "  You can switch models any time from the drop-down in the top-left of the web UI; no restart needed." Cyan
Say "  Tip: also set max tokens to $MAX_PREDICT in the web UI settings (top-right); do not leave it at -1." Yellow
Say "  Closing this black window stops the server." DarkGray
Say ""

# Probe the TCP port directly instead of /health -
# in router mode /health returns 503 while no model is loaded,
# which makes Invoke-WebRequest throw and the browser never opens.
Start-Job -ScriptBlock {
    param($p)
    for ($i = 0; $i -lt 90; $i++) {
        Start-Sleep -Seconds 1
        try {
            $c = New-Object Net.Sockets.TcpClient
            $c.Connect("127.0.0.1", $p)
            $c.Close()
            Start-Process "http://127.0.0.1:$p"
            break
        } catch { }
    }
} -ArgumentList $PORT | Out-Null

# -----------------------------------------------------------------
# Minimize this console window so only the browser is visible
# -----------------------------------------------------------------
Add-Type @"
using System;
using System.Runtime.InteropServices;
public class Win32 {
    [DllImport("user32.dll")]
    [return: MarshalAs(UnmanagedType.Bool)]
    public static extern bool ShowWindow(IntPtr hWnd, int nCmdShow);
    [DllImport("kernel32.dll")]
    public static extern IntPtr GetConsoleWindow();
}
"@
$consolePtr = [Win32]::GetConsoleWindow()
if ($consolePtr -ne [IntPtr]::Zero) {
    [Win32]::ShowWindow($consolePtr, 6)   # 6 = SW_MINIMIZE
}

& $exe @srvArgs
