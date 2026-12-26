$ErrorActionPreference = "Stop"
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8
$env:PYTHONUTF8 = "1"

$Root = "G:\我的云端硬盘\BCN\bayesian-causal-network"
$PyBcn = "C:\bcn_envs\lges\Scripts\python.exe"
$PyXlsx = "C:\PL\anaconda3\python.exe"
$LogDir = Join-Path $Root "run_logs"
New-Item -ItemType Directory -Force -Path $LogDir | Out-Null
$LogFile = Join-Path $LogDir "bcn_v2_formal.log"

Set-Location $Root

function Run-Step($Title, $Exe, $ArgList) {
    $ts = Get-Date -Format "yyyy-MM-dd HH:mm:ss"
    "`n[$ts] === $Title ===" | Tee-Object -FilePath $LogFile -Append
    & $Exe @ArgList 2>&1 | Tee-Object -FilePath $LogFile -Append
    if ($LASTEXITCODE -ne 0) {
        $tsErr = Get-Date -Format "yyyy-MM-dd HH:mm:ss"
        "[$tsErr] FAILED: $Title (exit=$LASTEXITCODE)" | Tee-Object -FilePath $LogFile -Append
        exit $LASTEXITCODE
    }
    $tsOk = Get-Date -Format "yyyy-MM-dd HH:mm:ss"
    "[$tsOk] DONE: $Title" | Tee-Object -FilePath $LogFile -Append
}

# Remove stale v1 ablation directories (keeps results/baselines/ 100% untouched)
foreach ($d in @("results\ablation\ecoli70", "results\ablation\light_tunnel")) {
    $full = Join-Path $Root $d
    if (Test-Path $full) {
        Remove-Item -Recurse -Force $full
    }
}

Run-Step "1/6 BCN v2 Formal 5-Seed Structure Recovery (LightTunnel, ECOLI70, CauScale-NL 1..5)" `
    $PyBcn @("-u", "experiments\run_bcn.py", "light_tunnel,ecoli70,causcale_nl_1,causcale_nl_2,causcale_nl_3,causcale_nl_4,causcale_nl_5", "5", "--timeout", "3600")

Run-Step "2/6 BCN v2 Probability & Intervention (LightTunnel + ECOLI70, 5 seeds)" `
    $PyBcn @("-u", "experiments\run_probability_bcn.py", "--datasets", "light_tunnel,ecoli70", "--repeats", "5", "--force")

Run-Step "3/6 BCN v2 Ablation Study on ECOLI70 (8 variants x 5 seeds)" `
    $PyBcn @("-u", "experiments\run_ablation.py", "ecoli70", "5", "--timeout", "3600")

Run-Step "4/6 BCN v2 Ablation Study on LightTunnel (8 variants x 5 seeds)" `
    $PyBcn @("-u", "experiments\run_ablation.py", "light_tunnel", "5", "--timeout", "3600")

Run-Step "5/6 BCN v2 Hyperparameter Sensitivity on Independent ECOLI70 seed=2 (3 seeds)" `
    $PyBcn @("-u", "experiments\run_sensitivity.py")

Run-Step "6/6 Rebuild results/实验结果表.xlsx" `
    $PyXlsx @("-u", "scripts\make_results_xlsx.py")

$tsEnd = Get-Date -Format "yyyy-MM-dd HH:mm:ss"
"`n[$tsEnd] ALL BCN v2 FORMAL EXPERIMENTS COMPLETED SUCCESSFULLY." | Tee-Object -FilePath $LogFile -Append
