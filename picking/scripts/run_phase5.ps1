# Phase 5: 50 bins per setup on unseen seed 2, then one summary table.
# Run from the picking folder with the venv active. Takes about 3 hours in total.
#   .\scripts\run_phase5.ps1            (all 5 setups)
#   .\scripts\run_phase5.ps1 -Bins 10   (quick check)
param([int]$Bins = 50, [int]$Seed = 2)
$W = "..\detection\runs\bin_picking\v2\weights\best.pt"
$Out = "results_phase5"
$runs = @(
  @("--detector", "gt",   "--planner", "heuristic"),
  @("--detector", "gt",   "--planner", "pose"),
  @("--detector", "gt",   "--planner", "pose_gt"),
  @("--detector", "yolo", "--planner", "heuristic", "--weights", $W),
  @("--detector", "yolo", "--planner", "pose",      "--weights", $W)
)
foreach ($r in $runs) {
  Write-Host "=== $($r -join ' ') ===" -ForegroundColor Cyan
  python scripts/06_pick_bin.py @r --episodes $Bins --seed $Seed --out $Out
}
python scripts/09_eval_summary.py (Get-ChildItem "$Out\*_seed$Seed" -Directory | ForEach-Object { $_.FullName })
