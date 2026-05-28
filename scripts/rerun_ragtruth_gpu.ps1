param(
    [string]$Config = 'configs/law_panel/qwen2_0p5b_instruct.yaml',
    [string]$SourceOutput = 'outputs/clean_run_bs4',
    [string]$EvidenceOutput = 'outputs/evidence_readout_bs4',
    [string]$OutputDir = 'outputs/prefill_rerun_qwen2_0p5b_ragtruth',
    [int]$MaxSamples = 300,
    [ValidateSet('single','committee')]
    [string]$JudgeMode = 'single'
)

$ErrorActionPreference = 'Stop'
Set-Location (Join-Path $PSScriptRoot '..')

$env:HF_HUB_OFFLINE = '1'
$env:HF_DATASETS_OFFLINE = '1'
$env:CUDA_VISIBLE_DEVICES = '0'

python scripts\test_prefill_rerun_gate.py `
  --config $Config `
  --source-output $SourceOutput `
  --evidence-output $EvidenceOutput `
  --output-dir $OutputDir `
  --mode ragtruth_freeform `
  --ragtruth-max-samples $MaxSamples `
  --judge-mode $JudgeMode
