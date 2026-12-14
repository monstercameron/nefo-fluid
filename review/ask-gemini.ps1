# Run this from a terminal INSIDE Antigravity (it provides the language-server address and CSRF token).
# Sends two separate prompts to Gemini 4 Neon (High) and saves the replies next to this script.

$here = Split-Path -Parent $MyInvocation.MyCommand.Path
$agentapi = Join-Path $env:LOCALAPPDATA 'Programs\antigravity\resources\bin\language_server.exe'
$model = 'gemini-4-neon-high'

$opinionPrompt = @"
You are a second opinion on a research problem. Do not write or edit any files; answer in text only.

$(Get-Content -Raw (Join-Path $here 'problem.md'))

Questions:
1. Is the particle incremental-potential formulation a sound target for a NeDO-style learned optimizer? What would you change in the energy (kernel, one-sided density term, walls, viscosity, surface tension)?
2. How serious is the low-frequency / global pressure problem for a 1-hop learned optimizer with 5-20 iterations, and what is the best fix: multiscale pooling, a learned smoother inside multigrid, more message-passing depth, or something else?
3. What failure modes should we expect in self-supervised training on this energy (degenerate solutions, particle clumping, tensile instability, step-size collapse), and how to guard against them?
4. Which baselines and metrics make the comparison fair and convincing?
5. Anything we are missing, including relevant prior work.
Be concrete and critical. Keep it under 900 words.
"@

$reviewPrompt = Get-Content -Raw (Join-Path $here 'code-review-prompt.md')

Write-Host 'Call 1: opinions on the problem...'
& $agentapi agentapi new-conversation "--model=$model" '--title=NeFO fluid: opinions on the problem' $opinionPrompt |
    Out-File -Encoding utf8 (Join-Path $here 'gemini-opinion.json')

Write-Host 'Call 2: review of models and training...'
& $agentapi agentapi new-conversation "--model=$model" '--title=NeFO fluid: code and training review' $reviewPrompt |
    Out-File -Encoding utf8 (Join-Path $here 'gemini-review.json')

Write-Host "Done. Replies saved in $here (gemini-opinion.json, gemini-review.json)."
