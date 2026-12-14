$ErrorActionPreference = 'Stop'
$root = Split-Path $PSScriptRoot -Parent
$lock = Get-Content -Raw (Join-Path $root reference.json) | ConvertFrom-Json
$ref = Join-Path $root 'reference/DNA-PPG'
if (!(Test-Path $ref)) {
    git clone --no-checkout $lock.url $ref
    if ($LASTEXITCODE) { throw 'Clone failed' }
    git -C $ref checkout --detach $lock.revision
    if ($LASTEXITCODE) { throw 'Checkout failed' }
}
if ((git -C $ref rev-parse HEAD) -ne $lock.revision) { throw 'Unexpected upstream version' }
$source = Join-Path $ref 'ckpt/dna_ppg.pt'
if ((Get-FileHash $source).Hash -ne $lock.sha256) { throw 'Hash mismatch' }
$dest = Join-Path $root 'checkpoints/dna_ppg.pt'
New-Item -ItemType Directory -Force (Split-Path $dest) | Out-Null
if (!(Test-Path $dest)) { Copy-Item -LiteralPath $source -Destination $dest }
if ((Get-FileHash $dest).Hash -ne $lock.sha256) { throw 'Existing checkpoint differs' }
