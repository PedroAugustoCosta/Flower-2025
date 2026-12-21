# ============================================================
# CONFIGURAÇÕES GERAIS DA BATERIA DE EXPERIMENTOS
# ============================================================
$numRodagens           = 1          # Quantidade de vezes que tudo será repetido (N)
$numRounds             = 3          # Rodadas federadas por execução
$localEpochs           = 1          # Épocas locais nos clientes
$numSupernodes         = 10         # Total de clientes virtuais na federação
$maxWorkersSimultaneos = 2          # Máximo de ClientAppActors rodando ao mesmo tempo no Ray
$gpuPorCliente         = 0.5        # 0.0 = CPU | 0.5 = 2 clientes/vez na RTX 5060 | 0.25 = 4/vez
$pararEmErro           = $true      # $true = para no 1º erro | $false = registra e continua
$modoCaptura           = "cpu_gpu"  # opções: "ram", "cpu", "gpu", "ram_gpu", "cpu_gpu", "ram_leve", "cpu_leve", "tudo_leve", "off"

$estrategias = @(
    "FedAvg",
    "AlgoritmoFedADAP",
    "AlgoritmoFedDynamic"
)

$distribuicoes = @(
    "iid",
    "dirichlet_fixo",
    "feddynamic",
    "adap_case1",
    "adap_case2",
    "adap_non_iid"
)

$numGpusRay     = if ($gpuPorCliente -gt 0) { 1 } else { 0 }
$totalExecucoes = $numRodagens * $estrategias.Count * $distribuicoes.Count
$contador       = 0
$falhas         = @()

# ============================================================
# LOOPS ANINHADOS: RODAGEM -> ESTRATÉGIA -> DISTRIBUIÇÃO
# ============================================================
for ($rodagem = 1; $rodagem -le $numRodagens; $rodagem++) {
    foreach ($alg in $estrategias) {
        # Reinicia o SuperLink entre estratégias para liberar RAM e VRAM do Ray
        Get-NetTCPConnection -LocalPort 39091 -ErrorAction SilentlyContinue | ForEach-Object {
            Stop-Process -Id $_.OwningProcess -Force -ErrorAction SilentlyContinue
        }
        Start-Sleep -Seconds 2

        foreach ($dist in $distribuicoes) {
            $contador++

            Write-Host "`n============================================================" -ForegroundColor Cyan
            Write-Host "[$contador/$totalExecucoes] Rodagem: $rodagem/$numRodagens | Estrategia: $alg | Distribuicao: $dist | Modo: $modoCaptura | GPU/cli: $gpuPorCliente" -ForegroundColor Cyan
            Write-Host "============================================================" -ForegroundColor Cyan

            # Garante que o SuperLink subiu e aplicou 10 SuperNodes + limite de workers/GPU
            $configOk = $false
            for ($tentativa = 1; $tentativa -le 3; $tentativa++) {
                flwr federation simulation-config @none/default local `
                    --num-supernodes $numSupernodes `
                    --init-args-num-cpus $maxWorkersSimultaneos `
                    --init-args-num-gpus $numGpusRay `
                    --client-resources-num-cpus 1 `
                    --client-resources-num-gpus $gpuPorCliente

                if ($LASTEXITCODE -eq 0) {
                    $configOk = $true
                    break
                }
                Write-Host "SuperLink ainda iniciando (tentativa $tentativa/3). Aguardando 5s..." -ForegroundColor Yellow
                Start-Sleep -Seconds 5
            }

            if (-not $configOk) {
                Write-Host "FALHA ao configurar simulacao no SuperLink. Verifique $env:USERPROFILE\.flwr\local-superlink\superlink.log" -ForegroundColor Red
                exit 1
            }

            $runConfig = "num-server-rounds=$numRounds local-epochs=$localEpochs algoritmo='$alg' distribuicao='$dist' execucao=$rodagem modo-captura='$modoCaptura'"
            flwr run . --stream --run-config $runConfig

            if ($LASTEXITCODE -ne 0) {
                $msgErro = "Rodagem $rodagem | $alg | $dist (ExitCode: $LASTEXITCODE)"
                Write-Host "FALHA em: $msgErro" -ForegroundColor Red
                $falhas += $msgErro

                if ($pararEmErro) {
                    Write-Host "Abortando sequencia (pararEmErro = true)." -ForegroundColor Red
                    exit $LASTEXITCODE
                }
            }

            Start-Sleep -Seconds 3
        }
    }
}

Write-Host "`n============================================================" -ForegroundColor Green
Write-Host "BATERIA FINALIZADA ($contador/$totalExecucoes execucoes)" -ForegroundColor Green
if ($falhas.Count -gt 0) {
    Write-Host "Execucoes com falha:" -ForegroundColor Yellow
    $falhas | ForEach-Object { Write-Host " - $_" -ForegroundColor Yellow }
} else {
    Write-Host "Todas as execucoes concluiram sem erros." -ForegroundColor Green
}
Write-Host "============================================================" -ForegroundColor Green
