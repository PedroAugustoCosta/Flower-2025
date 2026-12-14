# ============================================================
# CONFIGURAÇÕES GERAIS DA BATERIA DE EXPERIMENTOS
# ============================================================
$numRodagens           = 1      # Quantidade de vezes que tudo será repetido (N)
$numRounds             = 2      # Rodadas federadas por execução
$localEpochs           = 1      # Épocas locais nos clientes
$numSupernodes         = 10     # Total de clientes virtuais na federação
$maxWorkersSimultaneos = 2      # Máximo de ClientAppActors rodando ao mesmo tempo no Ray
$gpuPorCliente         = 0.0    # Use 0.0 para CPU; se PyTorch estiver com CUDA, ex: 0.5 (2 por vez)
$pararEmErro           = $true  # $true = para no 1º erro | $false = registra e continua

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

$totalExecucoes = $numRodagens * $estrategias.Count * $distribuicoes.Count
$contador = 0
$falhas = @()

# ============================================================
# LOOPS ANINHADOS: RODAGEM -> ESTRATÉGIA -> DISTRIBUIÇÃO
# ============================================================
for ($rodagem = 1; $rodagem -le $numRodagens; $rodagem++) {
    foreach ($alg in $estrategias) {
        # Reinicia o SuperLink entre estratégias para liberar memória virtual do Ray
        Get-NetTCPConnection -LocalPort 39091 -ErrorAction SilentlyContinue | ForEach-Object {
            Stop-Process -Id $_.OwningProcess -Force -ErrorAction SilentlyContinue
        }
        Start-Sleep -Seconds 2

        foreach ($dist in $distribuicoes) {
            $contador++

            Write-Host "`n============================================================" -ForegroundColor Cyan
            Write-Host "[$contador/$totalExecucoes] Rodagem: $rodagem/$numRodagens | Estrategia: $alg | Distribuicao: $dist" -ForegroundColor Cyan
            Write-Host "============================================================" -ForegroundColor Cyan

            # Configura 10 SuperNodes limitando a concorrência a $maxWorkersSimultaneos workers
            flwr federation simulation-config @none/default local `
                --num-supernodes $numSupernodes `
                --init-args-num-cpus $maxWorkersSimultaneos `
                --client-resources-num-cpus 1 `
                --client-resources-num-gpus $gpuPorCliente

            $runConfig = "num-server-rounds=$numRounds local-epochs=$localEpochs algoritmo='$alg' distribuicao='$dist' execucao=$rodagem"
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