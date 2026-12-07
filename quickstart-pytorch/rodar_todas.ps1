# Encerra qualquer SuperLink antigo que tenha ficado preso na porta 39091
Get-NetTCPConnection -LocalPort 39091 -ErrorAction SilentlyContinue | ForEach-Object {
    Stop-Process -Id $_.OwningProcess -Force -ErrorAction SilentlyContinue
}
Start-Sleep -Seconds 2

$distribuicoes = @(
    "iid",
    "dirichlet_fixo",
    "feddynamic",
    "adap_case1",
    "adap_case2",
    "adap_non_iid"
)

foreach ($dist in $distribuicoes) {
    Write-Host "`n==========================================" -ForegroundColor Cyan
    Write-Host "Iniciando distribuicao: $dist" -ForegroundColor Cyan
    Write-Host "==========================================" -ForegroundColor Cyan

    # Garante 10 SuperNodes antes de CADA execucao (mesmo se o SuperLink reiniciar)
    flwr federation simulation-config @none/default local --num-supernodes 10

    flwr run . --stream --run-config "num-server-rounds=2 local-epochs=1 distribuicao='$dist'"

    if ($LASTEXITCODE -ne 0) {
        Write-Host "Falha em $dist (ExitCode: $LASTEXITCODE). Abortando sequencia." -ForegroundColor Red
        break
    }

    # Pausa curta para o Ray/SuperLink liberar memoria entre distribuicoes
    Start-Sleep -Seconds 3
}