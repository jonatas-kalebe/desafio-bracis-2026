> **HISTÓRICO (22/09/2026) — superado.** Fase neural, dados oficiais v1 e lacrado ainda tratado como reservado. Os números abaixo não valem para a versão atual; ver README.md (23/09/2026) e dados_bracis/PROVENIENCIA.md.

# Experimento de fusao da Platinum (22/09/2026)

## Resultado reproduzido

O benchmark `scratch_executar_pipeline_bracis.py` usa apenas a metade `ajuste`
da particao por documento. A metrica e `bracis/kaggle_metric.py`.

| Politica | Score no ajuste | Interpretacao |
| --- | ---: | --- |
| V1 conservador + regras + Laya, fusao legada | 0,7903 | Fragmentos neurais deslocam trechos completos. |
| Regras + Laya + indice | 1,0629 | Referencia operacional. |
| V1 conservador + regras + Laya, fusao ancorada | 1,0629 | Mesmas 97 predicoes da referencia. |

O score pode exceder 1 por causa do bonus de calibracao. Em 96 citacoes de
ouro, as regras geram 97 propostas; cada uma das 96 citacoes tem ao menos
uma proposta com IoU >= 0,5. A unica divergencia de classe/ID remanescente
e `TST-AgARR-25823-78.2015.5.24.\n0091`. Seu numero normalizado nao consta
entre os numeros indexados do cabecalho do documento apontado pelo ouro.
Esse numero aparece no corpo do documento, numa citacao a `TST-AIRR`; portanto,
aparar pontuacao ou treinar um normalizador nao demonstra uma solucao para o
vinculo canonico. Nao se deve criar uma excecao a partir do ID do gabarito.
A proposta excedente e uma mencao generica a precedentes em `gen_n2_006`;
remove-la por documento seria ajuste ao gabarito, nao melhoria demonstrada.

Na politica ancorada, propostas que se sobrepoem sao agrupadas por intervalos.
Se um grupo contem uma proposta das regras, a sua borda e mantida. Se o grupo
so contem propostas neurais, a novidade so passa a verificacao posterior
quando ja possui um ID canonico confirmado. Neste conjunto, 153 propostas
neurais foram ancoradas em grupos com regras; outras 64 nao tinham prova
canonica; nenhuma proposta neural nova foi aceita. A politica preserva o
modelo no experimento, mas ele nao trouxe ganho medido aqui.
Com os modelos carregados, as 13 inferencias levaram 2,09 s sem V1 e 2,26 s
com V1 ancorado; carregar o V1 acrescentou 15,7 s nesta execucao.

## Por que nao chega a 1,1

Contrafactuais sobre as predicoes da referencia, usando o gabarito apenas
para medir o teto (nenhuma destas edicoes entra na pipeline):

| Cenario | Score |
| --- | ---: |
| Atual | 1,062876 |
| Remover somente a proposta extra | 1,073327 |
| Atribuir somente o ID de ouro ao TST | 1,073811 |
| As duas correcoes de oraculo | 1,084272 |
| As duas correcoes e confianca 1 em todos os acertos | 1,100000 |

O ultimo passo e apenas bonus de Brier: uma probabilidade calibrada nao deve
virar 1 com base em 13 documentos. Os dois erros de F1 tambem exigem cuidado.
A proposta extra (`reiterados precedentes do Superior Tribunal de Justica`)
aparece como citacao `incompleta` no ouro de `gen_n1_013`, mas como trecho nao
anotado em `gen_n2_006`. O Laya responde `INCOMPLETA` para ambos. Uma regra
para apagar a segunda ocorrencia decoraria o gabarito.

No caso TST, o ouro aponta para `id_canonico=2813052232`, cujo processo
proprio e `TST-Ag-ARR-10132-34.2015.5.03.0018`. O numero citado
`25823-78.2015.5.24.0091` aparece ali como precedente `TST-AIRR`; o
documento `1974934139` traz esse numero como processo proprio. A busca por
CNJ no corpo devolve tres documentos, logo ampliar o indice para o texto
inteiro nao escolhe o ID esperado de forma segura. E necessaria uma
investigacao da politica de rotulagem ou uma regra independente para ligar
uma citacao ao registro canonico correto.

## Limite da evidencia

Este numero nao e estimativa cega de generalizacao. As regras foram
desenvolvidas com conhecimento do goldenset BRACIS, como indicam comentarios
em `bracis/solucao/extrair.py`. O ajuste ja foi consultado repetidamente.
Tambem ha selecao de checkpoints por metricas BRACIS de ajuste em
`gliner_paranoico/experimento_v3.py`. Nao abrir a metade `lacrado` para ajustar
esta fusao, nem reivindicar que ela constitui teste inteiramente independente
das regras antigas.

## Proximo experimento com valor de pesquisa

1. Construir conjunto novo, anotado por humanos e agrupado por documento,
   separado por fonte, gerador e familia de formato. Incluir OCR severo,
   quebra de layout, citacoes adjacentes, referencias genericas e distratores.
2. Fixar a versao das regras, da base e desta fusao antes de pontuar. Registrar
   score oficial, F1 por classe/nivel, tau, falsos positivos por documento,
   cobertura de candidatos, latencia e memoria de pico.
3. Fazer ablacoes `regras+Laya`, `V1+regras+Laya` legado e ancorado nos mesmos
   documentos. Estimar ganho pareado e intervalo por reamostragem de documentos.
4. Treinar outro detector somente se houver citacoes reais sem proposta das
   regras no conjunto novo. Medir ganho marginal apos a fusao, nao apenas
   recall interno de candidatos.
5. Investigar falhas de vinculo canonico separadamente da deteccao. O caso
   TST acima e um exemplo de por que uma pontuacao alta de spans nao resolve
   todos os IDs.

Reproducao local (na raiz do projeto):

```powershell
.\.venv\Scripts\python.exe scratch_executar_pipeline_bracis.py --saida bracis\medidas\fusao_platinum_ajuste_20260922.json
```

O script so avalia documentos da parte `ajuste`. `--todos` inclui os quatro
modos legados. Nenhum dos comandos treina modelos.
