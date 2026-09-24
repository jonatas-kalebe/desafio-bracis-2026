> **HISTÓRICO (22/09/2026) — superado.** Fase neural, dados oficiais v1 e lacrado ainda tratado como reservado. Os números abaixo não valem para a versão atual; ver README.md (23/09/2026) e dados_bracis/PROVENIENCIA.md.

# Resultado do refino rumo a 1,1

## Resultado promovido

- Pipeline promovida: regras + Laya + indice canonico + fusao ancorada.
- Score nos 13 documentos de ajuste: **1,0837** (antes: **1,0686**).
- Nivel 1: **1,1000**; nivel 2: **1,0756**.
- Macro-F1: nivel 1 **1,0000**; nivel 2 **0,9794**.
- Erro grave (`tau`): **0** nos dois niveis.
- A metade BRACIS lacrada nao foi aberta.

O ganho veio da calibracao da predicao integral em 0,98 para rotas
estruturais verificadas. A calibracao foi sustentada por 1.680/1.680 decisoes
corretas em 560 documentos sinteticos externos, agrupados em 170 processos de
origem. Na auditoria reservada, foram 156/156 decisoes corretas em 52
documentos, com score **1,09996** apos calibracao.

## Detector de borda

O especialista misto elevou o recall de spans humanos externos de 14/98 para
89/98 sozinho (90/98 na uniao). Nos desafios de OCR e truncamento, preservou
recall macro alto e nao gerou candidatos nos negativos da avaliacao exportada.
Integrado pela fusao ancorada, nao alterou a nota BRACIS de ajuste nem causou
regressao. Por isso permanece experimental: tem ganho de borda demonstrado,
mas ainda nao ganho final de classe/ID.

## Por que o total ainda nao e 1,1

Restam dois erros no nivel 2:

1. `TST-AgARR-25823-78.2015.5.24.0091`: o ouro aponta para um registro cujo
   processo proprio e outro; o numero citado pertence como autos proprios a
   outro registro da base. Criar uma excecao para o ID do ouro seria memorizar.
2. `reiterados precedentes do Superior Tribunal de Justica`: o mesmo trecho e
   anotado como `incompleta` em um documento e deixado sem anotacao em outro.
   O texto, isoladamente, nao oferece uma regra consistente que separe os dois.

Com confianca uniforme de 0,98, o teto observado sem decorar esses casos e
aproximadamente **1,0838**. O 1,1 total exige F1 perfeito e calibracao quase
perfeita; neste ajuste, isso significaria codificar as duas inconsistencias.

## Verificacoes

- 114 testes passaram antes da ultima consolidacao; tres testes especificos de
  calibracao foram adicionados depois.
- Metricas finais: `bracis/medidas/pipeline_calibrada_ajuste_20260922.json`.
- Auditoria calibrada: `bracis/medidas/piloto_auditoria_calibrada_20260922.json`.
- Diagnostico dos dois erros: `bracis/medidas/diagnostico_pipeline_ajuste_20260922.json`.
