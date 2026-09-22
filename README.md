# Desafio BRACIS 2026 — detecção e verificação de citações jurídicas

Solução para o Desafio 1 do BRACIS/JusBrasil 2026. O sistema recebe um
acórdão e uma base canônica congelada com 1.016 registros. Para cada citação,
precisa:

1. localizar o trecho exato no documento;
2. classificá-lo como `real`, `inventada` ou `incompleta`;
3. quando for `real`, devolver o `id_canonico` correto;
4. atribuir uma confiança à decisão final.

A métrica combina macro-F1 por classe, casamento de spans por IoU ≥ 0,5,
penalidade para o erro grave `inventada → real` e bônus de calibração por
Brier score. Por isso, detectar o texto não basta: borda, classe, vínculo
canônico e confiança precisam estar corretos ao mesmo tempo.

## Resultado atual

Última rodada consolidada em 22/09/2026:

| Avaliação | Resultado | Observação |
| --- | ---: | --- |
| BRACIS, 13 documentos da metade de ajuste | **1,0837** | antes da calibração: 1,0686 |
| Nível 1 do ajuste | **1,1000** | macro-F1 1,0000; τ = 0 |
| Nível 2 do ajuste | **1,0756** | macro-F1 0,9794; τ = 0 |
| Auditoria externa reservada | **1,09996** | 156/156 decisões corretas em 52 documentos |
| Piloto externo completo | **1.680/1.680** decisões corretas | 560 documentos, 170 processos-fonte |
| Detector em spans humanos externos | **89/98** | modelo-base: 14/98; união: 90/98 |
| Testes automatizados | **117 aprovados** | extração, OCR, índice, fusão e calibração |

A metade BRACIS lacrada não foi aberta durante esse refino. Os números BRACIS
acima são de desenvolvimento e não devem ser apresentados como estimativa
cega de generalização.

Os relatórios completos estão em:

- `RESULTADO_REFINO_1_1_2026-09-22.md`;
- `RESULTADO_PILOTO_ORGANICO_2026-09-22.md`;
- `PESQUISA_FUSAO_PLATINUM.md`;
- `PLANO_1_1_ORGANICO.md`;
- `medidas/pipeline_calibrada_ajuste_20260922.json`;
- `medidas/piloto_auditoria_calibrada_20260922.json`.

## Como a solução funciona

A arquitetura é híbrida. Regras de alta precisão e um índice canônico fazem o
trabalho determinístico; modelos neurais são usados como proponentes e
verificadores, sempre atrás de uma política conservadora de fusão.

```text
texto do acórdão
      │
      ├── regras jurídicas ───────────────┐
      │                                   │
      └── detector neural de candidatos ──┤
                                          ▼
                                  fusão ancorada
                                          │
                                          ▼
                                verificador de referência
                                          │
                                          ▼
                                  índice canônico
                                          │
                                          ▼
                         classe + ID + confiança calibrada
```

### 1. Extração por famílias

`solucao/extrair.py` separa as citações em três famílias:

- **identificada**: possui número ou identificador, como
  `REsp 607.930/DF` ou `TST-AIRR-25823-78.2015.5.24.0091`;
- **normativa**: artigo, lei, súmula ou tema;
- **genérica**: fala de julgado ou jurisprudência sem fornecer número
  suficiente, sendo normalmente `incompleta`.

O extrator trata espaços não separáveis, quebras de linha dentro do número,
sequenciais CNJ curtos e confusões comuns de OCR (`O/0`, `l/1`, `S/5`). Ele
também remove distratores como número dos próprios autos, OAB, folhas, datas e
valores monetários.

### 2. Índice canônico: ser o processo não é apenas mencioná-lo

`solucao/indice_cabecalho.py` constrói um índice em memória a partir da base
congelada. O número próprio do processo é extraído do cabeçalho ou da fórmula
jurídica que identifica os autos. Isso evita um erro importante: um acórdão
pode mencionar dezenas de processos no voto, mas essas menções não tornam o
acórdão o registro canônico daqueles processos.

Os números são normalizados para chaves de dígitos. CNJs mantêm sua estrutura
de 20 dígitos, inclusive quando o sequencial aparece sem zeros à esquerda ou
partido por quebra de linha.

### 3. Classificação e vínculo

`solucao/classificar.py` consulta o índice:

- um alvo único confirmado → `real` com `id_canonico`;
- nenhum alvo para uma referência completa → `inventada`;
- referência sem informação suficiente → `incompleta`;
- vários alvos → rota ambígua, com confiança conservadora e desempate por
  compatibilidade textual.

Normas são resolvidas separadamente por `solucao/normativos.py`. Nenhuma rota
de produção declara `real` apenas porque o texto “parece jurídico”; é preciso
evidência no banco. Essa restrição manteve `τ = 0` nas avaliações atuais.

### 4. Detector neural de bordas

O detector original tinha bom comportamento no ruído sintético, mas recuperava
apenas 14 de 98 citações do ouro humano externo com IoU ≥ 0,5. A análise mostrou
que as anotações humanas frequentemente incluem classe, número, relator,
turma e data no mesmo span.

Foi treinado um especialista de bordas com exemplos humanos externos e exemplos
jurídicos ruidosos. Resultado:

- especialista: 89/98;
- união dos detectores: 90/98;
- borda exata: 47/98;
- preservação de recall alto em OCR, truncamento e quebra de layout;
- zero candidatos nos negativos da avaliação exportada.

O especialista não substitui sozinho o detector geral. A integração usa
**fusão ancorada**: ele pode ampliar uma referência já sustentada por regras ou
evidência canônica, mas não injeta livremente candidatos na saída final.

### 5. Verificação e fusão ancorada

O verificador recebe o candidato marcado no contexto e decide entre
`COMPLETA`, `INCOMPLETA` e `NAO_REF`. Depois disso, o índice decide existência
e vínculo; o modelo não é usado para “adivinhar” se um registro existe.

A fusão ancorada também bloqueia números dos próprios autos e novidades
neurais sem prova canônica. No ajuste, o detector especializado melhorou as
bordas externas sem alterar a nota final e sem criar regressão. Por isso ele
permanece experimental até demonstrar ganho de classe/ID na pipeline inteira.

### 6. Calibração final

A confiança deve representar a probabilidade de a **predição completa** estar
correta: span, classe e ID. Ela não é simplesmente a probabilidade emitida
pelo verificador.

As rotas estruturais foram calibradas em 0,98 depois de 1.680 decisões corretas
em 560 documentos sintéticos externos, separados por 170 processos-fonte.
Rotas ambíguas preservam a confiança conservadora anterior. Essa mudança levou
o ajuste de 1,0686 para 1,0837 sem alterar F1 ou τ.

## Protocolo experimental

Os 26 documentos BRACIS foram divididos por documento:

- 13 em `ajuste`, usados para diagnóstico;
- 13 na metade `lacrado`, reservados para uma única avaliação final.

A partição está em `particao_ajuste_lacrado.json`. O lacre e seus hashes estão
em `congelamento.json`. A abertura é controlada por
`solucao/abrir_lacrado.py`, que verifica alterações, estado do Git e registros
anteriores de abertura.

O conjunto externo foi separado por processo de origem antes da geração de
variantes, impedindo que exemplos irmãos atravessem treino, desenvolvimento e
auditoria:

- treino: 110 fontes, 440 documentos;
- desenvolvimento: 34 fontes, 68 documentos;
- auditoria: 26 fontes, 52 documentos.

Os documentos BRACIS e seu gabarito não foram usados para gerar esses exemplos.

## Por que a nota total ainda não é 1,1 no ajuste

Restam dois erros de nível 2:

1. **Vínculo canônico contraditório**: o ouro de
   `TST-AgARR-25823-78.2015.5.24.0091` aponta para um registro cujo processo
   próprio é outro. O número citado pertence como autos próprios a outro
   registro da base. Uma exceção para escolher o ID do ouro seria memorização.
2. **Política inconsistente para referência genérica**: o trecho
   `reiterados precedentes do Superior Tribunal de Justiça` é anotado como
   `incompleta` em um documento e não é anotado em outro contexto equivalente.

Com os dois erros preservados, elevar confiança até 0,99 praticamente não muda
o teto: a nota fica em aproximadamente 1,0838. Atingir 1,1 no ajuste exigiria
F1 perfeito e confiança quase perfeita, o que neste caso implicaria codificar
as duas inconsistências. O projeto deliberadamente não faz isso.

## Como reproduzir

### Solução determinística e testes independentes

Requer Python 3.12, `numpy`, `pandas` e `pytest`:

```bash
python -m pytest testes -q
python -m solucao.gerar_submissao --saida entregas/
python -m solucao.avaliar_spans
python -m solucao.erros --clusters --parte ajuste
python -m solucao.abrir_lacrado
```

### Piloto externo

Com a base canônica disponível localmente:

```bash
python piloto_organico_tst.py --saida piloto_organico_tst_v2
python avaliar_piloto_tst.py --dados piloto_organico_tst_v2/dev.jsonl
```

Os scripts Platinum de detector, Laya e fusão usam componentes e pesos do
repositório de pesquisa principal. Os checkpoints são grandes e não são
redistribuídos neste repositório. A solução determinística em `solucao/`
continua executável sem esses modelos.

## Estrutura do repositório

```text
.
├── README.md
├── MANIFEST.json
├── particao_ajuste_lacrado.json
├── congelamento.json
├── PLANO_1_1_ORGANICO.md
├── PESQUISA_FUSAO_PLATINUM.md
├── RESULTADO_PILOTO_ORGANICO_2026-09-22.md
├── RESULTADO_REFINO_1_1_2026-09-22.md
├── piloto_organico_tst.py
├── avaliar_piloto_tst.py
├── diagnosticar_pipeline_ajuste.py
├── medidas/
├── solucao/
│   ├── extrair.py
│   ├── classificar.py
│   ├── indice_cabecalho.py
│   ├── normativos.py
│   ├── gerar_submissao.py
│   ├── erros.py
│   └── abrir_lacrado.py
├── testes/          # suíte determinística original
└── tests/           # regressões do piloto, OCR, fusão e calibração
```

## Política de dados

Os seguintes arquivos são insumos de terceiros e não são publicados:

- `desafio1_bracis.db`;
- `goldenset.csv`;
- `txt/*.txt`;
- métrica e arquivos oficiais do desafio;
- pesos, checkpoints e caches neurais.

O `.gitignore` impede sua inclusão. `MANIFEST.json` mantém os hashes necessários
para verificar os insumos localmente. O repositório publica código, testes,
protocolos, manifestos e métricas agregadas, não o conteúdo protegido.

## Histórico e repositórios

- Repositório independente:
  `github.com/jonatas-kalebe/desafio-bracis-2026`, branch `main`.
- Projeto de pesquisa completo:
  `github.com/jonatas-kalebe/tcc-recuperacao-de-casos-legais`, pasta `bracis/`.

O histórico anterior à separação foi preservado no branch independente. A
publicação é feita a partir da árvore versionada de `bracis/`, sem enviar os
artefatos locais ignorados.
