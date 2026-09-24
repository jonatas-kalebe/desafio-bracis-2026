# Desafio BRACIS 2026 — detecção e verificação de citações jurídicas

Solução para o Desafio 1 (Caça-Alucinações) do BRACIS/JusBrasil 2026. Para cada
citação de um documento jurídico, o sistema precisa:

1. localizar o trecho exato;
2. classificá-lo como `real`, `inventada` ou `incompleta`;
3. quando `real`, devolver o `id_canonico` na base congelada;
4. atribuir uma confiança à predição.

A métrica oficial (`kaggle_metric.py`) é macro-F1 por classe (casamento por
IoU ≥ 0,5) × (1 − 0,5·τ) × (1 + 0,1·(1 − Brier)), em que τ é a fração de
`inventada` prevista como `real`. A nota final é (N1 + 2·N2)/3, e o teto é
1,1: F1 perfeito, τ = 0 e Brier 0. Com confiança 0,98 em tudo certo, a nota é
1,09996.

## Resultado (23/09/2026, release oficial **v2**)

| Conjunto | Nota | Situação |
| --- | ---: | --- |
| 26 documentos oficiais (v2) | **1,09987** | desenvolvimento: todos já guiaram decisões |
| cego_v1 (40 docs, moldes oficiais) | 1,0454 → 1,09996 | 1ª medição cega = **1,0454**; depois corrigido, gasto |
| cego_v2 (40 docs, forma livre) | 0,8082 → 1,09996 | 1ª medição cega = **0,8082**; depois corrigido, gasto |
| cego_v3 (40 docs, misto) | 1,0449 → 1,09996 | 1ª medição cega = **1,0449**; depois corrigido, gasto |
| Testes automatizados | **164 aprovados** | todos com frases sintéticas |

**Como ler a tabela.** Só a *primeira* medição de cada conjunto cego é uma
estimativa honesta. Depois dela, os erros viram correções e o conjunto passa a
ser de desenvolvimento. A melhor estimativa da nota oculta para a versão atual
é, portanto, **≥ 1,045**: o último número cego (v3) é anterior às correções que
ele mesmo motivou. τ ficou em **0** em todas as medições: nenhuma inventada foi
carimbada como real.

O cego_v2 é um teste de estresse. Os LLMs escreveram as citações do jeito
deles, com o tribunal por extenso e âncoras de relator que o gabarito oficial
não usa. Por isso ele mede robustez de estilo, não a distribuição oficial.

## O que mudou em relação à versão de 22/09 (1,0837 no ajuste v1)

- **Dados.** A pipeline lê a release oficial vigente (`dados_bracis/oficial_v2`)
  via `solucao/caminhos.py`. A v2 tirou 2 registros da base, corrigiu o id de
  uma citação TST e **removeu do gabarito as menções sem âncora** ("reiterados
  precedentes do STJ", "artigo correspondente do CPC").
- **Lacrado declarado gasto.** A metade `lacrado` já tinha sido medida (commits
  f4dcff6/5e8ae8e) e usada para ranquear modelos, então não estimava nada. Os
  26 documentos são desenvolvimento. Quem decide promoções é o conjunto cego
  (`dados_bracis/`).
- **Arquitetura = regras + índice canônico, CPU, determinística e sem pesos.**
  A Laya e o detector neural não mudavam a predição final (ablação: mesma
  nota). Estão em `experimentos/bracis_pipeline_neural.py`, fora da submissão.
- **Política, não casos.** Cada erro virou uma regra geral com teste negativo
  (`tests/test_politica_v2.py`, `test_politica_cego_v1/v2/v3.py`):
  - referência genérica só é `incompleta` com âncora (tribunal + ano + relator),
    e o nome do relator não engole a palavra seguinte;
  - artigo sem lei identificável nunca é `real`: vira `incompleta` com
    confiança baixa, e o artigo de lei fora da base é `inventada`;
  - nome da lei é um sintagma de nome de lei, não "tudo até a vírgula";
  - `Lei nº 13.105/2015` = CPC (número da lei identifica o código);
  - OCR do nível 2 dentro da citação: `Fedcral`, `rclatoria`, `29O`, `3O2`,
    `202l`, `Reclamaçao`, `-\n` de hifenização no CNJ;
  - classes processuais dos 5 tribunais (CC, EREsp, RSE, AgR-AC, QO, SLS…);
  - tribunal por extenso = sigla;
  - número de autos: sigla grudada em protocolo e `OAB/UF nº` são distratores,
    e um número de verdade tem ≥ 3 dígitos e não atravessa linha em branco;
  - índice: número próprio só antes do corpo (fora do TST) e cadeia TST com
    espaço (`TST-ED- RR-…`), com 198/198 acórdãos do TST com número próprio.

## Como funciona

```text
texto ─► extrair.py ─► spans por família (identificada | normativa | genérica)
        │   classes processuais, OCR, distratores (autos próprios, OAB, fls.)
        ▼
    pipeline.decidir
        ├─ normativa ─► normativos.py (súmula / artigo+lei → 18 registros da base)
        ├─ genérica  ─► incompleta
        └─ identificada ─► indice_cabecalho.py (número PRÓPRIO de cada registro)
                             1 candidato → real (id) · 0 → inventada · >1 → melhor pela classe
        ▼
    confiança por rota (0,98 estruturais; 0,65 ambíguas) ─► dedup ─► submissão
```

- `solucao/pipeline.py`: `prever_texto(texto, indice)` é a única função de
  predição. Ela é medida, testada e usada pela submissão.
- `solucao/diagnostico.py`: lista os erros residuais por tipo.
- `solucao/gerar_submissao.py`: JSONs + `submission.csv`, que passa pelo
  `score()` oficial.

## Como reproduzir

Python 3.12 com `numpy`, `pandas` e `pytest`, a partir de `bracis/`:

```bash
python -m pytest testes tests -q
python -m solucao.pipeline --parte todos
python -m solucao.gerar_submissao --txt <pasta_do_teste> --sem-medir
```

Os dados oficiais (v1 e v2) e as avaliações cegas ficam no monorepo privado,
em `dados_bracis/`, com a origem de cada arquivo em
`dados_bracis/PROVENIENCIA.md`:

```bash
python dados_bracis/avaliar_cego.py --versao v3
python dados_bracis/gerar_cego.py montar --versao v3   # reproduz byte a byte
```

## Política de dados

Base, gabarito, txt e métrica são insumos de terceiros (JusBrasil/BRACIS). Eles
ficam versionados **só** no monorepo privado (`dados_bracis/`, `.db` via Git
LFS). Este repositório publica código, testes e medidas agregadas. As cópias
v1 antigas em `bracis/` (db, goldenset, txt) são legado e estão no
`.gitignore`. `MANIFEST.json` guarda os hashes das duas releases.

## Documentos históricos

`PLANO_1_1_ORGANICO.md`, `PESQUISA_FUSAO_PLATINUM.md`,
`RESULTADO_REFINO_1_1_2026-09-22.md` e `RESULTADO_PILOTO_ORGANICO_2026-09-22.md`
descrevem a fase neural de 22/09, com dados v1 e o lacrado ainda tratado como
reservado. Ficam como registro, mas os números deles foram **superados** por
esta página. A calibração 0,98 daquela fase foi escolhida olhando a auditoria
do piloto (circular). Hoje ela se sustenta pelas taxas de acerto por rota nos
conjuntos cegos.

## Repositórios

- Standalone: `github.com/jonatas-kalebe/desafio-bracis-2026` (só código).
- Monorepo privado: `github.com/jonatas-kalebe/tcc-recuperacao-de-casos-legais`
  (`bracis/`, `dados_bracis/`, `experimentos/`).
