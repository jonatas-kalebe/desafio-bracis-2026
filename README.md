# Desafio BRACIS 2026 — detecção e verificação de citações jurídicas

Solução para o Desafio 1 (Caça-Alucinações) do BRACIS/JusBrasil 2026. Para cada
citação de um documento jurídico, o sistema:

1. localiza o trecho exato;
2. classifica como `real`, `inventada` ou `incompleta`;
3. quando é `real`, devolve o `id_canonico` na base congelada (1.014 registros de
   STF, STJ, TST, TSE e STM, mais leis e súmulas);
4. dá uma confiança à predição.

**Métrica oficial** (`kaggle_metric.py`):

```
score_nivel = macroF1 × (1 − 0,5·τ) × (1 + 0,1·(1 − Brier))
score_final = (N1 + 2·N2) / 3
```

- O casamento de spans é por IoU ≥ 0,5.
- τ é a fração de `inventada` prevista como `real`.
- O teto é **1,1**: F1 = 1, τ = 0 e confiança 1,0 em todo acerto. O Brier não
  tem corte.

## Resultado (24/09/2026)

| Conjunto | Nota do híbrido |
| --- | ---: |
| Submissão oficial (26 documentos, release v2), conferida pelo `score()` oficial | **1,1000** |
| **cego_v5**: 60 docs, 472 citações, 276 acórdãos inéditos, **1ª e única medição** | **1,1000** (N1 e N2) |
| cego_v4 (forma livre + ruído extremo), 1ª medição | 1,0831 |
| cego_v1 / v2 / v3, 1ª medição | 1,0454 / 0,8082 / 1,0449 |
| Testes automatizados | **223 aprovados** (+160 subtestes) |

Os cegos são redigidos por LLM a partir de registros da base cuja identidade foi
lida do cabeçalho e conferida por dígitos, e cada um é medido **uma vez**. Só essa
primeira medição estima a nota oculta. Depois dela, os erros viram correções de
política e o conjunto passa a ser de desenvolvimento. τ foi **0** em todas as
medições: nenhuma inventada saiu como real.

## Como funciona: híbrido regras + transformer + verificador

```text
texto ─┬─► REGRAS (solucao/extrair.py): no texto cru, numa cópia sem ruído de layout
       │     e numa sem linha intrusa (mapa de offsets de volta ao original)
       ├─► DETECTOR mmBERT, 2 cabeças (neural/detector.py)
       │     cabeça A: vê as marcas das regras e conserta a borda
       │     cabeça B: descobre sozinha, sem regra
       ▼
   ARBITRAGEM (neural/bracos.py): contenção > união > consenso A==B > regra > B
       ▼
   LAYA (neural/verificador.py): COMPLETA / INCOMPLETA / NAO_REF, com poda por apoio
       ▼
   ÍNDICE CANÔNICO (solucao/indice_cabecalho.py, classificar.py, normativos.py)
       número próprio de cada registro, tribunal estrito, desempate pela CADEIA de
       classes, leitura do número sob OCR; `real` SÓ com id
       ▼
   confiança por rota (snap ≥ 0,95 → 1,0; ambígua 0,65) ─► dedup ─► submissão
```

- **Cada membro no máximo sozinho, e o conjunto sobrevive à falha de um deles.**
  O regime `sabotado` apaga ou corta 30% + 30% dos spans das regras; o
  `sab_neural` faz o mesmo com o transformer. O híbrido continua em 1,1 em todos
  os conjuntos da fase 1 mesmo com as regras sabotadas.
- **Política, não casos.** Todo erro vira um mecanismo geral com teste sintético.
  Nenhuma exceção é escrita por documento.

### Robustez: degradações medidas

Conjuntos de estresse gerados sobre registros verificados da base
(`neural/ruido_v3.py`, `ruido_v4.py`, `estresse_v3.py`), a partir da literatura
de pós-OCR e de extração de PDF:

| Família | Exemplos | Híbrido |
| --- | --- | ---: |
| estresse v3: extração de PDF e OCR | homóglifos cirílicos, dígitos fullwidth, travessões, ligaduras, OCR a 5/15/30% de CER, rodapé ou linha de outra coluna no meio da citação, hifenização na classe, listas e prosa-armadilha | 0,935 → **1,090** |
| estresse v4: conversão de documento | entidades HTML (`n&ordm;`), Markdown (`**REsp**`), form feed, ordinal sobrescrito, nota de rodapé | **1,098** (F1 1,000) |
| cobertura | todos os registros da base em várias formas, com e sem ruído, mais vizinhas inventadas (1 dígito trocado, outro tribunal) | 1,098 / 1,094 |

### Portão de regressão

`python -m neural.portao --base cN --candidato cM`: uma versão nova só substitui a
campeã se **nenhum** braço protegido piorar em **nenhum** conjunto. Os braços
protegidos são regras, neural, cabeça A, híbrido, sabotado e sab_neural; os
conjuntos são os 14 da tabela em `HANDOFF_2026-09-23.md`. A sabotagem é
sorteada por span, então uma mudança num documento não mexe no sorteio dos
outros. Como prova final, a submissão regerada pela campeã c12 sai **byte a
byte igual** à anterior.

## Como reproduzir

Use Python 3.12 com `torch` e `transformers` para o híbrido; as regras rodam só
com CPU. Rode a partir de `bracis/`:

```bash
python -m pytest testes tests -q
python -m solucao.gerar_submissao                      # híbrido -> submission.csv + métrica oficial
python -m solucao.gerar_submissao --braco regras       # só regras (CPU)
python -m solucao.validar_submissao submission.csv     # formato Kaggle + score() oficial
python -m neural.avaliar --rotulo cN --bracos regras,neural,cabeca_a,hibrido,sabotado,sab_neural
python -m neural.portao --base c12 --candidato cN
```

Os pesos (detector v3 e Laya v3, cerca de 1,2 GB cada) não vão para o git. Os
sha256 deles estão em `neural/PESOS.json` e são conferidos na carga.

## Política de dados

Base, gabarito, textos e métrica são insumos de terceiros (JusBrasil/BRACIS) e
ficam **só** no monorepo privado (`dados_bracis/`, com a origem de cada arquivo
em `PROVENIENCIA.md`). Este repositório publica código, testes e medidas
agregadas. Também não publica a submissão pronta (`entregas/`) enquanto a
competição estiver aberta.

## Documentos

- `HANDOFF_2026-09-23.md`: estado completo, com a seção 0 de 24/09, a tabela
  conjunto × braço, a política de decisão, o que foi tentado e reprovado e onde
  ainda evoluir.
- `PLANO_1_1_ORGANICO.md`, `PESQUISA_FUSAO_PLATINUM.md` e `RESULTADO_*_2026-09-22.md`:
  histórico da fase de 22/09 (dados v1). Os números deles foram superados.

## Repositórios

- Standalone (só código): `github.com/jonatas-kalebe/desafio-bracis-2026`
- Monorepo privado: `github.com/jonatas-kalebe/tcc-recuperacao-de-casos-legais`
