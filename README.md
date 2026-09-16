# Desafio BRACIS 2026 (JusBrasil) — citações jurídicas: real, inventada ou incompleta

Solução do desafio 1 do BRACIS 2026: dado um acórdão e uma **base congelada de
1.016 registros** (acórdãos, súmulas e dispositivos), localizar cada citação no
texto (span em codepoints), dizer se ela é `real`, `inventada` ou `incompleta`,
e, quando real, qual é o `id_canonico` na base. Métrica oficial: macro-F1 por
classe com IoU ≥ 0,5, multiplicada por `(1 − 0,5·τ)`, onde τ é a fração de
alucinações carimbadas como reais.

Este diretório é **autossuficiente**: só depende de Python 3.12 (+ `numpy` e
`pandas` para a métrica oficial). Nasceu dentro do TCC de recuperação de casos
legais ([`../dataset_brasileiro/`](../dataset_brasileiro/LEIA-ME.md)) e foi separado
em 2026-09-11; o TCC guarda uma **cópia congelada** do extrator
(`tagger/regras/extrair_citacoes.py`) e não importa nada daqui. A via opcional
com transformer (§5) é a única que precisa do TCC instalado.

## 1. Resultado

| o quê | número | onde |
|---|---|---|
| pipeline de regras + índice de cabeçalho, nos 26 acórdãos do goldenset | **193 de 195 citações; score 1,083** (τ = 0 nos dois níveis de ruído) | tag `bracis-frozen-1.083`, `MANIFEST.json` |
| recall das regras na metade AJUSTE (96 citações, 13 documentos, gabarito humano) | 0,9271 (real 0,979 · inventada 0,844 · incompleta 0,941) | `uniao_ajuste.json` |
| transformer do TCC, alinhado, na mesma metade | 0,5729 | idem; `medidas/` |
| **união** regras ∪ transformer | **0,9792** (real 1,000 · inventada 0,969 · incompleta 0,941) | idem, D-29 |
| LLM isolada (GPT, sem base e sem repositório), F1 de span nos 26 | 0,9541 tolerante a espaço (0,8997 estrito) contra 0,945 das regras; a rodada com repositório deu 1,0000 e foi descartada (lia o gabarito) | `baseline_llm.py`, EXP-LLM-SPAN-BASELINE, D-17, D-28, D-30 |
| metade LACRADA | **nunca aberta** | `abrir_lacrado.py`, `aberturas_do_lacrado.jsonl` (não existe) |

Depois que o goldenset foi partido (D-20), **nenhum número dos 26 é publicável
como estimativa**: o 1,083 é um número de desenvolvimento. O que se publica é
o que sair da metade lacrada, uma vez.

### Dataset final de 15/09/2026, e o branch `melhorias-regex`

A organização publicou a versão final do dataset e avisou que não haverá outra.
Três mudanças alcançam este repositório:

* saíram do gabarito os trechos de `incompleta` que não apontam para fonte
  específica (`reiterados precedentes do …`, `artigo correspondente do …`), e
  cada um deles tinha ramo próprio no extrator — viraram falso positivo;
* a base passou a se identificar na primeira linha de cada registro normativo
  (`Artigo 896 do Decreto-Lei nº 5.452, de 1º de maio de 1943`, `Súmula n. 83
  do STJ`), o que tirou de `normativos.py` a tabela escrita à mão;
* o id de `TST-AgARR-25823-78.2015.5.24.0091` foi corrigido para o acórdão dono
  do número, e o arquivo virou `goldenset_offsets.csv`, agora com BOM.

Por isso o **1,083** da tabela acima é histórico: foi medido no dataset
anterior, que não é mais distribuído. A tag `bracis-frozen-1.083` marca aquele
estado. No dataset final o mesmo pipeline congelado cai para **1,0516** na
metade AJUSTE, por causa dos falsos positivos; o branch `melhorias-regex` leva
essa metade a **1,0978, sem erro de classe, de id ou de fronteira**.

Com a metade AJUSTE zerada de erro, quem passa a medir é `solucao/bancada.py`:
quatro suítes geradas da base (`python -m solucao.bancada`).

## 2. O método, em cinco ideias

1. **Três famílias de citação, três regras** (`extrair.py`): *identificada*
   (traz número: `AREsp nº 1.996.496/RJ`, `RR-1835-06.2010.5.15.0042`),
   *normativa* (`art. 373, I, do CPC`, `Súmula Vinculante 10`) e *genérica*
   (`julgado do STF de 2024 pela relatoria de Dias Toffoli` — sem número,
   logo `incompleta` por construção). Os distratores do cabeçalho (número dos
   próprios autos, OAB, `fls.`, valor da causa) são suprimidos por **zona e
   rótulo**, nunca pelo formato do número.
2. **A classe vem da cardinalidade** (`classificar.py`): quantos registros da
   base a citação alcança? um ou mais → `real`; nenhum → `inventada`; sem
   número → `incompleta`. Nenhum caminho chuta `real` sem casamento — é o
   único jeito de τ ficar em zero, e τ é o erro mais caro do desafio.
3. **Ser o processo ≠ citá-lo** (`indice_cabecalho.py`): o FTS devolve quem
   *menciona* o número; buscar `1.276.977` traz seis acórdãos do STF e nenhum
   *é* o RE 1.276.977. O índice faz o parsing do cabeçalho (formato estável por
   tribunal) e usa a sequência de dígitos como chave — invariante sob todo o
   ruído do nível 2, que nunca troca dígito por dígito.
4. **Súmula e lei resolvem por regra própria** (`normativos.py`): os 18
   registros que não são acórdão são o alvo, não o texto que os menciona.
5. **Metade de ajuste, metade lacrada** (`particao.py`, D-20): a partir do
   momento em que se ajusta uma regra olhando o número, os 26 viram conjunto
   de desenvolvimento. A partição é por documento (layout vaza), o lacre é
   versionado (`particao_ajuste_lacrado.json`, `congelamento.json`) e
   `abrir_lacrado.py` recusa a corrida se qualquer arquivo sob congelamento
   mudou, se a árvore está suja ou se já foi aberto.

## 3. Como rodar

Insumos de terceiros (não redistribuídos — obtenha com a organização do
desafio e coloque aqui): `desafio1_bracis.db`, `txt/*.txt` (26 acórdãos),
`goldenset_offsets.csv` (era `goldenset.csv` até 15/09/2026; os dois nomes são
aceitos), `sample_submission.csv`, `kaggle_metric.py`,
`json_to_submission.py`. Os sha256 esperados estão em `MANIFEST.json`.

```bash
cd bracis
python -m pytest testes -q                       # 104 testes; não usam o goldenset
python -m solucao.gerar_submissao                # JSONs do contrato + submission.csv + métrica na metade AJUSTE
python -m solucao.bancada                        # 4 suítes geradas da base; sai com 1 se um invariante cair
python -m solucao.avaliar_spans                  # recall/precisão de SPAN (IoU >= 0,5) contra o gabarito
python -m solucao.erros --clusters --parte ajuste     # onde o score se perde, por causa observável
python -m solucao.abrir_lacrado                  # o que falta para poder abrir o lacrado (sem --abrir, não abre)
```

`python` = um Python 3.11 ou 3.12 com `numpy` e `pandas` (a métrica oficial
precisa deles): `python -m pip install pytest pandas`. Rode sempre de dentro
de `bracis/`.

A medição de `gerar_submissao` é da metade **AJUSTE**. `--parte tudo` mede os
26 de uma vez, avisa no stderr e é a corrida confirmatória do lacre — veja
`abrir_lacrado.py` antes de usar.

## 4. Estrutura

```
bracis/
├── README.md
├── MANIFEST.json                    sha256 dos insumos de terceiros (o que torna o experimento reproduzível sem carregá-los)
├── particao_ajuste_lacrado.json     os 26 ids partidos em 13 + 13, com sha256 (D-20)
├── congelamento.json                o lacre: commit, passos do alinhamento, política do ensemble, τ, normalização; bloco aditivo da reorganização
├── uniao_ajuste.json                as seis políticas de ensemble medidas na metade AJUSTE
├── ablacao_alinhamento_ajuste.json  cada passo do alinhamento medido sozinho
├── analise_ajuste.py                onde o transformer alinhado fica em relação ao GPT (metade AJUSTE)
├── medidas/                         medida_transformer_<checkpoint>*.json — só números, nada do goldenset
├── solucao/
│   ├── extrair.py                   as três famílias, os distratores, a tolerância a ruído  [sob congelamento]
│   ├── classificar.py               cardinalidade → classe; empate continua real          [sob congelamento]
│   ├── indice_cabecalho.py          ser ≠ citar: índice chave → registro
│   ├── normativos.py                súmulas e dispositivos
│   ├── gabarito.py                  leitura do goldenset com o unescape certo (e a prova de que é)
│   ├── particao.py                  metade AJUSTE / LACRADA                                  [sob congelamento]
│   ├── gerar_submissao.py           o pipeline ponta a ponta + métrica oficial
│   ├── avaliar_spans.py             recall e precisão de span
│   ├── alinhar.py                   pós-processamento dos spans do transformer (costurar, origem, rubrica, artigo) [sob congelamento]
│   ├── uniao.py                     as seis políticas de ensemble, materializadas            [sob congelamento]
│   ├── avaliar_transformer.py       um checkpoint do TCC contra o gabarito humano
│   ├── erros.py                     o score por citação e por causa (13 categorias, multirrótulo)
│   ├── baseline_llm.py              o GPT como régua de "nível de LLM"
│   └── abrir_lacrado.py             abre a metade lacrada uma vez, com lacre conferido
├── testes/                          alinhar, erros, união, fuzz da extração (constroem as citações a partir de moldes próprios)
└── .gitignore                       insumos de terceiros e saídas locais ficam fora
```

## 5. A via com transformer (opcional)

`avaliar_transformer.py`, `uniao.py` (políticas `TRANSFORMER`, `UNION`,
`INTERSECTION`, `RULES+CONF`, `RULES+FALLBACK`), `erros.py --ouro-maquina` e
`analise_ajuste.py` leem checkpoints e o cache de inferência do tagger do TCC.
Eles importam `tagger.*` **tarde** (só quando chamados) e esperam o pacote
`dataset_brasileiro` no `sys.path`:

```bash
set PYTHONPATH=..\dataset_brasileiro          # Windows; export no bash
python -m solucao.uniao --politicas
```

Os checkpoints (gigabytes) não estão em repositório nenhum; sem eles, essas
funções param com erro claro. A via de regras (§3) não precisa de nada disso.

## 6. O que o desafio ensinou ao TCC (e vice-versa)

- O extrator de regras construído aqui virou o **baseline determinístico** do
  tagger (formas do pool, negativos massivos, aparato, ouro externo, medida de
  dificuldade) — por isso o TCC carrega a cópia congelada.
- **O BRACIS é piso, não alvo** (D-32): seu ruído é homogêneo e injetado
  (confusão de OCR dentro de número, número partido por espaço); o do acervo
  real é bimodal, concentrado em poucos órgãos (CARF, TJBA, TJCE) e tem
  artefatos que o BRACIS não tem (hífen de quebra, dígito no lugar de letra).
  Endurecer contra o ruído do BRACIS é endurecer contra o ruído errado. E 0%
  dos documentos do BRACIS ficam sem citação, contra 22,9% das janelas reais —
  o desafio nunca cobra "não inventar citação onde não há".
- Contra ouro **humano** as regras ganham do transformer (0,927 × 0,635);
  contra ouro de **máquina** invertem (0,240 × 0,947): cada um reproduz a
  convenção de quem o ensinou (D-25). O alinhamento de decodificação (D-21)
  recupera parte disso sem tocar em peso, e a união é complementar (D-29).

Decisões correspondentes no registro do TCC (`dataset_brasileiro/experimentos/DECISOES.md`):
D-01, D-17, D-20, D-21, D-22, D-25, D-27, D-28, D-29, D-30, D-32.

## 7. Política de dados e lacre

- Insumos do desafio são de terceiros: **usados, não redistribuídos**
  (`.gitignore`). `MANIFEST.json` guarda os sha256; a solução, os testes, a
  partição, o congelamento e as medidas são versionados.
- `congelamento.json` nunca é editado nas chaves originais; a reorganização
  acrescentou um bloco aditivo (`reorganizacao_2026-09-11`) com o caminho
  antigo (`dataset_brasileiro/desafio_bracis/`), o novo e os sha256 (LF) dos
  cinco arquivos sob congelamento no commit congelado. `abrir_lacrado.py`
  compara **conteúdo**: o blob do commit congelado quando ele existe no
  repositório; os sha256 gravados quando este diretório vive sozinho.
- `avaliar_transformer.py` não está sob congelamento (ver o comentário em
  `abrir_lacrado.py`) e mudou depois do commit congelado (D-27, decodificador
  `desduplica`); o lacre não depende dele.

## 8. Onde vive

- Repositório próprio: `github.com/jonatas-kalebe/desafio-bracis-2026` (branch `main`), com a
  história do desafio reconstruída a partir da pasta `dataset_brasileiro/desafio_bracis/` do TCC.
- Dentro do TCC (`github.com/jonatas-kalebe/tcc-recuperacao-de-casos-legais`): a pasta `bracis/`.
  Para republicar depois de mudar algo aqui: `python publicar_bracis.py --push` na raiz do TCC
  (acrescenta um commit ao branch `bracis-standalone` com a árvore atual e empurra para `main`).
