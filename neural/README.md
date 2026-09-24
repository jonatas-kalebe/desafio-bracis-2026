# Braço neural — detector (cabeças A/B) + verificador Laya, e o CONJUNTO com as regras

Objetivo: o braço neural se sustenta **sozinho, sem regex**. As regras também se
sustentam sozinhas. **Juntos** sobrevivem quando um dos membros falha. O neural é
especialista no que regex não alcança: OCR extremo, letras espaçadas, texto
colado, quebras a cada poucos caracteres e formas de citação nunca vistas.

## Peças

| Módulo | O que faz |
|---|---|
| `gramatica.py` | gera citações variadas (5 tribunais, classes, siglas, CNJ, UF, leis, súmulas, âncoras sem número) e **quase-citações** (NAO_REF); `SO_REGRAS`: classes que só as regras conhecem |
| `ruido.py` | nível 1 = ruído do N2 oficial; nível 2 = extremo (espaçar, colar, invisíveis, quebras, OCR pesado, caixa, pontuação); `ruido_no_numero` = extremo só no número |
| `fabrica.py` | monta documentos a partir da prosa-veículo (subagentes Claude) com gabarito **por construção**; treino e benchs reservados (`--conjunto` = bench só-conjunto) |
| `detector.py` | mmBERT-BRLegal + 2 cabeças BIO em 3 famílias (IDENT/NORMA/GENER) |
| `verificador.py` | Laya: COMPLETA / INCOMPLETA / NAO_REF sobre o candidato marcado |
| `bracos.py` | braços `regras`, `neural` e `hibrido` (mesma decisão final: índice + normativos); arbitragem; sabotagem das regras E do membro neural |
| `conjunto.py` | treino EM CONJUNTO da Laya (empilhamento sobre os candidatos do próprio conjunto) |
| `avaliar.py` | métrica oficial por braço e por conjunto, com os regimes de falha |
| `erros.py` | lista os erros de uma medida |

## As duas cabeças do detector

- **Cabeça B (descoberta):** não vê as regras. É o braço neural puro.
- **Cabeça A (refinadora):** vê as marcas das regras e aprende a **consertar a
  borda** delas. No treino, as marcas vêm das regras de verdade rodando sobre o
  texto perturbado (que já falham sozinhas no extremo). Além disso, as marcas são
  sabotadas: apagadas, cortadas, estendidas e postas em distratores. No treino v3
  entram as formas só-regras com ruído extremo **só no número**: a regra marca a
  classe e o começo, e a A aprende a estender a marca até o fim do número.

## Quem decide o quê

- **Detector:** onde está a citação e qual a família.
- **Arbitragem** (`bracos.arbitrar`): um candidato por grupo de spans que se
  tocam (regra, A, B). A ordem de preferência é:
  1. o span que **contém** os outros e acrescenta conteúdo (conserta o corte de
     qualquer membro);
  2. na sobreposição parcial, a **união** dos pedaços;
  3. o consenso A==B;
  4. a regra;
  5. a B.

  O resto do grupo vai em `alternativas`.
- **Laya:** diz se é referência e se está completa ou incompleta. Quando ela
  veta o escolhido, a arbitragem tenta a próxima alternativa. O limiar de veto
  depende do **apoio**:
  - só neural: 0,5;
  - com a regra: 0,95;
  - regra + A + B na mesma borda: sem veto.
- **Índice da base:** diz se a citação existe e qual é o id. `real` só sai com
  registro na base, o que mantém τ protegido também no braço neural.

## Regimes de falha (`avaliar.py --bracos …`)

| braço | o que é |
|---|---|
| `regras`, `neural`, `hibrido` | cada um intacto |
| `regras_sab` | regras sozinhas, com 30% dos spans apagados e 30% cortados |
| `neural_sab` | neural sozinho, com a mesma taxa de falha nos spans do encoder |
| `sabotado` | híbrido com as regras sabotadas (a mesma sabotagem de `regras_sab`) |
| `sab_neural` | híbrido com o membro neural sabotado (as duas cabeças falham juntas, porque dividem o encoder) |
| `sab_ambos` | híbrido com os dois membros falhando de forma independente |

## Resultado (rodada r17, métrica oficial; detector v3 + Laya v3)

| conjunto | regras | regras_sab | neural | neural_sab | hibrido | sabotado | sab_neural | sab_ambos |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| oficial | **1.09987** | 0.72476 | **1.09987** | 0.72588 | **1.09987** | **1.09987** | **1.09987** | 0.92407 |
| cego_v1 | **1.09996** | 0.79281 | **1.09996** | 0.71591 | **1.09996** | **1.09996** | **1.09996** | 0.95151 |
| cego_v2 | **1.09996** | 0.78224 | **1.09996** | 0.80219 | **1.09996** | **1.09996** | **1.09996** | 0.96379 |
| cego_v3 | **1.09996** | 0.77433 | **1.09996** | 0.76206 | **1.09996** | **1.09996** | **1.09996** | 0.92906 |
| bench_normal | **1.09996** | 0.72616 | **1.09996** | 0.79160 | **1.09996** | **1.09996** | **1.09996** | 0.97033 |
| bench_extremo | 0.76654 | 0.51693 | **1.09996** | 0.73689 | **1.09996** | **1.09996** | 0.96700 | 0.87818 |
| so_conjunto | 0.88277 | 0.60128 | **1.09996** | 0.74533 | **1.09996** | **1.09996** | 1.01806 | 0.86961 |
| cego_v4 | 0.70821 | 0.42640 | 1.09620 | 0.73169 | 1.09620 | 1.09620 | 0.95499 | 0.84255 |

Leitura:
- **Sozinhos:** as regras estão no máximo em todo texto sem OCR extremo; o neural
  está no máximo em todos os conjuntos, menos o cego_v4.
- **Sob falha de um membro:** o híbrido fica no máximo sempre que as regras falham,
  e também quando o neural falha em texto não extremo. No texto extremo, com o
  neural falhando, as regras não conseguem ler: 0,967 no bench_extremo, contra 0,767
  das regras sozinhas e 0,737 do neural sabotado.
- **Com os dois falhando:** o conjunto supera cada membro sozinho sob a própria
  falha. É o que "só o conjunto resolve".
- **cego_v4:** a 1ª medição cega, única, deu 1,0831. O resíduo é a convenção do
  gerador (ver `dados_bracis/PROVENIENCIA.md`).

Achado: o neural GENERALIZA para as classes só-regras sem nunca ter sido treinado
nelas (0 erros em R/RN no so_conjunto já com o detector v2). Mascarar a cabeça B não
criaria caso "só do conjunto". O que só o conjunto resolve é a falha de um membro, e
é nela que a Laya v3 foi treinada, por empilhamento.

## Dados

- **Prosa-veículo:** `dados_bracis/neural/carreadores/lote_01..06.txt`, 120
  peças escritas por subagentes Claude com `⟦X⟧` onde cabe citação. A divisão
  treino/bench é feita por hash: 92 peças / 20 peças.
- **Treino:**
  - `treino.jsonl` (v2) e `treino_v3.jsonl` (v3, com 12% de julgados só-regras
    e ruído no número), com 8.000 documentos cada;
  - só números sintéticos: nenhum registro da base, nenhum documento oficial e
    nenhum dos cegos v1–v4.
- **Empilhamento da Laya:**
  - `conjunto_docs.jsonl`: 1.500 documentos da mesma fábrica, com outra
    semente, que o detector não viu;
  - `conjunto_candidatos.jsonl`: os candidatos arbitrados e as alternativas,
    rotulados pela IoU com o gabarito, com o regime de falha sorteado por
    documento.
- **Benchs reservados:** feitos com prosa reservada e registros reais da base.
  `real` sai com id; `inventada` só com número conferido ausente.
  - `bench_normal`: níveis 0/1;
  - `bench_extremo`: nível 2;
  - `so_conjunto`: cada documento tem pelo menos uma citação só-regras e uma com
    OCR extremo, e o tipo `RN` junta os dois numa citação só.

Os pesos ficam em `artifacts/bracis_detector_v{2,3}/` e
`artifacts/bracis_laya_v{2,3}/`, fora do git. Cada pasta traz a config e o
histórico de treino.
