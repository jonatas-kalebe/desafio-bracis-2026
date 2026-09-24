> **HISTÓRICO (22/09/2026) — superado.** Fase neural, dados oficiais v1 e lacrado ainda tratado como reservado. Os números abaixo não valem para a versão atual; ver README.md (23/09/2026) e dados_bracis/PROVENIENCIA.md.

# Piloto orgânico: índice, OCR e fusão

> Registro histórico de diagnóstico sintético. **Não usar as notas deste arquivo
> para selecionar ou treinar o detector A.** O treino posterior do A foi feito
> no corpus jurídico externo `legalspan_train_v1_2.parquet`; veja
> `gliner_paranoico/checkpoints/piloto_a_lora_equilibrado_4060/auditoria_final.json`.

Data: 22/09/2026. Objetivo: medir lacunas da pipeline completa antes de
reservar GPU para treino. Este piloto **não** usa `bracis/txt` nem o
`goldenset.csv` para gerar rótulos, escolher regras ou promover pesos.

## Dados e separação

- Fonte: números dos próprios autos em acórdãos TST do banco canônico. O número
  só é atribuído ao documento quando aparece na fórmula `Vistos ... estes
  autos ...`, e casos em que o mesmo número identifica mais de um acórdão são
  excluídos do rótulo `real`.
- 110 fontes de treino (440 documentos), 34 de desenvolvimento (68 documentos)
  e 26 de auditoria reservada (52 documentos); separação por documento de
  origem e ID canônico. A auditoria ainda não foi avaliada.
- Cada documento contém um precedente real verificável, um número mutado que
  não existe no índice e uma referência incompleta. O cabeçalho tem um número
  de autos próprios como distrator. O desenvolvimento inclui OCR no CNJ e
  quebra de linha no prefixo ou número.
- São textos sintéticos com contextos repetidos. A separação evita vazamento
  de IDs entre partições, mas não substitui textos novos anotados por pessoas.

## Experimentos no desenvolvimento

| Versão | Nota oficial | Falhas de citações | Tempo para 68 docs |
| --- | ---: | ---: | ---: |
| Regras + Laya, antes do padrão OCR | 0,938397 | 23 | — |
| V1 + regras + Laya, antes das correções | 0,834974 | 22 | 5,875 s |
| Regras + Laya, padrão OCR corrigido | 1,065000 | 0 | 3,854 s |
| V1 + regras + Laya, OCR e filtro de autos corrigidos | 1,065000 | 0 | 5,194 s |

As 23 perdas iniciais eram todas CNJs com letra confundível por OCR: o
extrator especializado cortava o span antes do caractere trocado. O padrão
agora aceita caracteres OCR em campos CNJ de largura fixa e não engole a
seção seguinte. O V1 trazia 68 números de autos próprios do cabeçalho como
novas citações, mesmo que a consulta ao banco confirmasse sua existência.
O filtro da fusão agora usa o papel textual (`Processo nº ...`) antes de
aceitar uma novidade neural. Após os dois reparos, o V1 não acrescentou
nenhuma citação útil neste piloto, e custou 1,34 s extras. Portanto este
piloto **não justifica treinar detector na 4090**.

Mesmo com F1 1, a nota ficou em 1,065 porque as confianças atuais são fixas
(por exemplo, 0,9 em `real` com único alvo e 0,8 em `inventada`). Trocar essas
probabilidades por 0,98 neste conjunto perfeito elevaria a nota matemática
para 1,09996, mas seria uma escolha baseada em dados sintéticos fáceis e
superestimaria o grau de certeza em textos reais. Não foi feita essa troca.

## Próximo critério de treino

1. Montar uma amostra independente de documentos jurídicos naturais, fora dos
   26 textos BRACIS, anotando todos os spans, classe e ID canônico aceito.
   Incluir pelo menos autos próprios, precedentes externos, OCR, normas,
   referências genéricas e distratores. Casos de referente ambíguo precisam
   de adjudicação, não de um ID presumido.
2. Congelar treino/desenvolvimento/calibração/auditoria por documento, ID e
   família de formato. Na parte de desenvolvimento, medir recall de candidatos
   das regras, F1/τ da pipeline, erros de borda, falsos positivos, tempo e
   ganho incremental do V1. A auditoria só é aberta após a escolha final.
3. Usar a 4060 Ti para inferência, geração de pares difíceis e pilotos pequenos
   de verificação. Só preparar pacote completo de treino Linux para a 4090
   se houver lacuna de detecção ou verificação replicada em dados naturais.
4. Depois de congelar a arquitetura, treinar calibrador da **predição final**
   em saídas fora da dobra da partição de calibração. O alvo é o acerto do
   conjunto span+classe+ID, não a probabilidade `COMPLETA` da Laya. Comparar
   Brier e score por rota com reamostragem agrupada por documento. Reservar
   confiança 0,98–0,999 para rotas com amostra independente suficiente;
   `p=1` exige prova formal do acerto integral.

## Reproduzir

```powershell
.venv\Scripts\python.exe -m pytest bracis/tests bracis/testes -q
.venv\Scripts\python.exe bracis\avaliar_piloto_tst.py --dados bracis\piloto_organico_tst_v2\dev.jsonl
```

O gerador e o manifesto estão em `bracis/piloto_organico_tst.py` e
`bracis/piloto_organico_tst_v2/manifest.json`. As métricas salvas preservam
as configurações comparadas. A partição `auditoria.jsonl` permanece reservada.
