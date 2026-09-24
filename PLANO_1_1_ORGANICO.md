> **HISTÓRICO (22/09/2026) — superado.** Fase neural, dados oficiais v1 e lacrado ainda tratado como reservado. Os números abaixo não valem para a versão atual; ver README.md (23/09/2026) e dados_bracis/PROVENIENCIA.md.

# Plano de pesquisa para chegar perto de 1,1 com generalizacao

Data: 22/09/2026. O alvo e a **pipeline inteira**: deteccao, borda, verificacao,
classe, vinculo canonico e confianca. O 1,0629 nos 13 documentos de ajuste e
um diagnostico; nao sera criterio de promocao de modelos.

## 1. O que significa 1,1

Na metrica oficial, `score = macro_F1 * (1 - gamma*tau) * (1 + bonus_Brier)`,
com bonus de ate 0,1. Para obter 1,1 exato, todos os F1 precisam ser 1,
`tau=0` e o erro quadratico das confiancas dos pares casados precisa ser 0.
Quando todos os pares estiverem certos, confianca 0,98 em todos daria
1,09996, exibido como 1,1000 com quatro casas. Portanto o desafio principal
e **acertar todos os itens**, nao simplesmente trocar 0,8/0,9 por 1.

O Brier e uma regra de pontuacao propria. Se a chance real de acerto de uma
rota e `q`, o melhor `p` para o bonus esperado e `p=q`. Declarar `p=1` para
algo apenas "quase certo" diminui o score esperado. Podemos manter uma
politica mais ousada como experimento de utilidade, mas sua escolha precisa
ser fixada antes do teste cego e comparada por reamostragem de documentos.

## 2. Congelar o protocolo antes de treinar

1. Guardar SHA-256 de codigo, regras, banco, pesos, dados e configuracoes.
2. BRACIS `ajuste` fica como estudo de falhas historico. Nao usar seu ouro
   para escolher limiares, pesos, sementes ou probabilidades de confianca.
3. Nao usar a metade `lacrado` para iterar. As regras antigas ja foram
   desenvolvidas com conhecimento do goldenset; criar um conjunto **novo**
   de avaliacao por documento, fonte e familia de formato.
4. Separar treino, desenvolvimento, calibracao e auditoria final por grupos:
   documento de origem, ID canonico, template, familia de corrupcao e
   quase duplicata. Nenhum irmao gerado de um mesmo real atravessa splits.
5. Definir previamente a politica de anotacao para mencoes genericas,
   numero de autos proprio, jurisprudencia citada dentro de outro acordao,
   equivalencia de classes processuais e IDs ambiguos. Dupla anotacao humana
   com adjudicacao nos casos controversos. Registrar `incerto/abster` para
   exemplos sem referente canonico demonstravel; nao fabricar rotulo.

## 3. Construir dados novos com rotulos verificaveis

### 3.1 Fontes

- Corpus juridico independente, diferente dos 26 textos BRACIS, para
  documentos portadores. Usar o banco canonico fornecido como universo de
  vinculos, sem usar o gabarito BRACIS para supervisionar.
- Reais saem de identificadores do **processo proprio** do registro canonico
  ou de normas com mapeamento univoco. Uma ocorrencia no corpo que cita outro
  processo nao prova que o registro portador e seu alvo.
- Inventadas sao corrupcoes dos reais com nova consulta ao banco. Descartar
  uma corrupcao que ainda resolva a um registro. Um transplante de citacao
  real para outro contexto continua sendo real se o referente existe; nao
  rotular `inventada` apenas porque o contexto mudou.
- Incompletas removem campos necessarios para determinar um unico referente.
  Confirmar que o texto restante nao e suficiente para um vinculo univoco.
- Negativos vem de autos proprios no cabecalho, valores, datas, OAB, rodape,
  numero de pagina, prosa sobre precedentes e citacoes dentro de aspas.

### 3.2 Gerador composicional

Gerar pares e trios contrastivos com a mesma prosa portadora, mudando um
unico fato ou o papel referencial. Registrar em cada item `fonte_doc`,
`id_alvo`, `familia`, `operadores`, `semente`, `offsets`, `politica_rotulo` e
`prova_do_rotulo`. Eixos independentes:

| Eixo | Variacoes |
| --- | --- |
| Numero | CNJ completo/curto, pontuacao, espacos internos, zero inicial, digito OCR, digito alterado |
| Layout | quebra no meio da classe/numero, colunas, rodape, cabecalho longo, citacoes adjacentes |
| Semantica | proprio processo versus precedente externo, generica referencial versus prosa, alias de classe |
| Norma | artigo/inciso/paragrafo, codigo certo/trocado, artigo inexistente, sumula e tema |
| Contexto | texto longo, lista, ementa, voto, citacao em aspas, negacao, multiplos tribunais |
| Negativo | formato plausivel sem referente, identificador do proprio autos, OCR que parece ID |

Gerar primeiro um piloto pequeno e inspecionar manualmente uma amostra de
cada operador. Depois escalar apenas operadores com rotulos corretos. O
`bracis_engine.py` existente serve de ponto de partida, mas exige auditoria
dos operadores `A5_crossdoc` e corrupcoes que ainda resolvem na base. Hoje a
massa tem 71.282 itens, mas apenas 12 `B4_artigo`, 12 `B3_corte` e 288
`B7_cnj_dv`; a diversidade relevante esta desequilibrada. Quantidade total
nao substitui cobertura de mecanismos.
O corpus dessa massa e `legalspan_train_v1_2.parquet`, nao os 1.016 registros
canonicos do desafio. Portanto seus rotulos `REAL/INVENTADA` nao servem
diretamente para treinar a decisao final de existencia **naquela base**;
o eixo `B_VER` (completa/incompleta/nao referencia) pode reaproveita-los
apos auditoria.

### 3.3 Ouro independente

Criar documentos novos anotados por humanos, com cobertura de cada familia
e do OCR de nivel 2. O desenvolvimento escolhe arquitetura; a calibracao
estima probabilidades depois de congelar arquitetura; a auditoria final e
lida uma vez. Publicar contagens por documento e familia, inclusive casos
duvidosos e discordancia entre anotadores. Nao ajustar regras para exemplos
individuais; cada mudanca deve corrigir uma familia e vir com negativos.

## 4. Ordem de engenharia e treino

### Etapa A — indice e parser canonico (CPU, antes da GPU)

Extrair o numero do **processo proprio** do texto do registro mesmo quando
`Vistos, relatados...` vem apos os 2.400 primeiros caracteres. Separar esse
numero das citacoes presentes no corpo. Manter prova de origem do numero,
classe, tribunal e ano. Para OCR, produzir candidatos de chave sem alterar os
digitos originais; consultar o banco e exigir consistencia dos campos.
Auditar conflitos entre documentos e equivalencias de classe. Nao usar
"achou no corpo" como prova de ID. Aceite: ganho em IDs corretos no ouro novo,
sem aumento de `inventada -> real` (`tau`).

### Etapa B — detector apenas para lacunas reais das regras (4090, se preciso)

Medir `recall_oraculo`: fração do ouro novo com algum candidato das regras
em IoU >= 0,5. Se as regras ja cobrem quase tudo, gastar GPU no detector nao
melhora a nota. Se houver lacunas, treinar V1/V2 com esses formatos,
incluindo janelas longas, OCR e negativos em pares contrastivos. Promover
checkpoint por **ganho incremental da pipeline inteira**, nao por loss ou
recall interno. Preservar a fusao ancorada e medir propostas novas aceitas,
falsos positivos por documento, latencia e memoria.

### Etapa C — verificador de referencia e borda (4090)

Treinar ou ajustar a Laya de tres estados (`COMPLETA`, `INCOMPLETA`,
`NAO_REF`) em pares de contexto dificil. Acrescentar um ranqueador de borda
por grupo de spans somente se as regras errarem bordas no ouro novo.
Incluir pares identicos de frase generica em usos referenciais e nao
referenciais; o rotulo deve seguir a politica de anotacao, nao a origem
artificial. Perda principal: classificacao e ordenacao de bordas; medir
efeito na pontuacao final. Nao treinar a Laya para adivinhar existencia que
o banco permite consultar.

### Etapa D — calibracao da predicao FINAL (CPU)

O alvo da confianca e `P(predicao integral correta | evidencias)`:
span com IoU suficiente, classe correta e, para `real`, ID aceito. Probabilidade
da Laya para `COMPLETA` nao e essa quantidade. Depois de congelar detector,
regras, Laya e indice, gerar predicoes **fora da dobra** em documentos de
treino. Features: rota, prova do ID proprio, unicidade, consistencia
tribunal/ano/classe, margem do parser, tipo de OCR, cobertura da borda,
conflito entre proponentes, entropia da Laya, familia e posicao no texto.
Treinar calibrador simples e auditavel (regressao logistica/temperatura por
familia com compartilhamento estatistico; isotonic apenas com amostra
suficiente). Otimizar Brier da metrica, verificar diagrama de confiabilidade
e ECE por rota. O `calibrar.py` atual e um stub e trata temperatura da Laya;
sera preciso calibrar a **saida final** da pipeline.

Politicas candidatas, fixadas no desenvolvimento:

- **Calibrada:** `p` estimado fora da dobra, limitado longe de 0/1 quando
  a amostra de uma rota e pequena. Escolha padrao por score esperado.
- **Quase certa:** permitir `p` entre 0,98 e 0,999 apenas para rota com
  evidencia estrutural forte e amostra independente suficiente. Exigir
  intervalo de confianca por documento e nenhuma contradicao em auditoria.
- **Certeza formal (`p=1`):** somente se puder provar que a predicao integral
  esta correta pelo contrato da tarefa; um hit de indice, sozinho, nao prova
  borda nem politica de anotacao. Sem essa prova, nao usar exatamente 1.

Com zero erros em 149 unidades independentes, o limite inferior unilateral
de 95% para a taxa de acerto e aproximadamente 0,98; para 0,99, sao 299.
Spans do mesmo documento ou template nao contam como unidades independentes.
Comparar politica calibrada e quase certa por bootstrap agrupado por documento
em dados de desenvolvimento. A escolha deve anteceder a auditoria final.

## 5. Campanha na RTX 4090 e criterios de promocao

1. Executar geracao e verificacao de massa no CPU; guardar manifesto, hashes
   e estatisticas de operadores. Treino pesado apenas na 4090 Linux.
2. Congelar referencia `regras + Laya + indice + fusao ancorada` e sua
   inferencia completa. Medir score, macro-F1 por classe/nivel, tau, Brier,
   falsas por documento, tempo e pico de VRAM em todos os candidatos.
3. Treinar poucas configuracoes planejadas em ordem: (i) lacunas de deteccao
   se existirem; (ii) verificador/contexto; (iii) borda. Cada uma com
   checkpoint base e semente fixa. Buscar novas sementes so apos ganho
   independente replicado; parar se tres sementes nao melhorarem a pipeline.
4. Promover apenas se o score final e o limite inferior do ganho pareado por
   documento superarem a referencia, `tau` continuar zero, nenhuma classe
   essencial regredir materialmente, e a solucao couber em 24 GB VRAM / 32 GB
   RAM no ambiente offline. Salvar artefato e relatorio por tentativa.
5. Com arquitetura e pesos congelados, ajustar a calibracao em particao
   propria. Avaliar a auditoria final uma vez. Exportar modelo, indices,
   regras, calibrador, manifestos e comando de inferencia reproduzivel.

## 6. Decisao de partida

A primeira rodada **nao** deve ser mais uma busca de sementes do V1. Nos
13 documentos de ajuste, as regras cobrem todas as 96 citacoes com IoU >=0,5,
e o V1 nao acrescenta uma predicao aprovada. O trabalho de maior retorno e
montar ouro novo com politica de anotacao clara, auditar a origem dos IDs do
banco e implementar calibracao final. A 4090 entra quando a ablacao nesse
ouro novo demonstrar uma lacuna aprendivel.
