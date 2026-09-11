"""Abre a metade lacrada do BRACIS — uma vez, e com prova de que foi uma vez.

    python -m solucao.abrir_lacrado --conferir   # o que falta para poder abrir
    python -m solucao.abrir_lacrado --abrir      # a corrida confirmatória

POR QUE ISTO É UM MÓDULO
------------------------
Os 13 acórdãos lacrados valem exatamente uma leitura. Depois dela, qualquer
ajuste feito olhando o resultado — um limiar, um passo do alinhamento, a
política do ensemble — transforma a segunda leitura em desenvolvimento, e não
existe jeito de desfazer. O valor do lacre não está no arquivo: está em nunca
ter sido consultado.

A disciplina não sobrevive à boa intenção. Sobrevive a uma trava que se recusa
a rodar enquanto as premissas não estiverem congeladas, e a um registro que
torna a segunda abertura visível.

O QUE TEM QUE ESTAR CONGELADO ANTES
------------------------------------
Decodificador, alinhamento, regras, ensemble e normalização — em
`congelamento.json`, com o commit em que foram fixados. Se qualquer arquivo
listado ali mudou depois desse commit, a corrida é recusada: o que seria
medido não é o que foi congelado.

E a árvore precisa estar limpa. Um número confirmatório medido em árvore suja
não é confirmatório; é uma anedota com casas decimais.

O QUE SAI, E O QUE NÃO SAI
---------------------------
Sai **agregado**: recall, precisão, F1, por classe, número de extras, número
de perdidos — para os cinco sistemas, sobre exatamente as mesmas citações,
com a mesma normalização e o mesmo IoU.

**Não sai exemplo errado.** Ler os erros de um conjunto confirmatório é como
ele deixa de ser confirmatório: a próxima ideia de conserto vem deles, e aí o
número já era desenvolvimento. Os exemplos ficam gravados no arquivo de saída,
para depois — quando o número já estiver escrito e não puder mais ser
influenciado por eles.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

AQUI = Path(__file__).resolve().parent
DESAFIO = AQUI.parent
RAIZ = DESAFIO.parent  # o repositorio do TCC quando o braco vive dentro dele; fora, so DESAFIO importa

sys.path.insert(0, str(AQUI))
sys.path.insert(0, str(RAIZ))

CONGELAMENTO = DESAFIO / "congelamento.json"
REGISTRO_DE_ABERTURA = DESAFIO / "aberturas_do_lacrado.jsonl"

#: O que precisa estar congelado. Mudou depois do commit do congelamento?
#: Então o que se mediria não é o que se congelou.
SOB_CONGELAMENTO = (
    "solucao/alinhar.py",
    "solucao/extrair.py",
    "solucao/classificar.py",
    "solucao/uniao.py",
    "solucao/particao.py",
)

#: Onde esses arquivos viviam no commit do congelamento (o desafio era uma
#: pasta do TCC, `dataset_brasileiro/desafio_bracis/`; em 2026-09-11 virou o
#: braco `bracis/` na raiz). O lacre compara CONTEUDO, nao caminho: o blob do
#: commit congelado no caminho antigo contra o arquivo de hoje. Sem o commit no
#: repositorio (o braco publicado sozinho), vale o bloco
#: `reorganizacao_2026-09-11.sha256_lf` do `congelamento.json`.
CAMINHO_NO_CONGELAMENTO = {c: "dataset_brasileiro/desafio_bracis/" + c for c in SOB_CONGELAMENTO}

#: `avaliar_transformer.py` saiu desta lista de proposito. `uniao.py` monta as
#: previsoes com `carregar_previsoes(...)`, que le o cache de inferencia, e nao
#: importa `avaliar_transformer` em lugar nenhum -- conferido. Mante-lo aqui
#: fazia o portao recusar a corrida por causa de um arquivo fora do caminho
#: confirmatorio, e portao que recusa por motivo irrelevante ensina quem o le a
#: contorna-lo. A lista tem que ser exatamente o que altera o numero.


def _git(*args: str) -> str:
    return subprocess.run(["git", *args], cwd=DESAFIO, capture_output=True,
                          text=True).stdout.strip()


def _sha256_lf(dados: bytes) -> str:
    return hashlib.sha256(dados.replace(b"\r\n", b"\n")).hexdigest()


def _ler_jsonl(caminho: Path) -> list[dict]:
    """Quebra só em LF (nunca `splitlines()`, que parte em U+2028/U+2029)."""
    texto = caminho.read_text(encoding="utf-8")
    return [json.loads(l) for l in texto.split("\n") if l.strip()]


def _mudou_desde_o_congelamento(cong: dict, commit: str) -> list[str]:
    """Os arquivos sob congelamento têm o MESMO conteúdo do commit congelado?

    Duas vias, na ordem: (1) o blob do commit, no caminho da época, quando o
    commit existe neste repositório; (2) os sha256 (LF) gravados no
    `congelamento.json` na reorganização, quando o braço vive sozinho. Um
    arquivo que não dá para verificar por nenhuma das duas é impedimento — o
    lacre não pode depender de boa vontade.
    """
    faltas: list[str] = []
    tem_commit = subprocess.run(["git", "cat-file", "-e", f"{commit}^{{commit}}"], cwd=DESAFIO,
                                capture_output=True).returncode == 0
    gravados = (cong.get("reorganizacao_2026-09-11") or {}).get("sha256_lf") or {}
    for caminho in SOB_CONGELAMENTO:
        atual = _sha256_lf((DESAFIO / caminho).read_bytes())
        if tem_commit:
            blob = subprocess.run(["git", "show", f"{commit}:{CAMINHO_NO_CONGELAMENTO[caminho]}"], cwd=DESAFIO,
                                  capture_output=True)
            if blob.returncode != 0:
                faltas.append(f"{caminho}: sem blob em {commit[:8]} ({CAMINHO_NO_CONGELAMENTO[caminho]})")
            elif _sha256_lf(blob.stdout) != atual:
                faltas.append(f"{caminho} mudou depois do congelamento {commit[:8]}")
        elif caminho in gravados:
            if gravados[caminho] != atual:
                faltas.append(f"{caminho} difere do sha256 gravado no congelamento")
        else:
            faltas.append(f"{caminho}: sem commit {commit[:8]} neste repositório e sem sha256 gravado — "
                          f"não verificável")
    return faltas


def _impedimentos() -> list[str]:
    """Tudo que falta para a corrida ser confirmatória. Vazio = pode abrir."""
    faltas: list[str] = []

    if not CONGELAMENTO.exists():
        faltas.append(
            f"{CONGELAMENTO.name} não existe — decodificador, alinhamento, "
            f"regras, ensemble e normalização precisam estar fixados antes")
        return faltas

    d = json.loads(CONGELAMENTO.read_text(encoding="utf-8"))
    for chave in ("alinhamento", "ensemble", "normalizacao", "commit"):
        if chave not in d:
            faltas.append(f"congelamento sem `{chave}`")
    commit = d.get("commit")

    sujo = _git("status", "--porcelain")
    if sujo:
        faltas.append(f"árvore suja ({len(sujo.split(chr(10)))} arquivos) — "
                      f"um número confirmatório medido assim não é confirmatório")

    if commit:
        faltas.extend(_mudou_desde_o_congelamento(d, commit))

    if REGISTRO_DE_ABERTURA.exists():
        # Leitor canônico: `splitlines()` quebra em U+2028/U+2029, e uma linha
        # partida faria o registro de aberturas mentir **para baixo** —
        # exatamente o erro que este arquivo existe para tornar impossível.
        n = len(_ler_jsonl(REGISTRO_DE_ABERTURA))
        if n:
            faltas.append(
                f"a metade lacrada JÁ FOI ABERTA {n}x — ver "
                f"{REGISTRO_DE_ABERTURA.name}. A segunda leitura não é "
                f"confirmatória, e não há como fazer com que seja")
    return faltas


def _registrar_abertura(resumo: dict) -> None:
    """Append-only. É o que torna a segunda abertura visível."""
    linha = {
        "quando": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "commit": _git("rev-parse", "HEAD"),
        "congelamento": json.loads(
            CONGELAMENTO.read_text(encoding="utf-8")).get("commit"),
        "sha256_do_resultado": hashlib.sha256(
            json.dumps(resumo, sort_keys=True).encode()).hexdigest()[:16],
    }
    with REGISTRO_DE_ABERTURA.open("a", encoding="utf-8") as f:
        f.write(json.dumps(linha, ensure_ascii=False) + "\n")


#: Exatamente o que sai da corrida confirmatória. Lista fechada, e não um
#: filtro do tipo `{k: m[k] for k in ... if k in m}`: aquele silencia a chave
#: que não existe, e foi assim que a primeira versão deste arquivo teria
#: gravado um resultado sem precisão nem F1 sem ninguém notar. `_achados` e
#: `_perdidos` ficam de fora de propósito — são os exemplos errados, e lê-los
#: é como um conjunto confirmatório deixa de ser confirmatório.
AGREGADOS = (
    "recall",
    "precisao_contra_gabarito_nao_exaustivo",
    "f1",
    "vp", "fp", "fn",
    "vazamento_char", "vazamento_char_juris", "vazamento_doc",
    "overmask_char", "fracao_texto_removido",
    "n_spans_emitidos", "spans_sem_ouro_nenhum", "docs_contaminados",
    "recall_por_classe",
    "tau",
)


def _agregado(m: dict) -> dict:
    """Falha alto se a métrica sumiu, em vez de gravar um resultado incompleto."""
    faltando = [k for k in AGREGADOS if k not in m]
    if faltando:
        raise SystemExit(
            f"a corrida confirmatória não pode gravar sem {faltando}. "
            f"`medir_politica` mudou de contrato e este arquivo não soube; "
            f"conserte ANTES de abrir — não há segunda leitura.")
    return {k: m[k] for k in AGREGADOS}


def abrir(checkpoint: str) -> dict:
    """A corrida confirmatória: as seis políticas, com o τ vindo do congelamento.

    DUAS COISAS QUE ESTAVAM ERRADAS AQUI
    ------------------------------------
    A primeira versão chamava `uniao.medir()`, que devolve recall, exclusivos
    e contagem de spans — e **não** devolve precisão, F1, vazamento nem
    overmask. Ela confirmaria a conclusão sobre os exclusivos do transformer e
    deixaria de fora o F1 que elege a política publicada. Não há segunda
    leitura para consertar isso depois.

    A segunda é pior e mais silenciosa: `uniao.tabela()` varre a grade de τ na
    parte que recebe e fica com o τ de melhor F1. Chamada com
    ``parte="lacrado"``, ela **escolheria o hiperparâmetro na metade lacrada** —
    e a metade lacrada teria virado conjunto de desenvolvimento no ato de ser
    aberta. O τ vem do `congelamento.json`, medido na metade AJUSTE, e é usado
    como está mesmo que outro valor desse um número melhor aqui.
    """
    from uniao import POLITICAS, medir_politica, montar

    cong = json.loads(CONGELAMENTO.read_text(encoding="utf-8"))
    tau = cong["ensemble"]["tau_do_gate_de_confianca"]
    decod = cong["ensemble"].get("decodificador", "desduplica")

    dados = montar(checkpoint, "lacrado", decod)
    medidas = {pol: medir_politica(dados, pol, tau if pol == "RULES+CONF" else 0.0)
               for pol in POLITICAS}
    resumo = {
        "parte": "lacrado",
        "checkpoint": checkpoint,
        "tau_congelado": tau,
        "decodificador": decod,
        "politica_publicada": cong["ensemble"].get("politica_publicada"),
        "n_documentos": len(dados),
        "politicas": {pol: _agregado(m) for pol, m in medidas.items()},
    }
    r = {"medidas": medidas}
    _registrar_abertura(resumo)
    (DESAFIO / "resultado_lacrado.json").write_text(
        json.dumps({"resumo": resumo, "bruto": r}, ensure_ascii=False, indent=1),
        encoding="utf-8")
    return resumo


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--abrir", action="store_true",
                    help="roda a corrida confirmatória; irreversível")
    ap.add_argument("--checkpoint",
                    default="legal-bert-ptbr__r1_v1_tamanho_de_controle")
    a = ap.parse_args()

    faltas = _impedimentos()
    if faltas:
        print("A metade lacrada NÃO pode ser aberta ainda:\n")
        for f in faltas:
            print(f"  - {f}")
        print("\nEnquanto isso, a metade AJUSTE responde tudo que é de "
              "desenvolvimento.")
        return 1

    if not a.abrir:
        print("Tudo congelado. `--abrir` roda a corrida confirmatória — "
              "uma vez, e fica registrado.")
        return 0

    resumo = abrir(a.checkpoint)
    print(json.dumps(resumo, ensure_ascii=False, indent=1))
    print("\nRegistrado em", REGISTRO_DE_ABERTURA.name,
          "— a partir daqui, esta metade não mede mais nada.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
