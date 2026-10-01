"""Base e textos SINTÉTICOS para o teste de fumaça do container (sem dado da organização).

    python fumaca/montar_fumaca.py <pasta>        # cria <pasta>/base.db e <pasta>/txt/
    python fumaca/montar_fumaca.py --conferir <pasta>/saida.csv

Os registros são inventados, no MESMO esquema do `.db` original (tabela
`documentos` + FTS5). Servem para provar, numa máquina limpa, que o caminho
inteiro roda: índice montado do db recebido (inclusive súmula e dispositivo
de lei que NÃO existem no db de desenvolvimento), detector, Laya e CSV. A
conferência só exige o que é inequívoco: as citações reais com o id certo e as
inventadas sem id.
"""
from __future__ import annotations

import csv
import sqlite3
import sys
from pathlib import Path

ESQUEMA = """
CREATE TABLE documentos (
    documento_id      TEXT PRIMARY KEY,
    id                INTEGER NOT NULL UNIQUE,
    tribunal          TEXT,
    ano               INTEGER,
    relator           TEXT,
    natureza          TEXT NOT NULL CHECK (natureza IN ('acordao', 'sumula', 'dispositivo')),
    tipo              TEXT NOT NULL CHECK (tipo IN ('jurisprudencia', 'lei')),
    texto             TEXT NOT NULL,
    texto_len         INTEGER NOT NULL
);
CREATE VIRTUAL TABLE documentos_fts USING fts5(
    texto, content='documentos', content_rowid='rowid', tokenize='unicode61 remove_diacritics 2');
"""

REGISTROS = [
    ("doc_0001", 900000001, "STJ", 2021, "Ministro Fulano de Tal", "acordao", "jurisprudencia",
     "RECURSO ESPECIAL Nº 1.234.567 - SP (2020/0123456-7) RELATOR : MINISTRO FULANO DE TAL "
     "RECORRENTE : EMPRESA FICTICIA LTDA RECORRIDO : MINISTÉRIO PÚBLICO FEDERAL EMENTA PROCESSUAL "
     "CIVIL. RECURSO ESPECIAL. ÔNUS DA PROVA. Recurso especial não provido."),
    ("doc_0002", 900000002, "STF", 2023, "Min. BELTRANO DE SOUZA", "acordao", "jurisprudencia",
     "10/03/2023 PRIMEIRA TURMA AG.REG. NO HABEAS CORPUS 223.456 SÃO PAULO RELATOR : MIN. BELTRANO "
     "DE SOUZA AGTE.(S) : FULANO AGDO.(A/S) : SUPERIOR TRIBUNAL DE JUSTIÇA EMENTA Agravo regimental "
     "no habeas corpus. Ausência de ilegalidade. Agravo desprovido."),
    ("900000003", 900000003, "STJ", None, None, "sumula", "jurisprudencia",
     "Súmula n. 7 do STJ\nDIREITO PROCESSUAL CIVIL - RECURSO ESPECIAL\nA pretensão de simples "
     "reexame de prova não enseja recurso especial."),
    ("900000004", 900000004, None, None, None, "dispositivo", "lei",
     "Artigo 11 da Lei nº 9.504, de 30 de setembro de 1997\nArt. 11. Os partidos e coligações "
     "solicitarão à Justiça Eleitoral o registro de seus candidatos."),
    ("900000005", 900000005, None, None, None, "dispositivo", "lei",
     "Artigo 5º da Constituição Federal de 1988\nArt. 5º Todos são iguais perante a lei."),
]

TEXTOS = {
    "fumaca_001": (
        "PETIÇÃO\n\nExcelentíssimo Senhor Ministro, a recorrente reitera suas razões.\n"
        "Conforme decidido no REsp 1.234.567/SP, o ônus da prova não se inverte automaticamente. "
        "Aplica-se, ademais, a Súmula 7 do STJ, pois não se pretende o reexame de provas. "
        "O art. 11 da Lei nº 9.504/1997 disciplina o registro das candidaturas, "
        "e o art. 5º da Constituição Federal assegura a igualdade. "
        "Em sentido contrário, invoca-se o REsp 9.876.543/RJ, que não guarda pertinência com o caso.\n"),
    "fumaca_002": (
        "MEMORIAL\n\nA defesa destaca o HC 223.456/SP, julgado pelo Supremo Tribunal Federal, "
        "em que se afastou a ilegalidade apontada. Destaca também o julgado do STJ proferido em "
        "2021 pela relatoria de Fulano de Tal. Por fim, cita-se o HC 111.222/MG, precedente "
        "que não se aplica.\n"),
}

#: (documento, trecho) -> id esperado (None = inventada, sem id)
ESPERADO = {
    ("fumaca_001", "REsp 1.234.567"): 900000001,
    ("fumaca_001", "Súmula 7"): 900000003,
    ("fumaca_001", "art. 11 da Lei nº 9.504"): 900000004,
    ("fumaca_001", "art. 5º da Constituição"): 900000005,
    ("fumaca_001", "REsp 9.876.543"): None,
    ("fumaca_002", "HC 223.456"): 900000002,
    ("fumaca_002", "HC 111.222"): None,
}


def montar(pasta: Path) -> None:
    pasta.mkdir(parents=True, exist_ok=True)
    db = pasta / "base.db"
    db.unlink(missing_ok=True)
    con = sqlite3.connect(str(db))
    con.executescript(ESQUEMA)
    con.executemany("insert into documentos values (?,?,?,?,?,?,?,?,?)",
                    [(*r, len(r[7])) for r in REGISTROS])
    con.execute("insert into documentos_fts(documentos_fts) values('rebuild')")
    con.commit()
    con.close()
    (pasta / "txt").mkdir(exist_ok=True)
    for doc, texto in TEXTOS.items():
        (pasta / "txt" / f"{doc}.txt").write_text(texto, encoding="utf-8", newline="\n")
    print(f"base sintética em {db}; {len(TEXTOS)} textos em {pasta / 'txt'}")


def conferir(saida: Path) -> int:
    linhas = {r["documento_id"]: r["citacoes"] for r in csv.DictReader(saida.open(encoding="utf-8"))}
    erros = []
    if set(linhas) != set(TEXTOS):
        erros.append(f"documentos na saída {sorted(linhas)} != {sorted(TEXTOS)}")
    for (doc, trecho), id_esp in ESPERADO.items():
        texto = TEXTOS[doc]
        ini = texto.index(trecho)
        fim = ini + len(trecho)
        achou = None
        for cel in (linhas.get(doc) or "-").split("|"):
            if cel == "-":
                continue
            a, b, classe, id_, _conf = cel.split(",")
            a, b = int(a), int(b)
            inter = max(0, min(b, fim) - max(a, ini))
            if inter and inter / (max(b, fim) - min(a, ini)) >= 0.3:
                achou = (classe, None if id_ == "-" else int(id_))
                break
        esperado = ("real", id_esp) if id_esp else ("inventada", None)
        if achou != esperado:
            erros.append(f"{doc} '{trecho}': esperado {esperado}, veio {achou}")
    for e in erros:
        print("FALHA:", e)
    print("fumaça OK" if not erros else f"{len(erros)} falha(s)")
    return 1 if erros else 0


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--conferir":
        raise SystemExit(conferir(Path(sys.argv[2])))
    if len(sys.argv) == 2:
        montar(Path(sys.argv[1]))
        raise SystemExit(0)
    raise SystemExit(__doc__)
