"""Gera o mapa sintético do centro de Aurélia e os pedidos do pico de almoço.

A cidade é fictícia. Os nomes de bairros e ruas são típicos do Brasil, mas as
coordenadas foram inventadas. A semente 42 deixa o mapa reproduzível: rodar
este arquivo de novo recria os mesmos CSVs.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

SEMENTE = 42
N_COLUNAS = 6
N_LINHAS = 6
ESPACAMENTO_KM = 0.85
# Cruzamento das duas avenidas, onde fica a cozinha.
LINHA_AVENIDA = 2
COLUNA_AVENIDA = 3

NOMES = [
    ["Glicério", "Cambuci", "Aclimação", "Liberdade", "Vila Mariana", "Mooca"],
    ["Brás", "São José", "Bom Jesus", "Santa Luzia", "Jardim América", "Tatuapé"],
    ["Vila Esperança", "Mercado Municipal", "Praça da Sé", "Cozinha Central", "Rua das Flores", "Vila Nova"],
    ["República", "Anhangabaú", "Largo do Rosário", "Rua do Comércio", "Bairro Alto", "Santa Cecília"],
    ["Canindé", "Parque Municipal", "Santa Ifigênia", "Estação Central", "Bela Vista", "Consolação"],
    ["Barra Funda", "Higienópolis", "Campos Elíseos", "Vila Buarque", "Santana", "Pari"],
]

TIPOS_ESPECIAIS = {
    "Cozinha Central": "deposito",
    "Praça da Sé": "praca",
    "Largo do Rosário": "praca",
    "Parque Municipal": "praca",
    "Mercado Municipal": "ponto",
    "Estação Central": "ponto",
}

RUAS = [
    "Rua das Palmeiras",
    "Rua da Matriz",
    "Rua São João",
    "Rua do Mercado",
    "Rua Sete de Setembro",
    "Rua Quinze de Novembro",
    "Rua Boa Vista",
    "Rua das Acácias",
    "Rua do Sol",
    "Rua Santa Rita",
    "Rua do Lago",
    "Rua Nova",
    "Rua do Seminário",
    "Rua da Concórdia",
    "Rua São Pedro",
    "Rua das Hortênsias",
    "Rua do Rosário",
    "Rua Benjamin Constant",
    "Rua Tiradentes",
    "Rua Dom Pedro II",
    "Rua da Alfândega",
    "Rua do Ouvidor",
    "Rua Direita",
    "Rua da Quitanda",
    "Rua São Bento",
    "Rua do Carmo",
    "Rua da Conceição",
    "Rua Marechal Deodoro",
    "Rua Floriano Peixoto",
    "Rua das Laranjeiras",
    "Rua do Bosque",
    "Rua Santa Clara",
    "Rua do Príncipe",
    "Rua São Francisco",
    "Rua do Horto",
    "Rua das Violetas",
    "Rua do Cruzeiro",
    "Rua da Esperança",
    "Rua Porto Alegre",
    "Rua Recife",
    "Rua Bahia",
    "Rua Ceará",
    "Travessa do Rosário",
    "Travessa da Estação",
    "Travessa das Flores",
    "Travessa do Mercado",
    "Rua do Girassol",
    "Rua das Magnólias",
    "Rua do Bosque Alto",
    "Rua das Camélias",
]

CLIENTES = [
    "Ana Souza",
    "Bruno Lima",
    "Camila Rocha",
    "Diego Alves",
    "Eduarda Pires",
    "Felipe Nogueira",
    "Gabriela Martins",
    "Henrique Dias",
    "Isabela Ferreira",
    "João Pedro Costa",
    "Larissa Mendes",
    "Marcos Vieira",
    "Natália Cardoso",
    "Otávio Ramos",
    "Patrícia Teixeira",
    "Rafael Moreira",
    "Sara Barbosa",
    "Thiago Correia",
    "Vanessa Lopes",
    "Wagner Araújo",
    "Yasmin Duarte",
    "Caio Monteiro",
    "Beatriz Campos",
    "Daniel Freitas",
    "Fernanda Ribeiro",
    "Gustavo Cunha",
    "Helena Azevedo",
    "Igor Batista",
]


def _id_no(linha: int, coluna: int) -> str:
    return f"n{linha * N_COLUNAS + coluna:02d}"


def gerar_nos(rng: np.random.Generator) -> pd.DataFrame:
    registros = []
    for linha in range(N_LINHAS):
        for coluna in range(N_COLUNAS):
            nome = NOMES[linha][coluna]
            # Um leve deslocamento tira o aspecto de grade perfeita, sem
            # mudar quem é vizinho de quem.
            x = coluna * ESPACAMENTO_KM + float(rng.uniform(-0.06, 0.06))
            y = linha * ESPACAMENTO_KM + float(rng.uniform(-0.06, 0.06))
            registros.append(
                {
                    "id": _id_no(linha, coluna),
                    "nome": nome,
                    "tipo": TIPOS_ESPECIAIS.get(nome, "bairro"),
                    "linha": linha,
                    "coluna": coluna,
                    "x_km": round(x, 6),
                    "y_km": round(y, 6),
                }
            )
    return pd.DataFrame(registros)


def gerar_arestas(nos: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    coord = {row.id: (row.x_km, row.y_km) for row in nos.itertuples(index=False)}
    grade = {(row.linha, row.coluna): row.id for row in nos.itertuples(index=False)}
    ligacoes = []

    for linha in range(N_LINHAS):
        for coluna in range(N_COLUNAS):
            origem = grade[(linha, coluna)]
            if coluna + 1 < N_COLUNAS:
                destino = grade[(linha, coluna + 1)]
                tipo = "avenida" if linha == LINHA_AVENIDA else "rua"
                ligacoes.append((origem, destino, tipo, "Avenida Central" if tipo == "avenida" else None))
            if linha + 1 < N_LINHAS:
                destino = grade[(linha + 1, coluna)]
                tipo = "avenida" if coluna == COLUNA_AVENIDA else "rua"
                nome = "Avenida Brasil" if tipo == "avenida" else None
                ligacoes.append((origem, destino, tipo, nome))

    ruas_locais = np.array(RUAS, dtype=object)
    rng.shuffle(ruas_locais)
    indice_rua = 0
    registros = []
    for origem, destino, tipo, nome_fixo in ligacoes:
        x1, y1 = coord[origem]
        x2, y2 = coord[destino]
        euclidiana = float(np.hypot(x1 - x2, y1 - y2))
        if tipo == "avenida":
            # Avenida mais reta e mais rápida: no pico, é por ela que o
            # tempo mínimo deixa de ser o mesmo que a menor distância.
            fator = 1.04 + 0.08 * float(rng.random())
            velocidade = 36.0 + 6.0 * float(rng.random())
            nome = nome_fixo
        else:
            fator = 1.22 + 0.18 * float(rng.random())
            velocidade = 15.0 + 5.0 * float(rng.random())
            nome = str(ruas_locais[indice_rua % len(ruas_locais)])
            indice_rua += 1
        distancia = round(euclidiana * fator, 6)
        velocidade = round(velocidade, 4)
        tempo = round(distancia / velocidade * 60.0, 6)
        a, b = sorted((origem, destino))
        registros.append(
            {
                "origem": a,
                "destino": b,
                "distancia_km": distancia,
                "tempo_min": tempo,
                "velocidade_kmh": velocidade,
                "tipo_via": tipo,
                "nome_rua": nome,
            }
        )
    return pd.DataFrame(registros)


def gerar_pedidos(nos: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    deposito = nos.loc[nos["tipo"] == "deposito", "id"].iloc[0]
    candidatos = nos.loc[nos["id"] != deposito, "id"].tolist()
    # 18 paradas distintas e mais 10 pedidos repetidos em algumas delas.
    paradas = [str(item) for item in rng.choice(candidatos, size=18, replace=False)]
    extras = [str(item) for item in rng.choice(paradas, size=10, replace=True)]
    sequencia = np.array(paradas + extras, dtype=object)
    rng.shuffle(sequencia)

    nomes = {row.id: row.nome for row in nos.itertuples(index=False)}
    clientes = np.array(CLIENTES, dtype=object)
    rng.shuffle(clientes)
    minuto = 11 * 60 + 15
    registros = []
    for i, id_no in enumerate(sequencia):
        if i > 0:
            minuto += int(rng.integers(2, 5))
        registros.append(
            {
                "id_pedido": f"p{i + 1:02d}",
                "id_no": id_no,
                "bairro": nomes[id_no],
                "cliente": str(clientes[i % len(clientes)]),
                "horario": f"{minuto // 60:02d}:{minuto % 60:02d}",
                "itens": int(rng.integers(1, 5)),
            }
        )
    return pd.DataFrame(registros)


def gerar(pasta_data: Path) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    pasta_data.mkdir(parents=True, exist_ok=True)
    rng_mapa = np.random.default_rng(SEMENTE)
    rng_pedidos = np.random.default_rng(SEMENTE)
    nos = gerar_nos(rng_mapa)
    arestas = gerar_arestas(nos, rng_mapa)
    pedidos = gerar_pedidos(nos, rng_pedidos)
    nos.to_csv(pasta_data / "nos.csv", index=False)
    arestas.to_csv(pasta_data / "arestas.csv", index=False)
    pedidos.to_csv(pasta_data / "pedidos.csv", index=False)
    return nos, arestas, pedidos


if __name__ == "__main__":
    pasta = Path(__file__).resolve().parents[1] / "data"
    nos, arestas, pedidos = gerar(pasta)
    print(f"Nós: {len(nos)}")
    print(f"Arestas: {len(arestas)}")
    print(f"Pedidos: {len(pedidos)}")
    print(f"Paradas distintas: {pedidos['id_no'].nunique()}")
    print(f"Avenidas: {(arestas['tipo_via'] == 'avenida').sum()}")
    print(f"Velocidade máxima: {arestas['velocidade_kmh'].max():.2f} km/h")
    print(f"Arquivos em {pasta}")
