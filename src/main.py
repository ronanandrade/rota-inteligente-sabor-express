"""Ponto de entrada: lê o mapa, compara as buscas, agrupa e grava os resultados.

Rode a partir da raiz do repositório:

    python src/main.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))

import pandas as pd

from agrupamento import (
    agrupar_dbscan,
    agrupar_kmeans,
    avaliar_ks,
    grupos_do_kmeans,
    nomear_entregadores,
    tabela_clusters,
)
from avaliacao import (
    comparar_buscas,
    comparar_criterios,
    folga_da_heuristica,
    metricas_frota,
    pares_de_teste,
    reducao_percentual,
    resumo_buscas,
    tabela_rotas,
)
from grafo import Grafo
from rotas import (
    dividir_em_blocos,
    ordem_de_chegada,
    pedidos_por_parada,
    rota_ordem_fixa,
    rota_vizinho_mais_proximo,
)
from visualizacao import (
    desenhar_clusters,
    desenhar_comparacao_busca,
    desenhar_comparacao_rotas,
    desenhar_dbscan,
    desenhar_exemplo,
    desenhar_grafo,
    desenhar_qualidade_clusters,
    desenhar_rotas,
)

K_FROTA = 3
REPETICOES_TEMPO = 12

MANUAL = "Manual: 1 entregador, ordem de chegada"
CHEGADA = "Divisão por chegada: 3 entregadores"
KMEANS_CHEGADA = "K-Means + ordem de chegada"
PROPOSTA = "K-Means + vizinho mais próximo + A*"


def _fmt(valor: float, casas: int = 2) -> str:
    return f"{valor:.{casas}f}".replace(".", ",")


def _md_tabela(df: pd.DataFrame, casas: dict[str, int] | None = None) -> str:
    casas = casas or {}
    colunas = list(df.columns)
    linhas = ["| " + " | ".join(colunas) + " |", "| " + " | ".join("---" for _ in colunas) + " |"]
    for row in df.itertuples(index=False):
        celulas = []
        for coluna, valor in zip(colunas, row):
            if isinstance(valor, float):
                if valor != valor:
                    celulas.append("não se aplica")
                else:
                    celulas.append(_fmt(valor, casas.get(coluna, 2)))
            else:
                celulas.append(str(valor))
        linhas.append("| " + " | ".join(celulas) + " |")
    return "\n".join(linhas)


def main() -> None:
    pasta_data = RAIZ / "data"
    pasta_out = RAIZ / "outputs"
    pasta_out.mkdir(parents=True, exist_ok=True)

    grafo = Grafo.carregar(pasta_data)
    pedidos = pd.read_csv(pasta_data / "pedidos.csv")
    contagem = pedidos_por_parada(pedidos)
    chegada = ordem_de_chegada(pedidos)

    print("Comparando A*, Dijkstra, BFS e DFS...")
    pares = pares_de_teste(grafo)
    detalhes = comparar_buscas(grafo, pares, repeticoes=REPETICOES_TEMPO)
    resumo = resumo_buscas(detalhes)
    criterios = comparar_criterios(detalhes)
    folga = folga_da_heuristica(grafo, pares)
    if folga < -1e-6:
        raise RuntimeError(f"Heurística superestimou o custo (folga {folga}).")

    print("Agrupando as paradas do almoço...")
    curva = avaliar_ks(grafo, chegada, contagem)
    kmeans = agrupar_kmeans(grafo, chegada, contagem, k=K_FROTA)
    nomes = nomear_entregadores(grafo, kmeans)
    grupos = grupos_do_kmeans(kmeans, nomes)
    tabela_grupo = tabela_clusters(grafo, kmeans, nomes, pedidos)
    dbscans = [
        agrupar_dbscan(grafo, chegada, percentil_eps=50, min_samples=3),
        agrupar_dbscan(grafo, chegada, percentil_eps=80, min_samples=2),
    ]

    print("Montando as rotas...")
    posicao = {no: i for i, no in enumerate(chegada)}
    rotas: list = []
    rotas.append(rota_ordem_fixa(grafo, MANUAL, "Entregador único", chegada, contagem))
    for i, bloco in enumerate(dividir_em_blocos(chegada, K_FROTA), start=1):
        rotas.append(rota_ordem_fixa(grafo, CHEGADA, f"Entregador {i}", bloco, contagem))
    for entregador, paradas in grupos.items():
        ordenadas = sorted(paradas, key=lambda no: posicao[no])
        rotas.append(rota_ordem_fixa(grafo, KMEANS_CHEGADA, entregador, ordenadas, contagem))
    for entregador, paradas in grupos.items():
        rotas.append(rota_vizinho_mais_proximo(grafo, PROPOSTA, entregador, paradas, contagem))

    por_estrategia = []
    for nome in (MANUAL, CHEGADA, KMEANS_CHEGADA, PROPOSTA):
        por_estrategia.append(metricas_frota([r for r in rotas if r.estrategia == nome]))
    metricas = pd.DataFrame([m.como_dict() for m in por_estrategia])
    base_manual = por_estrategia[0]
    base_chegada = por_estrategia[1]
    proposta = por_estrategia[3]
    melhorias = {
        "vs_manual_distancia_pct": reducao_percentual(proposta.distancia_total_km, base_manual.distancia_total_km),
        "vs_manual_tempo_pct": reducao_percentual(proposta.tempo_total_min, base_manual.tempo_total_min),
        "vs_manual_makespan_pct": reducao_percentual(proposta.makespan_min, base_manual.makespan_min),
        "vs_manual_espera_pct": reducao_percentual(proposta.tempo_medio_entrega_min, base_manual.tempo_medio_entrega_min),
        "vs_chegada_distancia_pct": reducao_percentual(proposta.distancia_total_km, base_chegada.distancia_total_km),
        "vs_chegada_tempo_pct": reducao_percentual(proposta.tempo_total_min, base_chegada.tempo_total_min),
        "vs_chegada_makespan_pct": reducao_percentual(proposta.makespan_min, base_chegada.makespan_min),
        "vs_chegada_espera_pct": reducao_percentual(proposta.tempo_medio_entrega_min, base_chegada.tempo_medio_entrega_min),
    }

    # Exemplo didático: o bairro mais demorado a partir da cozinha.
    a_partir_da_cozinha = detalhes[
        (detalhes["origem"] == grafo.deposito) & (detalhes["algoritmo"] == "Dijkstra") & (detalhes["criterio"] == "tempo")
    ]
    destino_exemplo = a_partir_da_cozinha.loc[a_partir_da_cozinha["tempo_min"].idxmax(), "destino"]
    exemplo = detalhes[(detalhes["origem"] == grafo.deposito) & (detalhes["destino"] == destino_exemplo)]
    caminhos = {}
    titulos_exemplo = {}
    for nome in ("A*", "Dijkstra", "BFS", "DFS"):
        linha = exemplo[exemplo["algoritmo"] == nome].iloc[0]
        # A* e Dijkstra aparecem nos dois critérios; para o desenho usamos o tempo.
        if nome in ("A*", "Dijkstra"):
            linha = exemplo[(exemplo["algoritmo"] == nome) & (exemplo["criterio"] == "tempo")].iloc[0]
        caminhos[nome] = linha["caminho"].split(" > ")
        titulos_exemplo[nome] = f"{nome}: {linha.tempo_min:.1f} min, {int(linha.nos_expandidos)} nós"

    print("Gerando figuras...")
    desenhar_grafo(grafo, pasta_out / "grafo_cidade.png")
    desenhar_clusters(grafo, tabela_grupo, pasta_out / "mapa_clusters.png", "Paradas do almoço agrupadas com K-Means (k = 3)")
    desenhar_dbscan(grafo, dbscans, chegada, pasta_out / "mapa_dbscan.png")
    desenhar_rotas(grafo, [r for r in rotas if r.estrategia == PROPOSTA], pasta_out / "rotas_entregadores.png")
    desenhar_exemplo(grafo, caminhos, destino_exemplo, pasta_out / "exemplo_busca.png", titulos_exemplo)
    desenhar_comparacao_busca(resumo, pasta_out / "comparacao_busca.png")
    desenhar_comparacao_rotas(metricas, pasta_out / "comparacao_rotas.png")
    desenhar_qualidade_clusters(curva, K_FROTA, pasta_out / "qualidade_clusters.png")

    detalhes.to_csv(pasta_out / "resultados_busca.csv", index=False)
    resumo.to_csv(pasta_out / "resultados_busca_resumo.csv", index=False)
    metricas.to_csv(pasta_out / "resultados_rotas.csv", index=False)
    tabela_grupo.to_csv(pasta_out / "resultados_clusters.csv", index=False)
    tabela_rotas(rotas, grafo, contagem).to_csv(pasta_out / "resultados_paradas.csv", index=False)
    pd.DataFrame(
        [
            {
                "k": item.k,
                "inercia": item.inercia,
                "silhueta": item.silhueta,
            }
            for item in curva
        ]
    ).to_csv(pasta_out / "resultados_kmeans_k.csv", index=False)
    pd.DataFrame(
        [
            {
                "entregador": rota.entregador,
                "estrategia": rota.estrategia,
                "paradas": rota.n_paradas,
                "pedidos": rota.pedidos,
                "distancia_km": rota.distancia_km,
                "tempo_min": rota.tempo_min,
                "nos_expandidos": rota.nos_expandidos,
                "sequencia": " > ".join(grafo.nome[no] for no in rota.paradas),
            }
            for rota in rotas
        ]
    ).to_csv(pasta_out / "resultados_entregadores.csv", index=False)

    resumo_tempo = resumo[resumo["criterio"].isin(["tempo", "nao_ponderado"])].copy()
    exemplo_tabela = exemplo[exemplo["criterio"].isin(["tempo", "nao_ponderado"])][
        ["algoritmo", "criterio", "tempo_min", "distancia_km", "saltos", "nos_expandidos", "runtime_ms"]
    ]
    dbscan_tabela = pd.DataFrame(
        [
            {
                "eps_km": item.eps,
                "min_samples": item.min_samples,
                "clusters": item.n_clusters,
                "ruido": item.n_ruido,
                "silhueta": item.silhueta if item.silhueta is not None else float("nan"),
            }
            for item in dbscans
        ]
    )

    numeros = {
        "nos": int(len(grafo.nos)),
        "arestas": int(len(grafo.arestas)),
        "pedidos": int(len(pedidos)),
        "paradas": int(len(chegada)),
        "v_max_kmh": grafo.v_max,
        "pares": int(len(pares)),
        "folga_heuristica_min": folga,
        "k": K_FROTA,
        "inercia": kmeans.inercia,
        "silhueta": kmeans.silhueta,
        "criterios": criterios,
        "melhorias": melhorias,
        "destino_exemplo": destino_exemplo,
        "destino_exemplo_nome": grafo.nome[destino_exemplo],
        "dbscan": [
            {
                "eps_km": item.eps,
                "min_samples": item.min_samples,
                "clusters": item.n_clusters,
                "ruido": item.n_ruido,
                "silhueta": item.silhueta,
            }
            for item in dbscans
        ],
        "curva_k": [{"k": item.k, "inercia": item.inercia, "silhueta": item.silhueta} for item in curva],
    }
    (pasta_out / "metricas.json").write_text(json.dumps(numeros, indent=2, ensure_ascii=False), encoding="utf-8")

    partes = [
        "# Resultados gerados",
        "",
        f"Mapa com {len(grafo.nos)} nós e {len(grafo.arestas)} ruas. "
        f"Pico do almoço: {len(pedidos)} pedidos em {len(chegada)} paradas. "
        f"Velocidade máxima do mapa: {_fmt(grafo.v_max)} km/h. "
        f"Folga mínima da heurística (custo ótimo − h): {_fmt(folga, 4)} min.",
        "",
        "## Busca",
        "",
        _md_tabela(
            resumo_tempo,
            {"tempo_medio_min": 3, "distancia_media_km": 3, "saltos_medios": 2, "nos_expandidos_medios": 2, "runtime_mediano_ms": 4},
        ),
        "",
        f"Em {criterios['caminhos_diferentes']} de {criterios['pares']} pares "
        f"({_fmt(criterios['percentual'])}%), o caminho de menor tempo não é o de menor distância. "
        f"A folga média de distância é {_fmt(criterios['folga_media_km'], 3)} km e a economia média de tempo "
        f"é {_fmt(criterios['economia_media_min'], 3)} min.",
        "",
        f"## Exemplo: cozinha até {grafo.nome[destino_exemplo]}",
        "",
        _md_tabela(exemplo_tabela, {"tempo_min": 3, "distancia_km": 3, "runtime_ms": 4}),
        "",
        "## K-Means",
        "",
        f"k = {K_FROTA}, inércia = {_fmt(kmeans.inercia, 3)}, silhueta = {_fmt(kmeans.silhueta, 3)}.",
        "",
        _md_tabela(pd.DataFrame(numeros["curva_k"]), {"inercia": 3, "silhueta": 3}),
        "",
        "## DBSCAN",
        "",
        _md_tabela(dbscan_tabela, {"eps_km": 3, "silhueta": 3}),
        "",
        "## Rotas",
        "",
        _md_tabela(
            metricas.drop(columns=[]),
            {
                "distancia_total_km": 2,
                "tempo_total_min": 2,
                "makespan_min": 2,
                "tempo_medio_entrega_min": 2,
            },
        ),
        "",
        "Redução da proposta em relação à rota manual de um entregador: "
        f"distância {_fmt(melhorias['vs_manual_distancia_pct'])}%, "
        f"tempo de frota {_fmt(melhorias['vs_manual_tempo_pct'])}%, "
        f"makespan {_fmt(melhorias['vs_manual_makespan_pct'])}%, "
        f"espera média {_fmt(melhorias['vs_manual_espera_pct'])}%.",
        "",
        "Redução da proposta em relação à divisão por ordem de chegada (mesma frota de 3): "
        f"distância {_fmt(melhorias['vs_chegada_distancia_pct'])}%, "
        f"tempo de frota {_fmt(melhorias['vs_chegada_tempo_pct'])}%, "
        f"makespan {_fmt(melhorias['vs_chegada_makespan_pct'])}%, "
        f"espera média {_fmt(melhorias['vs_chegada_espera_pct'])}%.",
        "",
    ]
    (pasta_out / "resultados.md").write_text("\n".join(partes), encoding="utf-8")

    print()
    print(f"Nós: {len(grafo.nos)} | arestas: {len(grafo.arestas)} | pedidos: {len(pedidos)} | paradas: {len(chegada)}")
    print(f"Heurística admissível. Folga mínima: {folga:.4f} min. v_max = {grafo.v_max:.2f} km/h")
    print(f"K-Means k={K_FROTA}: inércia={kmeans.inercia:.3f}, silhueta={kmeans.silhueta:.3f}")
    print(f"DBSCAN: " + " | ".join(f"eps={item.eps:.2f} -> {item.n_clusters} grupos, {item.n_ruido} ruído" for item in dbscans))
    print(metricas.to_string(index=False))
    print(
        "Melhora vs manual: "
        f"dist {melhorias['vs_manual_distancia_pct']:.1f}% | "
        f"tempo {melhorias['vs_manual_tempo_pct']:.1f}% | "
        f"makespan {melhorias['vs_manual_makespan_pct']:.1f}% | "
        f"espera {melhorias['vs_manual_espera_pct']:.1f}%"
    )
    print(
        "Melhora vs divisão por chegada: "
        f"dist {melhorias['vs_chegada_distancia_pct']:.1f}% | "
        f"tempo {melhorias['vs_chegada_tempo_pct']:.1f}% | "
        f"makespan {melhorias['vs_chegada_makespan_pct']:.1f}% | "
        f"espera {melhorias['vs_chegada_espera_pct']:.1f}%"
    )
    print(f"Exemplo: {grafo.nome[destino_exemplo]}")
    print(f"Figuras e tabelas em {pasta_out}")


if __name__ == "__main__":
    main()
