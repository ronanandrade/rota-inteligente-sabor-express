"""Métricas das buscas e das rotas, e a comparação com a linha de base."""

from __future__ import annotations

import statistics
from dataclasses import dataclass

import numpy as np
import pandas as pd

from busca import BUSCAS, ResultadoBusca, a_estrela, dijkstra
from grafo import Grafo
from rotas import Rota


def reducao_percentual(novo: float, base: float) -> float:
    """Quanto o valor novo caiu em relação à base. Positivo significa melhora."""
    if base == 0:
        return 0.0
    return (base - novo) / base * 100.0


@dataclass
class MetricasFrota:
    estrategia: str
    entregadores: int
    paradas: int
    pedidos: int
    distancia_total_km: float
    tempo_total_min: float
    makespan_min: float
    tempo_medio_entrega_min: float
    nos_expandidos: int

    def como_dict(self) -> dict:
        return {
            "estrategia": self.estrategia,
            "entregadores": self.entregadores,
            "paradas": self.paradas,
            "pedidos": self.pedidos,
            "distancia_total_km": self.distancia_total_km,
            "tempo_total_min": self.tempo_total_min,
            "makespan_min": self.makespan_min,
            "tempo_medio_entrega_min": self.tempo_medio_entrega_min,
            "nos_expandidos": self.nos_expandidos,
        }


def metricas_frota(rotas: list[Rota]) -> MetricasFrota:
    if not rotas:
        raise ValueError("Não há rotas para avaliar.")
    chegadas = [t for rota in rotas for t in rota.chegada_min]
    return MetricasFrota(
        estrategia=rotas[0].estrategia,
        entregadores=len(rotas),
        paradas=sum(rota.n_paradas for rota in rotas),
        pedidos=sum(rota.pedidos for rota in rotas),
        distancia_total_km=sum(rota.distancia_km for rota in rotas),
        tempo_total_min=sum(rota.tempo_min for rota in rotas),
        makespan_min=max(rota.tempo_min for rota in rotas),
        tempo_medio_entrega_min=float(statistics.fmean(chegadas)) if chegadas else 0.0,
        nos_expandidos=sum(rota.nos_expandidos for rota in rotas),
    )


def pares_de_teste(grafo: Grafo, semente: int = 42, n_aleatorios: int = 8) -> list[tuple[str, str]]:
    """Da cozinha até cada bairro, mais alguns pares sorteados entre bairros."""
    outros = [no for no in grafo.nos_ids() if no != grafo.deposito]
    pares = [(grafo.deposito, no) for no in outros]
    rng = np.random.default_rng(semente)
    candidatos = [(a, b) for i, a in enumerate(outros) for b in outros[i + 1 :] if a != b]
    indice = rng.choice(len(candidatos), size=min(n_aleatorios, len(candidatos)), replace=False)
    for i in np.sort(indice):
        pares.append(candidatos[int(i)])
    return pares


def _mediana_runtime_ms(funcao, repeticoes: int) -> float:
    tempos = []
    for _ in range(repeticoes):
        tempos.append(funcao().runtime_s * 1000.0)
    return float(statistics.median(tempos))


def comparar_buscas(grafo: Grafo, pares: list[tuple[str, str]], repeticoes: int = 15) -> pd.DataFrame:
    linhas = []
    for origem, destino in pares:
        for nome in ("A*", "Dijkstra", "BFS", "DFS"):
            funcao = BUSCAS[nome]
            resultado = funcao(grafo, origem, destino, "tempo" if nome in ("A*", "Dijkstra") else "nao_ponderado")
            runtime = _mediana_runtime_ms(
                lambda f=funcao, o=origem, d=destino, c=resultado.criterio: f(grafo, o, d, c),
                repeticoes,
            )
            linhas.append(_linha_busca(origem, destino, resultado, runtime))
        for _nome, funcao in (("A*", a_estrela), ("Dijkstra", dijkstra)):
            resultado = funcao(grafo, origem, destino, "distancia")
            runtime = _mediana_runtime_ms(
                lambda f=funcao, o=origem, d=destino: f(grafo, o, d, "distancia"),
                repeticoes,
            )
            linhas.append(_linha_busca(origem, destino, resultado, runtime))
    return pd.DataFrame(linhas)


def _linha_busca(origem: str, destino: str, resultado: ResultadoBusca, runtime_ms: float) -> dict:
    return {
        "origem": origem,
        "destino": destino,
        "algoritmo": resultado.algoritmo,
        "criterio": resultado.criterio,
        "tempo_min": resultado.tempo_min,
        "distancia_km": resultado.distancia_km,
        "saltos": resultado.saltos,
        "nos_expandidos": resultado.nos_expandidos,
        "runtime_ms": runtime_ms,
        "caminho": " > ".join(resultado.caminho),
    }


def resumo_buscas(detalhes: pd.DataFrame) -> pd.DataFrame:
    grupo = (
        detalhes.groupby(["algoritmo", "criterio"], as_index=False)
        .agg(
            tempo_medio_min=("tempo_min", "mean"),
            distancia_media_km=("distancia_km", "mean"),
            saltos_medios=("saltos", "mean"),
            nos_expandidos_medios=("nos_expandidos", "mean"),
            runtime_mediano_ms=("runtime_ms", "median"),
            pares=("origem", "count"),
        )
        .sort_values(["criterio", "algoritmo"])
        .reset_index(drop=True)
    )
    return grupo


def comparar_criterios(detalhes: pd.DataFrame) -> dict:
    """Em quantos pares o caminho mais rápido não é o mais curto."""
    tempo = detalhes[(detalhes["algoritmo"] == "Dijkstra") & (detalhes["criterio"] == "tempo")]
    distancia = detalhes[(detalhes["algoritmo"] == "Dijkstra") & (detalhes["criterio"] == "distancia")]
    chave = ["origem", "destino"]
    junto = tempo.merge(distancia, on=chave, suffixes=("_tempo", "_dist"))
    diferentes = junto["caminho_tempo"] != junto["caminho_dist"]
    return {
        "pares": int(len(junto)),
        "caminhos_diferentes": int(diferentes.sum()),
        "percentual": float(diferentes.mean() * 100.0) if len(junto) else 0.0,
        "folga_media_km": float((junto["distancia_km_tempo"] - junto["distancia_km_dist"]).mean()),
        "economia_media_min": float((junto["tempo_min_dist"] - junto["tempo_min_tempo"]).mean()),
    }


def folga_da_heuristica(grafo: Grafo, pares: list[tuple[str, str]]) -> float:
    """Menor diferença entre o custo ótimo e h(origem). Tem de ser >= 0."""
    menor = float("inf")
    for origem, destino in pares:
        otimo = dijkstra(grafo, origem, destino, "tempo").tempo_min
        estimativa = grafo.heuristica(origem, destino, "tempo")
        menor = min(menor, otimo - estimativa)
    return float(menor)


def tabela_rotas(rotas: list[Rota], grafo: Grafo, contagem: dict[str, int]) -> pd.DataFrame:
    linhas = []
    for rota in rotas:
        for ordem, (no, chegada) in enumerate(zip(rota.paradas, rota.chegada_min), start=1):
            linhas.append(
                {
                    "estrategia": rota.estrategia,
                    "entregador": rota.entregador,
                    "ordem": ordem,
                    "id_no": no,
                    "bairro": grafo.nome[no],
                    "chegada_min": chegada,
                    "pedidos_na_parada": int(contagem.get(no, 0)),
                }
            )
    return pd.DataFrame(linhas)
