"""Buscas no grafo: A*, Dijkstra, BFS e DFS.

O A* e o Dijkstra minimizam o critério pedido (tempo ou distância).
BFS e DFS ignoram os pesos: a largura minimiza o número de ruas e a
profundidade devolve o primeiro caminho que encontra.
"""

from __future__ import annotations

import heapq
import time
from collections import deque
from dataclasses import dataclass

from grafo import Grafo


@dataclass
class ResultadoBusca:
    algoritmo: str
    criterio: str
    caminho: list[str]
    distancia_km: float
    tempo_min: float
    saltos: int
    nos_expandidos: int
    runtime_s: float

    @property
    def encontrou(self) -> bool:
        return len(self.caminho) > 0


def _custo_do_caminho(grafo: Grafo, caminho: list[str]) -> tuple[float, float]:
    distancia = 0.0
    tempo = 0.0
    for a, b in zip(caminho, caminho[1:]):
        dist, dur = grafo.peso[(a, b)]
        distancia += dist
        tempo += dur
    return distancia, tempo


def _montar(grafo, algoritmo, criterio, caminho, expandidos, inicio) -> ResultadoBusca:
    distancia, tempo = _custo_do_caminho(grafo, caminho)
    return ResultadoBusca(
        algoritmo=algoritmo,
        criterio=criterio,
        caminho=caminho,
        distancia_km=distancia,
        tempo_min=tempo,
        saltos=max(0, len(caminho) - 1),
        nos_expandidos=expandidos,
        runtime_s=time.perf_counter() - inicio,
    )


def _reconstruir(pai: dict[str, str | None], destino: str) -> list[str]:
    caminho = [destino]
    atual = destino
    while pai[atual] is not None:
        atual = pai[atual]
        caminho.append(atual)
    caminho.reverse()
    return caminho


def _busca_melhor_caminho(grafo: Grafo, origem: str, destino: str, criterio: str, algoritmo: str) -> ResultadoBusca:
    """A* (com heurística) ou Dijkstra (heurística zero). A heurística do A* é consistente."""
    inicio = time.perf_counter()
    if origem == destino:
        return _montar(grafo, algoritmo, criterio, [origem], 1, inicio)

    usar_heuristica = algoritmo == "A*"
    g_score = {origem: 0.0}
    pai: dict[str, str | None] = {origem: None}
    contador = 0
    aberta: list[tuple[float, float, int, str]] = []
    h0 = grafo.heuristica(origem, destino, criterio) if usar_heuristica else 0.0
    heapq.heappush(aberta, (h0, 0.0, contador, origem))
    fechada: set[str] = set()
    expandidos = 0

    while aberta:
        _f, g_atual, _ordem, atual = heapq.heappop(aberta)
        if atual in fechada:
            continue
        # Entrada velha da fila: já achamos um g melhor e vamos expandir esse.
        if g_atual > g_score.get(atual, float("inf")) + 1e-9:
            continue
        fechada.add(atual)
        expandidos += 1
        if atual == destino:
            caminho = _reconstruir(pai, destino)
            return _montar(grafo, algoritmo, criterio, caminho, expandidos, inicio)

        for vizinho, _dist, _tempo in grafo.adj[atual]:
            if vizinho in fechada:
                continue
            passo = grafo.custo_aresta(atual, vizinho, criterio)
            tentativa = g_score[atual] + passo
            if tentativa + 1e-9 < g_score.get(vizinho, float("inf")):
                g_score[vizinho] = tentativa
                pai[vizinho] = atual
                contador += 1
                heuristica = grafo.heuristica(vizinho, destino, criterio) if usar_heuristica else 0.0
                heapq.heappush(aberta, (tentativa + heuristica, tentativa, contador, vizinho))

    raise ValueError(f"Não existe caminho entre {origem} e {destino}.")


def a_estrela(grafo: Grafo, origem: str, destino: str, criterio: str = "tempo") -> ResultadoBusca:
    return _busca_melhor_caminho(grafo, origem, destino, criterio, "A*")


def dijkstra(grafo: Grafo, origem: str, destino: str, criterio: str = "tempo") -> ResultadoBusca:
    return _busca_melhor_caminho(grafo, origem, destino, criterio, "Dijkstra")


def busca_largura(grafo: Grafo, origem: str, destino: str, criterio: str = "tempo") -> ResultadoBusca:
    """BFS: menor número de ruas, sem olhar distância nem tempo."""
    inicio = time.perf_counter()
    if origem == destino:
        return _montar(grafo, "BFS", criterio, [origem], 1, inicio)

    fila = deque([origem])
    pai: dict[str, str | None] = {origem: None}
    visitado = {origem}
    expandidos = 0
    while fila:
        atual = fila.popleft()
        expandidos += 1
        if atual == destino:
            caminho = _reconstruir(pai, destino)
            return _montar(grafo, "BFS", criterio, caminho, expandidos, inicio)
        for vizinho, _dist, _tempo in grafo.adj[atual]:
            if vizinho not in visitado:
                visitado.add(vizinho)
                pai[vizinho] = atual
                fila.append(vizinho)
    raise ValueError(f"Não existe caminho entre {origem} e {destino}.")


def busca_profundidade(grafo: Grafo, origem: str, destino: str, criterio: str = "tempo") -> ResultadoBusca:
    """DFS iterativa. A ordem dos vizinhos é alfabética, então o caminho é estável."""
    inicio = time.perf_counter()
    if origem == destino:
        return _montar(grafo, "DFS", criterio, [origem], 1, inicio)

    # A pilha guarda o pai junto. A primeira vez que o nó é expandido define o caminho.
    pilha = [(origem, None)]
    visitado: set[str] = set()
    pai: dict[str, str | None] = {}
    expandidos = 0
    while pilha:
        atual, anterior = pilha.pop()
        if atual in visitado:
            continue
        visitado.add(atual)
        pai[atual] = anterior
        expandidos += 1
        if atual == destino:
            caminho = _reconstruir(pai, destino)
            return _montar(grafo, "DFS", criterio, caminho, expandidos, inicio)
        vizinhos = [item[0] for item in grafo.adj[atual]]
        for vizinho in reversed(vizinhos):
            if vizinho not in visitado:
                pilha.append((vizinho, atual))
    raise ValueError(f"Não existe caminho entre {origem} e {destino}.")


BUSCAS = {
    "A*": a_estrela,
    "Dijkstra": dijkstra,
    "BFS": busca_largura,
    "DFS": busca_profundidade,
}
